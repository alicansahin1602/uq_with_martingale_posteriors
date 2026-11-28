import json
import os
import re
import time
import uuid
import torch
from types import SimpleNamespace
import numpy as np
import openai
from typing import Callable, List, Optional, Tuple
from openai import PermissionDeniedError
from .system_prompt import mcqa_system_prompt
from .prompt_types import RenderedPrompt

from google import genai
from google.genai import types
from google.genai.errors import APIError as GoogleAPIError


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
_TRANSIENT_STATUS_CODES = {500, 502, 503, 504}
_MAX_TRANSIENT_DELAY = 60.0   # seconds; caps the wait after network and server errors


def _retry_with_backoff(fn: Callable, max_retries: int = 10, base_delay: float = 1.0):
    """Call fn(), retrying temporary failures with exponential backoff.

    Retried:
      * rate limits (openai.RateLimitError, Google 429): waits 1, 2, 4, ... s, as before;
      * temporary network and server failures: dropped connections and timeouts
        (openai.APIConnectionError, which includes APITimeoutError) and server errors
        (openai.InternalServerError, Google 500/502/503/504). Their waits are capped at
        60 s, so 10 attempts wait about 4 minutes in total before giving up.
    Everything else (bad request, authentication, permission, other Google errors)
    is re-raised immediately rather than burning retries on a non-transient failure.
    The OpenAI client additionally retries twice internally on each attempt.
    """
    for attempt in range(max_retries):
        try:
            return fn()
        except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError,
                GoogleAPIError) as e:
            google_code = getattr(e, "code", None) if isinstance(e, GoogleAPIError) else None
            if isinstance(e, GoogleAPIError) and google_code != 429 and google_code not in _TRANSIENT_STATUS_CODES:
                raise
            if attempt == max_retries - 1:
                raise
            rate_limited = isinstance(e, openai.RateLimitError) or google_code == 429
            delay = base_delay * (2 ** attempt)
            if not rate_limited:
                delay = min(delay, _MAX_TRANSIENT_DELAY)
            reason = 'Rate limit hit' if rate_limited else f'Temporary API failure ({type(e).__name__})'
            print(f"{reason}, retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})...", flush=True)
            time.sleep(delay)


def _log_raw_response(log_path: Optional[str], record: dict) -> None:
    """Append one JSON record (one raw API call + our interpretation of it)
    to a JSONL debug log, so you can inspect exactly what the model returned
    for later calls -- e.g. grep for "fallback_used": true to see how often
    the empirical-frequency fallback fires, or read "message_content" to check
    whether the model is following the expected answer format.

    Best-effort: a logging failure must never break the actual run, so any
    exception here is caught and printed as a warning instead of raised.
    Does nothing if log_path is falsy.
    """
    if not log_path:
        return
    try:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception as e:
        print(f"[raw_response_log] WARNING: failed to write log entry: {e}")


def _label_log_scores_from_top_logprobs(
    top_logprobs,
    label_chars: List[str],
    missing_probability: float = 1e-10,
    missing_probability_factor: float = 10.0,
    strip_punctuation: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Aggregate observed label mass and impute missing labels in log space.

    The configured probability is a cap, not a lower bound: the imputation
    is also at least ``missing_probability_factor`` times smaller than the
    least probable quantitative token in the entire returned top-k list.
    This is an assumption about missing mass, not a recovered probability.
    OpenAI's -9999 sentinel is unquantified and cannot define the cutoff.
    """
    if not 0.0 < missing_probability < 1.0:
        raise ValueError("missing_probability must lie strictly between 0 and 1.")
    if not np.isfinite(missing_probability_factor) or missing_probability_factor <= 1:
        raise ValueError("missing_probability_factor must be finite and greater than 1.")

    logprobs_by_label = {label: [] for label in label_chars}
    quantitative_scores = []
    sentinel_count = 0
    for token_info in top_logprobs or []:
        score = float(token_info.logprob)
        if not np.isfinite(score):
            raise ValueError("Provider returned non-finite token log probabilities.")
        if score == -9999.0:
            sentinel_count += 1
            continue
        quantitative_scores.append(score)
        token = token_info.token.strip()
        if strip_punctuation:
            token = token.strip(".,:;)")
        token = token.upper()
        if token in logprobs_by_label:
            logprobs_by_label[token].append(score)

    cutoff = min(quantitative_scores) if quantitative_scores else None
    missing_score = float(np.log(missing_probability))
    if cutoff is not None:
        missing_score = min(
            missing_score, cutoff - float(np.log(missing_probability_factor))
        )
    class_scores = np.full(len(label_chars), missing_score, dtype=np.float64)
    observed = np.zeros(len(label_chars), dtype=bool)
    for class_idx, label in enumerate(label_chars):
        values = logprobs_by_label[label]
        if values:
            maximum = max(values)
            class_scores[class_idx] = maximum + np.log(
                np.exp(np.asarray(values, dtype=np.float64) - maximum).sum()
            )
            observed[class_idx] = True

    return class_scores, {
        "observed_label_mask": observed.tolist(),
        "missing_label_logprob": missing_score,
        "top_logprob_cutoff": cutoff,
        "unquantified_token_count": sentinel_count,
    }


def _label_probs_from_top_logprobs(top_logprobs, label_chars: List[str]) -> np.ndarray:
    """Turn one token position's top_logprobs list into a normalized
    per-class probability vector.

    Multiple raw token spellings can normalize to the same label (e.g. "A",
    " A", "a" all mean class A). These are combined via logsumexp -- i.e.
    their actual probability mass is summed -- rather than naively keying a
    dict by the normalized token, which silently lets whichever variant
    happens to appear LAST in the list win. That bug is real and severe:
    top_logprobs is sorted by descending confidence, so a near-zero-probability
    lowercase/whitespace variant appearing later would clobber the correct,
    dominant entry (e.g. "A" at ~99.9999% getting overwritten by "a" at
    ~0.00006%, making some unrelated class look dominant after renormalizing).
    """
    scores, _ = _label_log_scores_from_top_logprobs(
        top_logprobs, label_chars, strip_punctuation=False
    )
    raw = np.exp(scores - scores.max())
    return raw / raw.sum()


def _first_label_probs(content, label_chars: List[str]) -> np.ndarray:
    """Scan a Chat Completions logprobs.content list for the first token that
    resolves to a valid label, and return the normalized per-class
    probability vector at that position (see _label_probs_from_top_logprobs).

    Blindly trusting content[0] breaks whenever anything precedes the answer
    token (e.g. reasoning-mode responses, a leading space/punctuation token) --
    this scans instead, and only falls back to content[0] if nothing in the
    whole response matches (preserving the old behavior as a last resort).
    Returns a uniform distribution if content is empty/None.
    """
    n_classes = len(label_chars)
    if not content:
        return np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
    label_set = set(label_chars)
    for entry in content:
        tok = entry.token.strip().strip(".,:;)").upper()
        if tok in label_set:
            return _label_probs_from_top_logprobs(entry.top_logprobs, label_chars)
    return _label_probs_from_top_logprobs(content[0].top_logprobs, label_chars)


def _martingale_sampling_label_logits_and_probs(
    top_logprobs,
    label_chars: List[str],
    missing_probability: float = 1e-10,
    missing_probability_factor: float = 10.0,
    diagnostics: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract class scores and probabilities for martingale sampling.

    OpenAI does not expose raw pre-softmax logits. It exposes token
    log-probabilities, which equal logits up to a shared additive constant.
    We therefore retain one log-probability score per class as the experiment's
    ``logits`` tensor and softmax those same scores to obtain ``p_t``.

    Several token spellings can represent one class (``"A"``, ``" A"``,
    ``"a"``). Their masses are combined with logsumexp. A class omitted from
    the API's truncated ``top_logprobs`` list receives a documented finite
    imputation below the returned top-k cutoff so centered-score diagnostics
    remain defined. The configured missing probability is only a cap.
    """
    class_scores, score_diagnostics = _label_log_scores_from_top_logprobs(
        top_logprobs, label_chars, missing_probability, missing_probability_factor
    )
    if not any(score_diagnostics["observed_label_mask"]):
        raise ValueError("Provider returned no quantitative MCQA class log probabilities.")
    if diagnostics is not None:
        diagnostics.update(score_diagnostics)

    shifted = class_scores - class_scores.max()
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum()
    return class_scores, probabilities


def _first_martingale_sampling_logits_and_probs(
    content,
    label_chars: List[str],
    missing_probability: float = 1e-10,
    missing_probability_factor: float = 10.0,
    diagnostics: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Use the first answer-token position carrying MCQA class scores.

    Prefer a position whose emitted token is itself a class label. If a model
    emits punctuation or reasoning first, fall back to the first position
    whose top-logprob alternatives contain at least one class. Unlike the old
    iterative path, this formal experiment fails loudly when no class scores
    are available instead of silently inserting a uniform distribution.
    """
    if not content:
        raise ValueError("Provider returned no logprob content for martingale_sampling.")

    label_set = set(label_chars)
    for entry in content:
        emitted = entry.token.strip().strip(".,:;)").upper()
        if emitted in label_set:
            return _martingale_sampling_label_logits_and_probs(
                entry.top_logprobs, label_chars, missing_probability,
                missing_probability_factor, diagnostics,
            )

    for entry in content:
        alternatives = {
            token_info.token.strip().strip(".,:;)").upper()
            for token_info in (entry.top_logprobs or [])
        }
        if alternatives & label_set:
            return _martingale_sampling_label_logits_and_probs(
                entry.top_logprobs, label_chars, missing_probability,
                missing_probability_factor, diagnostics,
            )

    raise ValueError(
        "Could not find any MCQA class token in provider top_logprobs for "
        "martingale_sampling. Inspect the raw response log and prompt."
    )


def extract_choice_labels(prompt: str) -> list[str]:
    """Extract labels such as A, B, C, D from the Choices section."""

    if "Choices:\n" not in prompt:
        raise ValueError("Prompt does not contain a Choices section.")

    choice_block = prompt.split("Choices:\n", 1)[1]

    # Remove history and answer suffixes.
    choice_block = choice_block.split(
        "\nYour prior answers in previous steps", 1
    )[0]
    choice_block = choice_block.rsplit("\nAnswer:", 1)[0]

    labels = re.findall(
        r"(?m)^([A-Z])\)\s+",
        choice_block,
    )

    labels = list(dict.fromkeys(labels))

    if not labels:
        raise ValueError(
            f"Could not find answer labels in prompt:\n{prompt}"
        )

    expected_labels = [
        chr(ord("A") + index)
        for index in range(len(labels))
    ]

    if labels != expected_labels:
        raise ValueError(
            f"Expected consecutive labels {expected_labels}, "
            f"but found {labels}."
        )

    return labels


def _prompt_label_info(
    prompt: str | RenderedPrompt,
    label_chars: List[str],
) -> Tuple[List[str], np.ndarray, List[int]]:
    """Return the prompt's valid labels, global mask, and global indices."""

    valid_labels = (list(prompt.valid_labels) if isinstance(prompt, RenderedPrompt)
                    else extract_choice_labels(prompt))
    unknown_labels = [label for label in valid_labels if label not in label_chars]
    if unknown_labels:
        raise ValueError(
            f"Prompt contains labels {unknown_labels} that are not in the "
            f"configured label set {label_chars}."
        )

    valid_indices = [label_chars.index(label) for label in valid_labels]
    valid_mask = np.zeros(len(label_chars), dtype=bool)
    valid_mask[valid_indices] = True
    return valid_labels, valid_mask, valid_indices


def _normalize_sampling_prompt(prompt: str | RenderedPrompt) -> RenderedPrompt:
    """Accept old strings or explicit messages without changing answer scoring.

    Only old strings are parsed. New paragraphs may contain text such as
    ``E) ...`` without accidentally adding an answer choice.
    """
    if isinstance(prompt, RenderedPrompt):
        return prompt
    labels = tuple(extract_choice_labels(prompt))
    return RenderedPrompt(mcqa_system_prompt(len(labels)), prompt, labels)


def _embed_prompt_probabilities(
    local_probs: np.ndarray,
    valid_indices: List[int],
    n_classes: int,
) -> np.ndarray:
    """Embed prompt-local probabilities into the configured class space."""

    local_probs = np.asarray(local_probs, dtype=np.float64)
    if local_probs.shape[-1] != len(valid_indices):
        raise ValueError(
            f"Expected {len(valid_indices)} local classes, got shape "
            f"{local_probs.shape}."
        )

    global_shape = local_probs.shape[:-1] + (n_classes,)
    global_probs = np.zeros(global_shape, dtype=np.float64)
    global_probs[..., valid_indices] = local_probs
    return global_probs


def _embed_prompt_scores(
    local_scores: np.ndarray,
    valid_indices: List[int],
    n_classes: int,
    missing_probability: float,
) -> np.ndarray:
    """Embed scores, using a finite floor for classes absent from the prompt."""

    local_scores = np.asarray(local_scores, dtype=np.float64)
    if local_scores.shape[-1] != len(valid_indices):
        raise ValueError(
            f"Expected {len(valid_indices)} local classes, got shape "
            f"{local_scores.shape}."
        )

    global_shape = local_scores.shape[:-1] + (n_classes,)
    global_scores = np.full(
        global_shape,
        np.log(missing_probability),
        dtype=np.float64,
    )
    global_scores[..., valid_indices] = local_scores
    return global_scores


# ---------------------------------------------------------------------------
# Repeated scoring for the sampling providers (prompt_rep)
# ---------------------------------------------------------------------------
REPETITION_AGGREGATION = (
    "arithmetic mean of the label probabilities over prompt_rep separate calls; "
    "class scores are log(mean probability), normalized over the prompt's valid labels"
)


def _validate_prompt_rep(prompt_rep) -> int:
    """Return prompt_rep as an int; 1 (the default) keeps single-call scoring unchanged."""
    if (isinstance(prompt_rep, (bool, np.bool_))
            or not isinstance(prompt_rep, (int, np.integer)) or prompt_rep < 1):
        raise ValueError(f"prompt_rep must be a positive integer, got {prompt_rep!r}.")
    return int(prompt_rep)


def _average_repeated_probabilities(probabilities) -> Tuple[np.ndarray, np.ndarray]:
    """Average R readings of the same prompt(s); input shape ``(R, ..., L)``.

    Returns ``(log_mean, mean)`` over the last (label) axis. The arithmetic mean
    of the probability vectors is the estimate; averaging log-probabilities would
    instead give a renormalized geometric mean, which is a different quantity.
    ``log_mean`` serves as the class score, so softmax(score) reproduces the mean
    exactly. A probability that is zero in every reading (float underflow) gets
    the smallest positive float64, keeping the score finite.
    """
    stacked = np.asarray(probabilities, dtype=np.float64)
    if stacked.ndim < 2 or stacked.shape[0] < 1:
        raise ValueError("Need at least one reading to average.")
    if not np.all(np.isfinite(stacked)) or np.any(stacked < 0):
        raise ValueError("Repeated readings must be finite and non-negative.")
    mean = stacked.mean(axis=0)
    totals = mean.sum(axis=-1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Averaged readings must have positive total probability.")
    mean = mean / totals
    return np.log(np.maximum(mean, np.finfo(np.float64).tiny)), mean


def _score_api_sampling_request(
    create_completion: Callable[[], object],
    request: RenderedPrompt,
    label_chars: List[str],
    *,
    provider: str,
    model_name: str,
    prompt_index: int,
    temperature: float,
    missing_probability: float,
    missing_probability_factor: float,
    prompt_rep: int,
    raw_log_path: Optional[str],
    top_logprobs: int = 20,
    first_token_only: bool = False,
    max_completion_tokens: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Score one prompt with ``prompt_rep`` separate API calls.

    Returns global ``(class_scores, probabilities)`` of shape ``(C,)``.

    - ``prompt_rep == 1``: exactly the original single-call result and log record.
    - ``prompt_rep > 1``: every repetition is a separate request. (Choices from
      one request with ``n > 1`` typically share the prompt's forward pass, so
      they would not capture the variability between requests.) Each call's
      label probabilities are extracted as before; the returned probabilities
      are their arithmetic mean and the class scores are its log (see
      ``_average_repeated_probabilities``). Every call is logged as its own
      record, with ``resulting_probs`` for that call plus ``query_id``,
      ``prompt_repetitions``, ``repeat_index``, ``averaged_probs`` and
      ``averaged_class_scores``; records are written after all repetitions.
    """
    valid_labels, valid_mask, valid_indices = _prompt_label_info(request, label_chars)
    n_classes = len(label_chars)
    local_scores_list, local_probs_list, records = [], [], []

    for _ in range(prompt_rep):
        try:
            response = _retry_with_backoff(create_completion)
        except PermissionDeniedError as error:
            print("status_code:", getattr(error, "status_code", None))
            print("message:", str(error))
            print("body:", getattr(error, "body", None))
            raise

        choice = response.choices[0]
        content = choice.logprobs.content if choice.logprobs else None
        score_diagnostics = {}
        local_scores, local_probs = _first_martingale_sampling_logits_and_probs(
            content[:1] if first_token_only and content else content,
            valid_labels,
            missing_probability=missing_probability,
            missing_probability_factor=missing_probability_factor,
            diagnostics=score_diagnostics,
        )
        observed_mask = np.zeros(n_classes, dtype=bool)
        observed_mask[valid_indices] = score_diagnostics["observed_label_mask"]
        call_scores = _embed_prompt_scores(
            local_scores, valid_indices, n_classes, missing_probability
        )
        call_probs = _embed_prompt_probabilities(local_probs, valid_indices, n_classes)
        local_scores_list.append(local_scores)
        local_probs_list.append(local_probs)
        records.append(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "provider": provider,
                "model_name": model_name,
                "prompt_index": prompt_index,
                "prompt": request.user_text,
                "system_prompt": request.system_text,
                "valid_labels": valid_labels,
                "valid_class_mask": valid_mask.tolist(),
                "temperature": temperature,
                "top_logprobs": top_logprobs,
                **({"scoring_token_index": 0} if first_token_only else {}),
                **({"max_completion_tokens": max_completion_tokens}
                   if max_completion_tokens is not None else {}),
                "missing_probability": missing_probability,
                "missing_probability_factor": missing_probability_factor,
                **score_diagnostics,
                "observed_label_mask": observed_mask.tolist(),
                "imputed_label_mask": (valid_mask & ~observed_mask).tolist(),
                "finish_reason": choice.finish_reason,
                "message_content": choice.message.content or "",
                "class_logprob_scores": call_scores.tolist(),
                "resulting_probs": call_probs.tolist(),
                "raw_response": response.model_dump()
                if hasattr(response, "model_dump")
                else str(response),
            }
        )

    if prompt_rep == 1:
        local_scores, local_probs = local_scores_list[0], local_probs_list[0]
    else:
        local_scores, local_probs = _average_repeated_probabilities(local_probs_list)
    scores = _embed_prompt_scores(local_scores, valid_indices, n_classes, missing_probability)
    probs = _embed_prompt_probabilities(local_probs, valid_indices, n_classes)

    query_id = uuid.uuid4().hex if prompt_rep > 1 else None
    for repeat_index, record in enumerate(records):
        if prompt_rep > 1:
            record.update(
                query_id=query_id,
                prompt_repetitions=prompt_rep,
                repeat_index=repeat_index,
                averaged_probs=probs.tolist(),
                averaged_class_scores=scores.tolist(),
            )
        _log_raw_response(raw_log_path, record)
    return scores, probs


# ---------------------------------------------------------------------------
# Iterative Method Builders
# ---------------------------------------------------------------------------

#def _build_hf_provider(
#    model,
#    tokenizer,
#    target_ids: torch.Tensor,
#    tokenizer_run_cfg: dict,
#    device: torch.device,
#) -> Callable[[List[str]], np.ndarray]:
#    """HuggingFace open-source provider: batched forward pass over logits."""
#    @torch.no_grad()
#    def get_probs(prompts: List[str]) -> np.ndarray:
#        inputs = tokenizer(prompts, **tokenizer_run_cfg).to(device)
#        logits = model(**inputs).logits[:, -1, target_ids]  # (B, n_classes)
#        return F.softmax(logits.float(), dim=-1).cpu().numpy()
#    return get_probs

# Hugging Face router (API) provider -- disabled; open-source models now run locally.
#def _build_hf_provider(
#    model_name: str,
#    label_chars: List[str],
#    use_logprobs: bool,
#    n_api_samples: int,
#    api: str = None,
#    raw_log_path: Optional[str] = None,
#) -> Callable[[List[str]], np.ndarray]:
#    """HuggingFace provider.
#
#    use_logprobs=True  — one API call per prompt using top_logprobs (fast, exact).
#    use_logprobs=False — n_api_samples calls per prompt using temperature sampling.
#    """
#
#    client = openai.OpenAI(api_key=api, base_url="https://router.huggingface.co/v1")
#    n_classes = len(label_chars)
#
#    def get_probs(prompts: List[str]) -> np.ndarray:
#        probs = np.zeros((len(prompts), n_classes), dtype=np.float64)
#        for i, prompt in enumerate(prompts):
#            valid_labels, valid_mask, valid_indices = _prompt_label_info(
#                prompt, label_chars
#            )
#            if use_logprobs:
#                try:
#                    resp = _retry_with_backoff(lambda: client.chat.completions.create(
#                        model=f'{model_name}:cheapest',
#                        messages=[{
#                            "role": "system",
#                            "content": mcqa_system_prompt(len(valid_labels))
#                        }, {
#                            "role": "user",
#                            "content": prompt
#                        }],
#                        #max_tokens=1024 * 4,
#                        #extra_body={"thinking": {"type": "enabled"}},
#                        logprobs=True,
#                        top_logprobs=20,
#                        temperature=0.5
#                    ))
#                except PermissionDeniedError as e:
#                    print("status_code:", getattr(e, "status_code", None))
#                    print("message:", str(e))
#                    print("body:", getattr(e, "body", None))
#                    raise
#
#                content = resp.choices[0].logprobs.content if resp.choices[0].logprobs else None
#                local_probs = _first_label_probs(content, valid_labels)
#                probs[i] = _embed_prompt_probabilities(
#                    local_probs, valid_indices, n_classes
#                )
#
#                _log_raw_response(raw_log_path, {
#                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
#                    "provider": "openai_iterative",
#                    "model_name": model_name,
#                    "prompt_index": i,
#                    "use_logprobs": True,
#                    "prompt": prompt,
#                    "valid_labels": valid_labels,
#                    "valid_class_mask": valid_mask.tolist(),
#                    "finish_reason": resp.choices[0].finish_reason,
#                    "reasoning_content_len": len(getattr(resp.choices[0].message, "reasoning_content", None) or ""),
#                    "message_content": resp.choices[0].message.content or "",
#                    "has_logprobs_content": content is not None,
#                    "n_logprob_entries": len(content) if content else 0,
#                    "resulting_probs": probs[i].tolist(),
#                    "raw_response": resp.model_dump() if hasattr(resp, "model_dump") else str(resp),
#                })
#            else:
#                counts = np.zeros(n_classes, dtype=np.float64)
#                for _ in range(n_api_samples):
#                    try:
#                        resp = _retry_with_backoff(lambda: client.chat.completions.create(
#                            model=model_name,
#                            messages=[{
#                                "role": "system",
#                                "content": mcqa_system_prompt(len(valid_labels))
#                            }, {
#                                "role": "user",
#                                "content": prompt
#                            }],
#                            max_tokens=1024,
#                            logprobs=True,
#                            top_logprobs=20,
#                        ))
#                    except PermissionDeniedError as e:
#                        print("status_code:", getattr(e, "status_code", None))
#                        print("message:", str(e))
#                        print("body:", getattr(e, "body", None))
#                        raise
#
#                    ans = resp.choices[0].message.content.strip().upper()
#                    if ans in valid_labels:
#                        counts[label_chars.index(ans)] += 1
#                    else:
#                        counts[valid_indices] += 1.0 / len(valid_labels)
#                probs[i] = counts / counts.sum()
#        return probs
#
#    return get_probs

def _build_local_hf_provider(
    model_name: str,
    model,
    tokenizer,
    label_chars: List[str],
    use_logprobs: bool,
    n_samples: int,
    temperature: float = 0.5,
    max_new_tokens: int = 16,
    top_logprobs: int = 20,
    raw_log_path: Optional[str] = None,
) -> Callable[[List[str]], np.ndarray]:
    """Local Hugging Face provider (iterative method).

    Mirrors _build_openai_provider / _build_deepseek_provider, with the model
    running locally instead of behind an API:

    use_logprobs=True  — one generate() call per prompt batch; the top_logprobs
        most likely tokens at every generated position play the role of the
        API's logprobs.content, and _first_label_probs picks the first
        position that resolves to a valid label.
    use_logprobs=False — n_samples sampled completions per prompt; the parsed
        answers are counted, invalid answers spread uniformly over the
        prompt's valid labels.

    Prompts are formatted with the tokenizer's chat template (system prompt +
    user prompt + generation prompt), like the messages sent to the APIs.
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")
    if tokenizer.chat_template is None:
        raise ValueError(
            f"Tokenizer of {model_name!r} has no chat template; the system / "
            "user message format of the iterative providers cannot be built."
        )

    n_classes = len(label_chars)
    model.eval()
    tokenizer.padding_side = "left"

    def _encode(prompts: List[str], valid_label_lists: List[List[str]]) -> dict:
        conversations = [
            [
                {"role": "system", "content": mcqa_system_prompt(len(valid_labels))},
                {"role": "user", "content": prompt},
            ]
            for prompt, valid_labels in zip(prompts, valid_label_lists)
        ]
        batch = tokenizer.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
        )
        return {name: tensor.to(model.device) for name, tensor in batch.items()}

    def _parse_answer(text: str) -> str:
        # Local (especially base) models may keep generating after the letter,
        # so only the first whitespace-separated token is taken as the answer.
        stripped = text.strip()
        if not stripped:
            return ""
        return stripped.split(maxsplit=1)[0].strip(".,:;)").upper()

    def get_probs(prompts: List[str]) -> np.ndarray:
        probs = np.zeros((len(prompts), n_classes), dtype=np.float64)
        label_info = [_prompt_label_info(prompt, label_chars) for prompt in prompts]
        valid_label_lists = [info[0] for info in label_info]
        batch = _encode(prompts, valid_label_lists)
        prompt_len = batch["input_ids"].shape[1]

        if use_logprobs:
            with torch.inference_mode():
                out = model.generate(
                    **batch,
                    do_sample=True,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    output_logits=True,
                    return_dict_in_generate=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated = out.sequences[:, prompt_len:].cpu()
            # (steps, B, V) raw logits -> temperature-scaled log probabilities
            step_logprobs = [
                torch.log_softmax(step.float() / temperature, dim=-1)
                for step in out.logits
            ]

            for i, prompt in enumerate(prompts):
                valid_labels, valid_mask, valid_indices = label_info[i]

                # Rebuild an API-style logprobs.content list for this prompt.
                content = []
                for step, token_id in enumerate(generated[i].tolist()):
                    if token_id == tokenizer.pad_token_id or token_id == tokenizer.eos_token_id:
                        break
                    top_lp, top_ids = torch.topk(step_logprobs[step][i], k=top_logprobs)
                    content.append(SimpleNamespace(
                        token=tokenizer.decode([token_id]),
                        logprob=float(step_logprobs[step][i, token_id]),
                        top_logprobs=[
                            SimpleNamespace(token=tokenizer.decode([tid]), logprob=float(lp))
                            for tid, lp in zip(top_ids.tolist(), top_lp.tolist())
                        ],
                    ))

                local_probs = _first_label_probs(content, valid_labels)
                probs[i] = _embed_prompt_probabilities(
                    local_probs, valid_indices, n_classes
                )

                _log_raw_response(raw_log_path, {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "provider": "local_hf_iterative",
                    "model_name": model_name,
                    "prompt_index": i,
                    "use_logprobs": True,
                    "prompt": prompt,
                    "valid_labels": valid_labels,
                    "valid_class_mask": valid_mask.tolist(),
                    "temperature": float(temperature),
                    "message_content": tokenizer.decode(generated[i], skip_special_tokens=True),
                    "has_logprobs_content": len(content) > 0,
                    "n_logprob_entries": len(content),
                    "logprobs_content": [
                        {
                            "token": entry.token,
                            "logprob": entry.logprob,
                            "top_logprobs": [
                                {"token": t.token, "logprob": t.logprob}
                                for t in entry.top_logprobs
                            ],
                        }
                        for entry in content
                    ],
                    "resulting_probs": probs[i].tolist(),
                })
        else:
            with torch.inference_mode():
                sequences = model.generate(
                    **batch,
                    do_sample=True,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    num_return_sequences=n_samples,
                    pad_token_id=tokenizer.pad_token_id,
                )
            # generate() repeats each prompt n_samples times consecutively.
            texts = tokenizer.batch_decode(
                sequences[:, prompt_len:], skip_special_tokens=True
            )

            for i, prompt in enumerate(prompts):
                valid_labels, valid_mask, valid_indices = label_info[i]
                counts = np.zeros(n_classes, dtype=np.float64)
                for sample_idx in range(n_samples):
                    text = texts[i * n_samples + sample_idx]
                    ans = _parse_answer(text)

                    if ans in valid_labels:
                        counts[label_chars.index(ans)] += 1
                    else:
                        counts[valid_indices] += 1.0 / len(valid_labels)

                    _log_raw_response(raw_log_path, {
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "provider": "local_hf_direct_sampling",
                        "model_name": model_name,
                        "prompt_index": i,
                        "sample_index": sample_idx,
                        "use_logprobs": False,
                        "prompt": prompt,
                        "valid_labels": valid_labels,
                        "valid_class_mask": valid_mask.tolist(),
                        "temperature": float(temperature),
                        "message_content": text,
                        "parsed_answer": ans,
                        "matched_label": ans in valid_labels,
                    })
                probs[i] = counts / counts.sum()
        return probs

    return get_probs


def _openai_scoring_reasoning_options(reasoning_effort: Optional[str]) -> dict:
    """Keep legacy requests unchanged; disable reasoning for Luna logprob scoring.

    This pipeline requests logprobs (and temperature), so reasoning-enabled
    settings are incompatible. YAML must use the string "none", not null.
    """
    if reasoning_effort is None:
        return {}
    if reasoning_effort != "none":
        raise ValueError('MCQA logprob scoring requires reasoning_effort="none" when specified.')
    return {"reasoning_effort": "none"}


def _build_openai_provider(
    model_name: str,
    label_chars: List[str],
    use_logprobs: bool,
    n_api_samples: int,
    api: str = None,
    raw_log_path: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> Callable[[List[str]], np.ndarray]:
    """OpenAI provider.

    use_logprobs=True  — one API call per prompt using top_logprobs (fast, exact).
    use_logprobs=False — n_api_samples calls per prompt using temperature sampling.
    """

    reasoning_options = _openai_scoring_reasoning_options(reasoning_effort)
    client = openai.OpenAI(api_key=api)
    n_classes = len(label_chars)

    def get_probs(prompts: List[str]) -> np.ndarray:
        probs = np.zeros((len(prompts), n_classes), dtype=np.float64)
        for i, prompt in enumerate(prompts):
            valid_labels, valid_mask, valid_indices = _prompt_label_info(
                prompt, label_chars
            )
            if use_logprobs:
                try:
                    resp = _retry_with_backoff(lambda: client.chat.completions.create(
                        model=model_name,
                        messages=[{
                            "role": "system",
                            "content": mcqa_system_prompt(len(valid_labels))
                        }, {
                            "role": "user",
                            "content": prompt
                        }],
                        #max_tokens=1024 * 4,
                        #extra_body={"thinking": {"type": "enabled"}},
                        logprobs=True,
                        top_logprobs=20,
                        temperature=0.5,
                        **reasoning_options,
                    ))
                except PermissionDeniedError as e:
                    print("status_code:", getattr(e, "status_code", None))
                    print("message:", str(e))
                    print("body:", getattr(e, "body", None))
                    raise

                content = resp.choices[0].logprobs.content if resp.choices[0].logprobs else None
                local_probs = _first_label_probs(content, valid_labels)
                probs[i] = _embed_prompt_probabilities(
                    local_probs, valid_indices, n_classes
                )

                _log_raw_response(raw_log_path, {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "provider": "openai_iterative",
                    **reasoning_options,
                    "model_name": model_name,
                    "prompt_index": i,
                    "use_logprobs": True,
                    "prompt": prompt,
                    "valid_labels": valid_labels,
                    "valid_class_mask": valid_mask.tolist(),
                    "finish_reason": resp.choices[0].finish_reason,
                    "reasoning_content_len": len(getattr(resp.choices[0].message, "reasoning_content", None) or ""),
                    "message_content": resp.choices[0].message.content or "",
                    "has_logprobs_content": content is not None,
                    "n_logprob_entries": len(content) if content else 0,
                    "resulting_probs": probs[i].tolist(),
                    "raw_response": resp.model_dump() if hasattr(resp, "model_dump") else str(resp),
                })
            else:
                counts = np.zeros(n_classes, dtype=np.float64)
                for _ in range(n_api_samples):
                    try:
                        resp = _retry_with_backoff(lambda: client.chat.completions.create(
                            model=model_name,
                            messages=[{
                                "role": "system",
                                "content": mcqa_system_prompt(len(valid_labels))
                            }, {
                                "role": "user",
                                "content": prompt
                            }],
                            max_tokens=1024,
                            logprobs=True,
                            top_logprobs=20,
                            **reasoning_options,
                        ))
                    except PermissionDeniedError as e:
                        print("status_code:", getattr(e, "status_code", None))
                        print("message:", str(e))
                        print("body:", getattr(e, "body", None))
                        raise

                    ans = resp.choices[0].message.content.strip().upper()
                    if ans in valid_labels:
                        counts[label_chars.index(ans)] += 1
                    else:
                        counts[valid_indices] += 1.0 / len(valid_labels)
                probs[i] = counts / counts.sum()
        return probs

    return get_probs


def _build_deepseek_provider(
    model_name: str,
    label_chars: List[str],
    use_logprobs: bool,
    n_api_samples: int,
    api: str = None,
    raw_log_path: Optional[str] = None,
) -> Callable[[List[str]], np.ndarray]:

    """DeepSeek provider.

    use_logprobs=True  — one API call per prompt using top_logprobs (fast, exact).
    use_logprobs=False — n_api_samples calls per prompt using temperature sampling.

    raw_log_path: if set, every raw API response (plus our interpretation of
        it) is appended as one JSON line to this file -- see
        _log_raw_response for the exact schema. In the use_logprobs=False
        branch, every one of the n_api_samples calls per prompt gets its own
        line (so the file grows with n_api_samples * n_prompts).
    """

    client = openai.OpenAI(api_key=api, base_url="https://api.deepseek.com")
    n_classes = len(label_chars)

    def get_probs(prompts: List[str]) -> np.ndarray:
        probs = np.zeros((len(prompts), n_classes), dtype=np.float64)
        for i, prompt in enumerate(prompts):
            valid_labels, valid_mask, valid_indices = _prompt_label_info(
                prompt, label_chars
            )
            if use_logprobs:
                try:
                    resp = _retry_with_backoff(lambda: client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {
                                "role": "system",
                                "content": mcqa_system_prompt(len(valid_labels))
                            },
                            {
                                "role": "user",
                                "content": prompt
                            }],
                        # Reasoning mode deliberately OFF here: with thinking
                        # enabled, the model's first generated token is part of
                        # a reasoning preamble, not the answer letter, so
                        # content[0] (and even a scan for the first matching
                        # label) becomes unreliable. Getting a clean one-letter
                        # answer doesn't need reasoning anyway -- matches the
                        # sampling branch below, which already disables it.
                        extra_body={"thinking": {"type": "enabled"}},
                        #max_tokens=1024 * 4,
                        logprobs=True,
                        top_logprobs=20,
                        top_p=1.0
                    ))
                except PermissionDeniedError as e:
                    print("status_code:", getattr(e, "status_code", None))
                    print("message:", str(e))
                    print("body:", getattr(e, "body", None))
                    raise

                content = resp.choices[0].logprobs.content if resp.choices[0].logprobs else None
                local_probs = _first_label_probs(content, valid_labels)
                probs[i] = _embed_prompt_probabilities(
                    local_probs, valid_indices, n_classes
                )

                _log_raw_response(raw_log_path, {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "provider": "deepseek_iterative",
                    "model_name": model_name,
                    "prompt_index": i,
                    "use_logprobs": True,
                    "prompt": prompt,
                    "valid_labels": valid_labels,
                    "valid_class_mask": valid_mask.tolist(),
                    "finish_reason": resp.choices[0].finish_reason,
                    "reasoning_content_len": len(getattr(resp.choices[0].message, "reasoning_content", None) or ""),
                    "message_content": resp.choices[0].message.content or "",
                    "has_logprobs_content": content is not None,
                    "n_logprob_entries": len(content) if content else 0,
                    "resulting_probs": probs[i].tolist(),
                    "raw_response": resp.model_dump() if hasattr(resp, "model_dump") else str(resp),
                })
            else:
                counts = np.zeros(n_classes, dtype=np.float64)
                for sample_idx in range(n_api_samples):
                    try:
                        resp = _retry_with_backoff(lambda: client.chat.completions.create(
                            model=model_name,
                            messages=[{
                                "role": "system",
                                "content": mcqa_system_prompt(len(valid_labels))
                            }, {
                                "role": "user",
                                "content": prompt
                            }],
                            extra_body={"thinking": {"type": "enabled"}},
                            #max_tokens=1024 * 4,
                            logprobs=True,
                            top_logprobs=20,
                            #top_p = 1.0
                            temperature=0.0 # As the temperature increases, tests are violated.
                        ))
                    except PermissionDeniedError as e:
                        print("status_code:", getattr(e, "status_code", None))
                        print("message:", str(e))
                        print("body:", getattr(e, "body", None))
                        raise
                    ans = resp.choices[0].message.content.strip().upper()

                    if ans in valid_labels:
                        counts[label_chars.index(ans)] += 1
                    else:
                        counts[valid_indices] += 1.0 / len(valid_labels)

                    _log_raw_response(raw_log_path, {
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "provider": "deepseek_direct_sampling",
                        "model_name": model_name,
                        "prompt_index": i,
                        "sample_index": sample_idx,
                        "use_logprobs": False,
                        "prompt": prompt,
                        "valid_labels": valid_labels,
                        "valid_class_mask": valid_mask.tolist(),
                        "finish_reason": resp.choices[0].finish_reason,
                        "message_content": resp.choices[0].message.content or "",
                        "parsed_answer": ans,
                        "matched_label": ans in valid_labels,
                        "raw_response": resp.model_dump() if hasattr(resp, "model_dump") else str(resp),
                    })
                probs[i] = counts / counts.sum()
        return probs

    return get_probs





# ---------------------------------------------------------------------------
# Sampling Method Builders
# ---------------------------------------------------------------------------

# Hugging Face router (API) provider -- disabled; open-source models now run locally.
#def _build_hf_martingale_sampling_provider(
#    model_name: str,
#    label_chars: List[str],
#    api: str = None,
#    raw_log_path: Optional[str] = None,
#    temperature: float = 0.5,
#    missing_probability: float = 1e-10,
#    inference_provider = 'cheapest'
#) -> Callable[[List[str]], Tuple[np.ndarray, np.ndarray]]:
#    """Build a Hugging Face router scorer for the branching experiment.
#
#    Hugging Face exposes an OpenAI-compatible Chat Completions endpoint. The
#    returned callable requests token log probabilities and returns both their
#    per-class log scores and the corresponding normalized probabilities, with
#    shapes ``(batch, C)``. The runner samples continuations locally from those
#    probabilities, so the trajectory transition distribution is exactly the
#    returned ``p_t``.
#    """
#    if len(label_chars) > 20:
#        raise ValueError(
#            "The Hugging Face OpenAI-compatible endpoint is queried with at "
#            "most 20 top_logprobs, so no more than 20 classes are supported."
#        )
#
#    client = openai.OpenAI(
#        api_key=api,
#        base_url="https://router.huggingface.co/v1",
#    )
#    n_classes = len(label_chars)
#    routed_model_name = f"{model_name}:{inference_provider}"
#
#    def get_probs(prompts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
#        class_scores = np.zeros((len(prompts), n_classes), dtype=np.float64)
#        probabilities = np.zeros_like(class_scores)
#
#        for prompt_index, prompt in enumerate(prompts):
#            valid_labels, valid_mask, valid_indices = _prompt_label_info(
#                prompt, label_chars
#            )
#            try:
#                response = _retry_with_backoff(
#                    lambda: client.chat.completions.create(
#                        model=routed_model_name,
#                        messages=[
#                            {
#                                "role": "system",
#                                "content": mcqa_system_prompt(len(valid_labels)),
#                            },
#                            {"role": "user", "content": prompt},
#                        ],
#                        logprobs=True,
#                        top_logprobs=20,
#                        temperature=temperature,
#                    )
#                )
#            except PermissionDeniedError as error:
#                print("status_code:", getattr(error, "status_code", None))
#                print("message:", str(error))
#                print("body:", getattr(error, "body", None))
#                raise
#
#            choice = response.choices[0]
#            content = choice.logprobs.content if choice.logprobs else None
#            local_scores, local_probs = _first_martingale_sampling_logits_and_probs(
#                content,
#                valid_labels,
#                missing_probability=missing_probability,
#            )
#            scores_i = _embed_prompt_scores(
#                local_scores, valid_indices, n_classes, missing_probability
#            )
#            probs_i = _embed_prompt_probabilities(
#                local_probs, valid_indices, n_classes
#            )
#            class_scores[prompt_index] = scores_i
#            probabilities[prompt_index] = probs_i
#
#            _log_raw_response(
#                raw_log_path,
#                {
#                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
#                    "provider": "huggingface_martingale_sampling",
#                    "model_name": model_name,
#                    "routed_model_name": routed_model_name,
#                    "prompt_index": prompt_index,
#                    "prompt": prompt,
#                    "valid_labels": valid_labels,
#                    "valid_class_mask": valid_mask.tolist(),
#                    "temperature": temperature,
#                    "top_logprobs": 20,
#                    "missing_probability": missing_probability,
#                    "finish_reason": choice.finish_reason,
#                    "message_content": choice.message.content or "",
#                    "class_logprob_scores": scores_i.tolist(),
#                    "resulting_probs": probs_i.tolist(),
#                    "raw_response": response.model_dump()
#                    if hasattr(response, "model_dump")
#                    else str(response),
#                },
#            )
#
#        return class_scores, probabilities
#
#    get_probs.martingale_sampling_metadata = {
#        "provider": "huggingface",
#        "model_identifier": model_name,
#        "routed_model_identifier": routed_model_name,
#        "tokenizer_identifier": "Hugging Face server-side tokenizer (not exposed)",
#        "tokenization_verified": False,
#        "class_token_mapping": {
#            str(index): label for index, label in enumerate(label_chars)
#        },
#        "score_type": (
#            "Hugging Face router top_logprobs-derived class log scores; "
#            "raw model logits are not exposed"
#        ),
#        "missing_class_probability_floor": float(missing_probability),
#        "decoding_parameters": {
#            "temperature": float(temperature),
#            "logprobs": True,
#            "top_logprobs": 20,
#            "routing_policy": "cheapest",
#        },
#        "numpy_version": np.__version__,
#        "openai_version": getattr(openai, "__version__", "unknown"),
#    }
#    return get_probs

def _build_local_hf_martingale_sampling_provider(
    model_name, 
    model,
    tokenizer,
    label_chars: List[str],
    temperature: float = 0.5,
    raw_log_path: Optional[str] = None,
    log_top_k: int = 20,
    prompt_rep: int = 1,
) -> Callable[[List[str | RenderedPrompt]], Tuple[np.ndarray, np.ndarray]]:
    """
    Load a Hugging Face model locally and construct a provider compatible with
    run_martingale_sampling_check.

    Accepts legacy user strings or RenderedPrompt messages. The assistant
    prefill, tokenization, and next-token scoring are identical for both.

    ``prompt_rep`` (default 1) repeats the forward pass and averages the label
    probabilities, with the same contract as the API providers. Local scoring is
    deterministic, so repetitions normally agree exactly and only add compute;
    the option mainly exists for uniform runs across providers.

    Returns
    -------
    get_probs(prompts)
        A function returning:

        class_log_scores: shape (batch, C)
        class_probs:      shape (batch, C)
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")
    if log_top_k < 1:
        raise ValueError("log_top_k must be at least one.")
    prompt_rep = _validate_prompt_rep(prompt_rep)

    n_classes = len(label_chars)

    ## Evaluation mode of the model
    model.eval()
    ## Adding padding size as left to the tokenizer
    tokenizer.padding_side = 'left'

    # Include common tokenizer spellings of each answer label.
    candidate_token_ids = {}

    for label in label_chars:
        variants = {
            label,
            f" {label}",
            label.lower(),
            f" {label.lower()}",
        }

        token_ids = set()

        for variant in variants:
            ids = tokenizer.encode(
                variant,
                add_special_tokens=False,
            )

            if len(ids) == 1:
                token_ids.add(ids[0])

        if not token_ids:
            raise ValueError(
                f"Class {label!r} has no single-token representation. "
                "Sequence-level scoring is required for this tokenizer."
            )

        candidate_token_ids[label] = sorted(token_ids)

    def get_probs(
        prompts: List[str | RenderedPrompt],
    ) -> Tuple[np.ndarray, np.ndarray]:

        conversations = []
        valid_label_lists = []
        requests = [_normalize_sampling_prompt(prompt) for prompt in prompts]
        for request in requests:
            ## Different questions have different final labels
            valid_labels = list(request.valid_labels)
            unknown_labels = set(valid_labels) - set(label_chars)
            if unknown_labels:
                raise ValueError(
                    "Prompt contains labels not supported by the provider: "
                    f"{sorted(unknown_labels)}"
                )
            valid_label_lists.append(valid_labels)


            conversations.append([
                {
                    "role": "system",
                    "content": request.system_text,
                },
                {
                    "role": "user",
                    "content": request.user_text,
                },
                {
                    "role": "assistant",
                    "content": "Answer: "
                }
            ])

        # Tokenize and pad the complete batch in one operation. In recent
        # Transformers versions apply_chat_template returns a BatchEncoding by
        # default; collecting those objects and passing them as `input_ids` to
        # tokenizer.pad creates an invalid nested structure.
        batch = tokenizer.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
        )

        # For a model spread over multiple GPUs, model.device normally refers
        # to the device containing the input embeddings.
        batch = {
            name: tensor.to(model.device)
            for name, tensor in batch.items()
        }

        invalid_log_score = float(np.log(1e-30))

        def score_batch():
            """One forward pass: vocabulary log-probs, mask, class scores and probs."""
            with torch.inference_mode():
                output = model(**batch)

                # Because inputs are left-padded, position -1 is the next-token
                # prediction position for every prompt.
                next_token_logits = output.logits[:, -1, :].float()

                # Temperature-adjusted full-vocabulary log probabilities.
                vocabulary_log_probs = torch.log_softmax(
                    next_token_logits / temperature,
                    dim=-1,
                )

            class_scores = []

            for label in label_chars:
                ids = candidate_token_ids[label]

                # Sum probability mass from variants such as "A", " A", and "a".
                label_score = torch.logsumexp(
                    vocabulary_log_probs[:, ids],
                    dim=-1,
                )

                class_scores.append(label_score)

            class_scores = torch.stack(class_scores, dim=-1)

            # Preserve the runner's fixed global class dimension while assigning
            # exactly zero probability to choices that do not exist in a prompt.
            # For example, an A-D question in an A-E run receives the mask
            # [True, True, True, True, False].
            valid_class_mask = torch.tensor(
                [
                    [label in valid_labels for label in label_chars]
                    for valid_labels in valid_label_lists
                ],
                dtype=torch.bool,
                device=class_scores.device,
            )
            if not torch.all(valid_class_mask.any(dim=-1)):
                raise ValueError("Every prompt must contain at least one valid class.")

            probability_scores = class_scores.masked_fill(
                ~valid_class_mask, -torch.inf
            )
            class_probs = torch.softmax(probability_scores, dim=-1)

            # The shared runner rejects non-finite scores. Retain a finite score for
            # invalid classes while their probabilities remain exactly zero.
            returned_class_scores = class_scores.masked_fill(
                ~valid_class_mask, invalid_log_score
            )
            return (
                vocabulary_log_probs,
                valid_class_mask,
                returned_class_scores.cpu().numpy().astype(np.float64),
                class_probs.cpu().numpy().astype(np.float64),
            )

        repetitions = [score_batch() for _ in range(prompt_rep)]
        vocabulary_log_probs, valid_class_mask, class_scores_np, class_probs_np = repetitions[0]
        if prompt_rep > 1:
            valid_np = valid_class_mask.cpu().numpy()
            log_mean, mean_probs = _average_repeated_probabilities(
                [repetition[3] for repetition in repetitions]
            )
            class_scores_np = np.where(valid_np, log_mean, invalid_log_score)
            class_probs_np = np.where(valid_np, mean_probs, 0.0)

        # Do not serialize the full vocabulary distribution: for a local model
        # that would make the JSONL log enormous. Record the top alternatives,
        # the complete class distribution, and the exact formatted input.
        n_top = min(log_top_k, vocabulary_log_probs.shape[-1])
        top_logprobs, top_token_ids = torch.topk(
            vocabulary_log_probs, k=n_top, dim=-1
        )
        top_logprobs = top_logprobs.cpu()
        top_token_ids = top_token_ids.cpu()
        input_ids_cpu = batch["input_ids"].detach().cpu()
        attention_mask_cpu = batch["attention_mask"].detach().cpu()

        for prompt_index, prompt in enumerate(prompts):
            valid_ids = input_ids_cpu[prompt_index][
                attention_mask_cpu[prompt_index].bool()
            ].tolist()
            alternatives = []
            for token_id, logprob in zip(
                top_token_ids[prompt_index].tolist(),
                top_logprobs[prompt_index].tolist(),
            ):
                alternatives.append(
                    {
                        "token_id": int(token_id),
                        "token": tokenizer.convert_ids_to_tokens(int(token_id)),
                        "decoded": tokenizer.decode([int(token_id)]),
                        "logprob": float(logprob),
                        "probability": float(np.exp(logprob)),
                    }
                )

            predicted_index = int(np.argmax(class_probs_np[prompt_index]))
            record = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "provider": "local_transformers_martingale_sampling",
                "model_name": model_name,
                "prompt_index": prompt_index,
                "prompt": requests[prompt_index].user_text,
                "system_prompt": requests[prompt_index].system_text,
                "formatted_prompt": tokenizer.decode(
                    valid_ids, skip_special_tokens=False
                ),
                "input_token_count": len(valid_ids),
                "temperature": float(temperature),
                "padding_side": tokenizer.padding_side,
                "pad_token": tokenizer.pad_token,
                "pad_token_id": tokenizer.pad_token_id,
                "candidate_token_ids": candidate_token_ids,
                "valid_labels": valid_label_lists[prompt_index],
                "valid_class_mask": (
                    valid_class_mask[prompt_index]
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "top_next_token_alternatives": alternatives,
                "class_logprob_scores": class_scores_np[prompt_index].tolist(),
                "resulting_probs": class_probs_np[prompt_index].tolist(),
                "predicted_class_index": predicted_index,
                "predicted_class_label": label_chars[predicted_index],
                "message_content": None,
                "note": (
                    "Local provider performs next-token scoring only; "
                    "no text completion is generated."
                ),
            }
            if prompt_rep > 1:
                record.update(
                    prompt_repetitions=prompt_rep,
                    repeat_probs=[r[3][prompt_index].tolist() for r in repetitions],
                )
            _log_raw_response(raw_log_path, record)

        return class_scores_np, class_probs_np

    get_probs.martingale_sampling_metadata = {
        "provider": "local_transformers",
        "model_identifier": model_name,
        "tokenizer_identifier": tokenizer.name_or_path,
        "class_token_mapping": candidate_token_ids,
        "temperature": temperature,
        "raw_log_path": raw_log_path,
        "logged_top_next_tokens": int(log_top_k),
        "score_type": "local next-token log probability",
        "tokenization_verified": True,
        "prompt_repetitions": prompt_rep,
        "repetition_aggregation": (
            REPETITION_AGGREGATION if prompt_rep > 1 else "none (one forward pass per prompt)"
        ),
    }

    return get_probs


def _build_openai_martingale_sampling_provider(
    model_name: str,
    label_chars: List[str],
    api: str = None,
    raw_log_path: Optional[str] = None,
    temperature: float = 0.5,
    missing_probability: float = 1e-10,
    missing_probability_factor: float = 10.0,
    prompt_rep: int = 1,
    reasoning_effort: Optional[str] = None,
    max_completion_tokens: int = 1,
) -> Callable[[List[str | RenderedPrompt]], Tuple[np.ndarray, np.ndarray]]:
    """Build the OpenAI scorer for the exact branching experiment.

    Inputs can be legacy user strings or RenderedPrompt messages with explicit
    labels. Only message assembly changes; probability extraction is shared.

    Always score the first output position, even when the completion budget is
    larger than one token. Extra generated text never becomes scoring context.

    The returned ``get_probs(prompts)`` callable returns a pair:

    - class_scores: ``(batch, C)`` OpenAI token log-probability scores
    - probabilities: ``(batch, C)`` softmax-normalized class probabilities

    OpenAI's API does not provide raw logits. Token log probabilities are
    logit-equivalent up to a shared additive constant, so they preserve all
    centered-logit comparisons requested by the experiment. Scores for labels
    omitted by the truncated top-k response use an adaptive finite imputation
    capped by ``missing_probability``; the rule is recorded in the metadata.

    ``prompt_rep`` (default 1) is the number of separate requests per prompt.
    With 1, scoring is unchanged. With R > 1, the returned probabilities are the
    arithmetic mean of the R readings and the class scores are its log (see
    ``_score_api_sampling_request``). Averaging reduces between-call scoring noise
    (roughly by sqrt(R) in standard deviation) at R times the API cost.

    The runner samples the next history label using ``Generator.choice`` from the
    returned class probabilities. Local residuals still weight every
    hypothetical continuation by its probability in the current vector.
    """
    # Use five candidates for Luna (including dated snapshots), twenty otherwise.
    is_luna = model_name.lower() == "gpt-6-luna" or model_name.lower().startswith("gpt-6-luna-")
    top_logprobs = 5 if is_luna else 20
    if len(label_chars) > top_logprobs:
        raise ValueError(
            f"{model_name} sampling requests top_logprobs={top_logprobs}; "
            f"cannot score more than {top_logprobs} classes consistently."
        )
    prompt_rep = _validate_prompt_rep(prompt_rep)
    reasoning_options = _openai_scoring_reasoning_options(reasoning_effort)
    if type(max_completion_tokens) is not int or max_completion_tokens < 1:
        raise ValueError("max_completion_tokens must be a positive integer.")

    client = openai.OpenAI(api_key=api)
    n_classes = len(label_chars)

    def get_probs(prompts: List[str | RenderedPrompt]) -> Tuple[np.ndarray, np.ndarray]:
        class_scores = np.zeros((len(prompts), n_classes), dtype=np.float64)
        probabilities = np.zeros_like(class_scores)

        for prompt_index, prompt in enumerate(prompts):
            request = _normalize_sampling_prompt(prompt)

            def create_completion(request=request):
                return client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": request.system_text,
                        },
                        {"role": "user", "content": request.user_text},
                    ],
                    logprobs=True,
                    top_logprobs=top_logprobs,
                    temperature=temperature,
                    max_completion_tokens=max_completion_tokens,
                    **reasoning_options,
                )

            class_scores[prompt_index], probabilities[prompt_index] = _score_api_sampling_request(
                create_completion,
                request,
                label_chars,
                provider="openai_martingale_sampling",
                model_name=model_name,
                prompt_index=prompt_index,
                temperature=temperature,
                missing_probability=missing_probability,
                missing_probability_factor=missing_probability_factor,
                prompt_rep=prompt_rep,
                raw_log_path=raw_log_path,
                top_logprobs=top_logprobs,
                first_token_only=True,
                max_completion_tokens=max_completion_tokens,
            )

        return class_scores, probabilities

    # The runner copies this into the saved result so the class-scoring and
    # decoding choices travel with every experiment artifact.
    get_probs.martingale_sampling_metadata = {
        "provider": "openai",
        "model_identifier": model_name,
        "tokenizer_identifier": "OpenAI server-side tokenizer (not exposed)",
        "tokenization_verified": False,
        "class_token_mapping": {
            str(index): label for index, label in enumerate(label_chars)
        },
        "score_type": (
            "OpenAI top_logprobs-derived class log scores; raw API logits "
            "are not exposed"
        ),
        # Retain the historical key for readers of older result artifacts.
        "missing_class_probability_floor": float(missing_probability),
        "missing_class_probability_cap": float(missing_probability),
        "missing_class_probability_factor": float(missing_probability_factor),
        "missing_class_score_policy": "min(log(cap), top_k_cutoff - log(factor))",
        "unquantified_logprob_sentinel": -9999.0,
        "scoring_position": "first_output_token",
        "decoding_parameters": {
            "temperature": float(temperature),
            "logprobs": True,
            "top_logprobs": top_logprobs,
            "max_completion_tokens": max_completion_tokens,
            **reasoning_options,
        },
        "prompt_repetitions": prompt_rep,
        "repetition_aggregation": (
            REPETITION_AGGREGATION if prompt_rep > 1 else "none (one call per prompt)"
        ),
        "numpy_version": np.__version__,
        "openai_version": getattr(openai, "__version__", "unknown"),
    }
    return get_probs

def _build_deepseek_martingale_sampling_provider(
    model_name: str,
    label_chars: List[str],
    api: str = None,
    raw_log_path: Optional[str] = None,
    temperature: float = 0.5,
    missing_probability: float = 1e-10,
    missing_probability_factor: float = 10.0,
    prompt_rep: int = 1,
) -> Callable[[List[str | RenderedPrompt]], Tuple[np.ndarray, np.ndarray]]:
    """Build the DeepSeek scorer for the exact branching experiment.

    Accepts legacy user strings and RenderedPrompt messages, using the same
    label scoring and decoding parameters for both forms.

    The returned ``get_probs(prompts)`` callable returns a pair:

    - class_scores: ``(batch, C)`` DeepSeek token log-probability scores
    - probabilities: ``(batch, C)`` softmax-normalized class probabilities

    Decoding is aligned with the OpenAI provider:

    - Thinking is explicitly disabled. DeepSeek enables it by default when the
      request does not set it; in thinking mode ``temperature`` has no effect and
      the answer-token probabilities would be conditioned on a randomly sampled
      reasoning chain (a hidden prefix).
    - ``max_tokens=1`` (DeepSeek's documented length parameter): only the first
      token is generated, so probabilities always come from the first answer
      position and depend only on the prompt.

    The DeepSeek API does not provide raw logits. Token log probabilities are
    logit-equivalent up to a shared additive constant, so they preserve all
    centered-logit comparisons requested by the experiment. Scores for labels
    omitted by the truncated top-20 response use an adaptive finite imputation
    capped by ``missing_probability``; the rule is recorded in the metadata.

    ``prompt_rep`` (default 1) is the number of separate requests per prompt.
    With 1, scoring is unchanged. With R > 1, the returned probabilities are the
    arithmetic mean of the R readings and the class scores are its log (see
    ``_score_api_sampling_request``). Averaging reduces between-call scoring noise
    (roughly by sqrt(R) in standard deviation) at R times the API cost.

    The runner samples the next history label using ``Generator.choice`` from the
    returned class probabilities. Local residuals still weight every
    hypothetical continuation by its probability in the current vector.
    """
    if len(label_chars) > 20:
        raise ValueError(
            "DeepSeek supports at most 20 top_logprobs; this provider cannot "
            "score more than 20 classes consistently."
        )
    prompt_rep = _validate_prompt_rep(prompt_rep)

    client = openai.OpenAI(api_key=api, base_url="https://api.deepseek.com")
    n_classes = len(label_chars)

    def get_probs(prompts: List[str | RenderedPrompt]) -> Tuple[np.ndarray, np.ndarray]:
        class_scores = np.zeros((len(prompts), n_classes), dtype=np.float64)
        probabilities = np.zeros_like(class_scores)

        for prompt_index, prompt in enumerate(prompts):
            request = _normalize_sampling_prompt(prompt)

            def create_completion(request=request):
                return client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": request.system_text,
                        },
                        {"role": "user", "content": request.user_text},
                    ],
                    logprobs=True,
                    top_logprobs=20,
                    temperature=temperature,
                    max_tokens=1,
                    # DeepSeek enables thinking unless told otherwise.
                    extra_body={"thinking": {"type": "disabled"}},
                )

            class_scores[prompt_index], probabilities[prompt_index] = _score_api_sampling_request(
                create_completion,
                request,
                label_chars,
                provider="deepseek_martingale_sampling",
                model_name=model_name,
                prompt_index=prompt_index,
                temperature=temperature,
                missing_probability=missing_probability,
                missing_probability_factor=missing_probability_factor,
                prompt_rep=prompt_rep,
                raw_log_path=raw_log_path,
            )

        return class_scores, probabilities

    # The runner copies this into the saved result so the class-scoring and
    # decoding choices travel with every experiment artifact.
    get_probs.martingale_sampling_metadata = {
        "provider": "deepseek",
        "model_identifier": model_name,
        "tokenizer_identifier": "DeepSeek server-side tokenizer (not exposed)",
        "tokenization_verified": False,
        "class_token_mapping": {
            str(index): label for index, label in enumerate(label_chars)
        },
        "score_type": (
            "DeepSeek top_logprobs-derived class log scores; raw API logits "
            "are not exposed"
        ),
        # Retain the historical key for readers of older result artifacts.
        "missing_class_probability_floor": float(missing_probability),
        "missing_class_probability_cap": float(missing_probability),
        "missing_class_probability_factor": float(missing_probability_factor),
        "missing_class_score_policy": "min(log(cap), top_k_cutoff - log(factor))",
        "unquantified_logprob_sentinel": -9999.0,
        "decoding_parameters": {
            "temperature": float(temperature),
            "logprobs": True,
            "top_logprobs": 20,
            "max_tokens": 1,
            "thinking": "disabled",
        },
        "prompt_repetitions": prompt_rep,
        "repetition_aggregation": (
            REPETITION_AGGREGATION if prompt_rep > 1 else "none (one call per prompt)"
        ),
        "numpy_version": np.__version__,
        "openai_version": getattr(openai, "__version__", "unknown"),
    }
    return get_probs
