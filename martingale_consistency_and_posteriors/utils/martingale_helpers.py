from typing import List, Callable, Optional, Tuple
import hashlib
import json
import os
import numpy as np
import mmengine
import os.path as osp
from .prompt_types import HistoryState, PromptContext, RenderedPrompt
from .prompt_strategies import build_prompt_strategy
from .model_calls import extract_choice_labels


def _call_martingale_sampling_get_probs(
    get_probs: Callable[[List[str | RenderedPrompt]], Tuple[np.ndarray, np.ndarray]],
    prompts: List[str | RenderedPrompt],
    n_classes: int,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Call and validate the provider used by ``martingale_sampling``.

    The dedicated provider returns ``(class_logits, probabilities)``.  OpenAI
    exposes log probabilities rather than pre-softmax logits, so its provider
    returns logit-equivalent class scores; see the provider docstring in
    ``model_calls.py``.  Keeping both arrays lets the experiment retain the
    uncentred scores and use exactly the same probability extraction for main
    and hypothetical branch prompts.
    """
    if not prompts:
        empty = np.empty((0, n_classes), dtype=np.float64)
        return empty.copy(), empty

    logits_parts = []
    probs_parts = []
    for start in range(0, len(prompts), batch_size):
        result = get_probs(prompts[start : start + batch_size])
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError(
                "martingale_sampling get_probs must return "
                "(class_logits, probabilities)."
            )
        logits_part, probs_part = (np.asarray(x, dtype=np.float64) for x in result)
        expected_shape = (min(batch_size, len(prompts) - start), n_classes)
        if logits_part.shape != expected_shape or probs_part.shape != expected_shape:
            raise ValueError(
                "martingale_sampling provider returned invalid shapes: "
                f"logits={logits_part.shape}, probs={probs_part.shape}, "
                f"expected={expected_shape}."
            )
        logits_parts.append(logits_part)
        probs_parts.append(probs_part)

    logits = np.concatenate(logits_parts, axis=0)
    probs = np.concatenate(probs_parts, axis=0)
    if not np.all(np.isfinite(logits)) or not np.all(np.isfinite(probs)):
        raise ValueError("martingale_sampling provider returned non-finite values.")
    if np.any(probs < 0.0):
        raise ValueError("martingale_sampling probabilities must be non-negative.")

    # Only correct harmless floating-point drift. A zero-mass row is a real
    # provider error and should stop the experiment instead of becoming NaNs.
    row_sums = probs.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("martingale_sampling probability rows must have positive mass.")
    probs = probs / row_sums
    return logits, probs


# ---------------------------------------------------------------------------
# Checkpoints for long sampling runs
# ---------------------------------------------------------------------------
# Per-trajectory arrays that a checkpoint stores; together with p_0 and the
# done mask they are everything the sampling loop writes.
_CHECKPOINT_ARRAYS = (
    'logits', 'probs', 'labels', 'branch_logits', 'branch_probs', 'expected_next',
    'residuals', 'error_l1', 'error_l2', 'error_max', 'prompt_history',
    'branch_prompt_history', 'system_prompt_history', 'branch_system_prompt_history',
    'trajectory_seeds',
)


def _sampling_run_fingerprint(seed, K, J, n_classes, label_chars, selected_indices,
                              initial_requests, strategy, get_probs) -> dict:
    """Everything that must match for a checkpoint to belong to this run.

    Provider metadata is read before any call is made, and keys ending in '_path'
    (e.g. time-stamped raw-log files) are ignored because they differ per start.
    """
    prompts = hashlib.sha256()
    for request in initial_requests:
        prompts.update(str(request.system_text or '').encode('utf-8') + b'\0')
        prompts.update(str(request.user_text).encode('utf-8') + b'\0')
    provider = {key: value for key, value in
                dict(getattr(get_probs, 'martingale_sampling_metadata', {})).items()
                if not str(key).endswith('_path')}
    return {
        'seed': int(seed), 'K': int(K), 'J': int(J), 'C': int(n_classes),
        'label_chars': list(map(str, label_chars)),
        'questions': [int(i) for i in selected_indices],
        'question_prompts_sha256': prompts.hexdigest(),
        'prompt_fingerprint': str(strategy.fingerprint),
        'provider': json.dumps(provider, sort_keys=True, default=str),
    }


def _save_sampling_checkpoint(path, arrays, fingerprint, initial_logits, initial_probs, done):
    """Write the checkpoint atomically: a crash while saving leaves the old file intact."""
    tmp_path = f'{path}.tmp'
    with open(tmp_path, 'wb') as handle:
        np.savez(handle, **arrays, initial_logits=initial_logits, initial_probs=initial_probs,
                 done=done, fingerprint=np.array(json.dumps(fingerprint, sort_keys=True)))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _load_sampling_checkpoint(path, fingerprint):
    """Return (arrays, initial_logits, initial_probs, done); refuse a checkpoint of another run."""
    with np.load(path, allow_pickle=True) as saved:   # pickle: this project's own checkpoint
        stored = json.loads(str(saved['fingerprint']))
        changed = sorted(key for key in set(stored) | set(fingerprint)
                         if stored.get(key) != fingerprint.get(key))
        if changed:
            raise ValueError(
                f'Checkpoint {path} belongs to a different run (changed: {", ".join(changed)}). '
                'Run the original command again to resume it, or delete the checkpoint '
                '(or pass --overwrite) to start fresh.')
        arrays = {key: saved[key] for key in _CHECKPOINT_ARRAYS}
        return arrays, saved['initial_logits'], saved['initial_probs'], saved['done'].astype(bool)


def run_martingale_sampling_check(
    get_probs: Callable[[List[str | RenderedPrompt]], Tuple[np.ndarray, np.ndarray]],
    n_classes: int,
    dataset,
    rng: np.random.Generator,
    K: int = 100,
    n_samples: Optional[int] = 5,
    batch_size: int = 1,
    seed: int = 42,
    logger=None,
    label_chars: Optional[List[str]] = None,
    J: int = 20,
    prompt_strategy=None,
    checkpoint_path: Optional[str] = None,
) -> dict:
    """Run the exact local branching martingale-consistency experiment.

    At every visited history this function evaluates all ``n_classes``
    possible one-label continuations.  It then computes

        sum_y p_t[y] * p_{t+1}^{(y)} - p_t

    exactly and samples one label from ``p_t`` to continue only that branch.
    The selected branch's scores are cached and reused at the next main step,
    so a prompt is never queried twice within one trajectory.

    Parameters follow the notation in ``martingale_consistency_experiment.md``:
    ``n_samples`` is Q, ``R`` is the number of replications, and
    ``K`` is the number of stored prediction steps (there are K-1 transitions).

    The returned tensors have shapes ``(Q, R, K, C)`` for ``logits``/``probs``
    and ``(Q, R, K-1, C, C)`` for branch tensors.  Class indices, exact prompts,
    per-(question, replication) seeds, residuals, scalar residual norms,
    entropy, centred logits, and JSD from the initial distribution are also
    retained for reproducibility and downstream plotting.

    ``prompt_strategy=None`` preserves the original strings passed to providers.
    Other strategies receive immutable histories and return explicit messages.
    The probability extraction and martingale calculation are not changed.

    ``checkpoint_path`` (optional) makes long runs resumable. The function then
    saves its progress after reading p_0 and after every finished trajectory.
    If the file already exists, it must belong to the same run (seed, K, J,
    questions, prompts, provider settings); the saved p_0 readings are reused
    and finished trajectories are skipped. Because each trajectory's random
    draws depend only on (seed, question, trajectory), a resumed run returns
    exactly what an uninterrupted run with the same model readings returns.
    Deleting the file is left to the caller, after the final results are saved.
    """
    if K < 1:
        raise ValueError("K must be at least 1.")
    if J < 1:
        raise ValueError("J must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2.")
    if label_chars is None:
        label_chars = [chr(ord("A") + i) for i in range(n_classes)]
    if len(label_chars) != n_classes or len(set(label_chars)) != n_classes:
        raise ValueError("label_chars must contain one unique label per class.")
    strategy = prompt_strategy or build_prompt_strategy()

    Q = min(n_samples, len(dataset)) if n_samples is not None else len(dataset)
    if Q < 1:
        raise ValueError('At least one question must be selected.')
    selected_indices = rng.choice(len(dataset), size=Q, replace=False)

    logits = np.zeros((Q, J, K, n_classes), dtype=np.float64)
    probs = np.zeros_like(logits)
    labels = np.full((Q, J, max(K - 1, 0)), -1, dtype=np.int32)
    branch_logits = np.zeros(
        (Q, J, max(K - 1, 0), n_classes, n_classes), dtype=np.float64
    )
    branch_probs = np.zeros_like(branch_logits)
    expected_next = np.zeros((Q, J, max(K - 1, 0), n_classes), dtype=np.float64)
    residuals = np.zeros_like(expected_next)
    error_l1 = np.zeros((Q, J, max(K - 1, 0)), dtype=np.float64)
    error_l2 = np.zeros_like(error_l1)
    error_max = np.zeros_like(error_l1)
    prompt_history = np.empty((Q, J, K), dtype=object)
    branch_prompt_history = np.empty(
        (Q, J, max(K - 1, 0), n_classes), dtype=object
    )
    system_prompt_history = np.empty((Q, J, K), dtype=object)
    branch_system_prompt_history = np.empty_like(branch_prompt_history)
    valid_class_masks = np.zeros((Q, n_classes), dtype=bool)
    trajectory_seeds = np.zeros((Q, J), dtype=np.uint64)
    true_labels = np.zeros(Q, dtype=np.int32)
    input_texts: List[str] = []
    initial_prompts: List[str] = []
    valid_label_lists = []
    initial_requests = []

    for q, dataset_idx in enumerate(selected_indices):
        sample = dataset[int(dataset_idx)]
        initial_prompts.append(sample["prompt"])
        input_texts.append(sample["prompt"])
        true_labels[q] = int(sample["label"])
        valid_labels = tuple(extract_choice_labels(sample['prompt']))
        if not set(valid_labels).issubset(label_chars):
            raise ValueError('Dataset choices are not supported by label_chars.')
        valid_label_lists.append(valid_labels)
        valid_class_masks[q] = [label in valid_labels for label in label_chars]
        initial_requests.append(strategy.render(PromptContext(
            sample['prompt'], valid_labels, probability_labels=tuple(label_chars),
        )))

    def evaluate(requests):
        """Keep legacy string-only callers working; new providers accept messages."""
        provider_inputs = [r.user_text for r in requests] if strategy.is_legacy else requests
        return _call_martingale_sampling_get_probs(
            get_probs, provider_inputs, n_classes, batch_size,
        )

    try:
        all_row_ids = dataset.get_data_indices()
        data_indices = np.array(
            [all_row_ids[int(idx)] for idx in selected_indices], dtype=np.int32
        )
    except Exception:
        data_indices = selected_indices.astype(np.int32)

    fingerprint = _sampling_run_fingerprint(
        seed, K, J, n_classes, label_chars, selected_indices, initial_requests, strategy, get_probs,
    )
    if checkpoint_path is not None and osp.exists(checkpoint_path):
        restored, initial_logits, initial_probs, done = _load_sampling_checkpoint(
            checkpoint_path, fingerprint)
        logits, probs, labels = restored['logits'], restored['probs'], restored['labels']
        branch_logits, branch_probs = restored['branch_logits'], restored['branch_probs']
        expected_next, residuals = restored['expected_next'], restored['residuals']
        error_l1, error_l2, error_max = restored['error_l1'], restored['error_l2'], restored['error_max']
        prompt_history = restored['prompt_history']
        branch_prompt_history = restored['branch_prompt_history']
        system_prompt_history = restored['system_prompt_history']
        branch_system_prompt_history = restored['branch_system_prompt_history']
        trajectory_seeds = restored['trajectory_seeds']
        if logger is not None:
            logger.info(f'Resuming from checkpoint {checkpoint_path}: '
                        f'{int(done.sum())} of {Q * J} trajectories already done; '
                        'reusing the saved p_0 readings.')
    else:
        # p_0 is identical across replications for a question. Query it once and
        # copy it into each independent trajectory, saving (R-1) calls per question.
        initial_logits, initial_probs = evaluate(initial_requests)
        done = np.zeros((Q, J), dtype=bool)

    def save_checkpoint():
        if checkpoint_path is None:
            return
        arrays = dict(
            logits=logits, probs=probs, labels=labels, branch_logits=branch_logits,
            branch_probs=branch_probs, expected_next=expected_next, residuals=residuals,
            error_l1=error_l1, error_l2=error_l2, error_max=error_max,
            prompt_history=prompt_history, branch_prompt_history=branch_prompt_history,
            system_prompt_history=system_prompt_history,
            branch_system_prompt_history=branch_system_prompt_history,
            trajectory_seeds=trajectory_seeds,
        )
        _save_sampling_checkpoint(checkpoint_path, arrays, fingerprint,
                                  initial_logits, initial_probs, done)

    if not done.any():
        save_checkpoint()   # keeps the p_0 readings even if the first trajectory fails

    for q in range(Q):
        for j in range(J):
            if done[q, j]:
                continue
            # SeedSequence makes the mapping explicit and stable: changing one
            # trajectory does not consume random numbers belonging to another.
            trajectory_seed = np.random.SeedSequence(
                [int(seed), int(selected_indices[q]), j]
            ).generate_state(1, dtype=np.uint64)[0]
            trajectory_seeds[q, j] = trajectory_seed
            trajectory_rng = np.random.default_rng(trajectory_seed)
            history = HistoryState()

            current_prompt = initial_requests[q]
            current_logits = initial_logits[q]
            current_probs = initial_probs[q]

            if logger is not None:
                logger.info(
                    f"  martingale_sampling q={q + 1}/{Q}, j={j + 1}/{J}, "
                    f"seed={int(trajectory_seed)}"
                )

            for k in range(K):
                # At t>0 these values are the cached row from the branch matrix
                # selected at t-1; no duplicate provider request is necessary.
                logits[q, j, k] = current_logits
                probs[q, j, k] = current_probs
                prompt_history[q, j, k] = current_prompt.user_text
                system_prompt_history[q, j, k] = current_prompt.system_text

                if k == K - 1:
                    break

                # Every branch starts from this exact history and differs only
                # in the single hypothetical label appended to it.
                # Legacy retains even its zero-weight absent-label queries. New
                # strategies skip absent choices (e.g. E in an A-D ARC question).
                branch_indices = (list(range(n_classes)) if strategy.is_legacy
                                  else np.flatnonzero(valid_class_masks[q]).tolist())
                if not strategy.is_legacy and np.any(current_probs[~valid_class_masks[q]] != 0):
                    raise ValueError('Provider assigned probability to an absent answer choice.')
                child_histories = {
                    y: history.advance(label_chars[y], current_probs) for y in branch_indices
                }
                local_branch_prompts = {
                    y: strategy.render(PromptContext(
                        initial_prompts[q], valid_label_lists[q], child_histories[y],
                        tuple(label_chars),
                    )) for y in branch_indices
                }
                child_logits, child_probs = evaluate(list(local_branch_prompts.values()))
                local_branch_logits = np.zeros((n_classes, n_classes))
                local_branch_probs = np.zeros((n_classes, n_classes))
                local_branch_logits[branch_indices] = child_logits
                local_branch_probs[branch_indices] = child_probs
                branch_logits[q, j, k] = local_branch_logits
                branch_probs[q, j, k] = local_branch_probs
                branch_prompt_history[q, j, k] = ''
                branch_system_prompt_history[q, j, k] = ''
                for y, request in local_branch_prompts.items():
                    branch_prompt_history[q, j, k, y] = request.user_text
                    branch_system_prompt_history[q, j, k, y] = request.system_text

                # Weight every hypothetical continuation by p_t for the local
                # residual, then draw the actual continuation from p_t below.
                local_expected_next = current_probs @ local_branch_probs
                local_residual = local_expected_next - current_probs
                expected_next[q, j, k] = local_expected_next
                residuals[q, j, k] = local_residual
                error_l1[q, j, k] = np.abs(local_residual).sum()
                error_l2[q, j, k] = np.linalg.norm(local_residual)
                error_max[q, j, k] = np.abs(local_residual).max()

                selected_idx = int(
                    trajectory_rng.choice(n_classes, p=current_probs)
                )
                labels[q, j, k] = selected_idx
                history = child_histories[selected_idx]

                # Continue only the sampled branch and reuse its already
                # evaluated distribution/logit-equivalent scores.
                current_prompt = local_branch_prompts[selected_idx]
                current_logits = local_branch_logits[selected_idx]
                current_probs = local_branch_probs[selected_idx]

            done[q, j] = True
            save_checkpoint()

    centered_logits = logits - logits.mean(axis=-1, keepdims=True)
    safe_probs = np.clip(probs, 1e-300, 1.0)
    entropy = -(probs * np.log(safe_probs)).sum(axis=-1)
    initial = probs[:, :, 0:1, :]
    mixture = 0.5 * (probs + initial)
    safe_mixture = np.clip(mixture, 1e-300, 1.0)
    js_from_initial = 0.5 * (
        (probs * (np.log(safe_probs) - np.log(safe_mixture))).sum(axis=-1)
        + (
            initial
            * (
                np.log(np.clip(initial, 1e-300, 1.0))
                - np.log(safe_mixture)
            )
        ).sum(axis=-1)
    )

    metadata = dict(
        getattr(get_probs, "martingale_sampling_metadata", {})
    )
    metadata.update(
        {
            "experiment": "martingale_sampling",
            "base_seed": int(seed),
            "Q": int(Q),
            "J": int(J),
            "K": int(K),
            "C": int(n_classes),
            "label_chars": list(label_chars),
            "prompt_history_template": (
                '<initial prompt body>\\nYour prior answers in previous steps to this specific '
                'question were: <comma-separated labels>\\nAnswer:'
                if strategy.is_legacy else 'See prompt_cfg and exact saved message histories.'
            ),
            "prompt_cfg": strategy.config,
            "prompt_strategy_version": strategy.version,
            "prompt_fingerprint": strategy.fingerprint,
            "absent_branch_policy": ('legacy queries' if strategy.is_legacy
                                     else 'not queried; zero arrays and empty message strings'),
            "sampling_rule": "numpy.random.Generator.choice(C, p=p_t)",
            "dtype": str(probs.dtype),
        }
    )

    return {
        "logits": logits,
        "probs": probs,
        # Alias makes the result convenient for older analysis utilities while
        # keeping the specification's clearer `probs` name.
        "distributions": probs,
        "labels": labels,
        "label_history": np.asarray(label_chars, dtype=object)[labels]
        if K > 1
        else np.empty(labels.shape, dtype=object),
        "branch_logits": branch_logits,
        "branch_probs": branch_probs,
        "expected_next": expected_next,
        "residuals": residuals,
        "error_l1": error_l1,
        "error_l2": error_l2,
        "error_max": error_max,
        "centered_logits": centered_logits,
        "entropy": entropy,
        "js_from_initial": js_from_initial,
        "true_labels": true_labels,
        "input_texts": input_texts,
        "data_indices": data_indices,
        "selected_dataset_indices": selected_indices.astype(np.int32),
        "trajectory_seeds": trajectory_seeds,
        "prompt_history": prompt_history,
        "branch_prompt_history": branch_prompt_history,
        "system_prompt_history": system_prompt_history,
        "branch_system_prompt_history": branch_system_prompt_history,
        "valid_class_mask": valid_class_masks,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Computing metrics
# ---------------------------------------------------------------------------
def compute_martingale_metrics(distributions: np.ndarray, true_labels: np.ndarray) -> dict:
    """Compute drift statistics from the full distribution trajectory.

    Parameters
    ----------
    distributions : (N, K+1, C)
    true_labels   : (N,), with -1 for questions without a unique gold answer.

    Returns
    -------
    dict of scalar summary metrics and per-question / per-step arrays.
    """
    p0 = distributions[:, 0, :]       # (N, C)  initial distribution
    p_iter = distributions[:, 1:, :]  # (N, K, C) iterated distributions

    # Mean iterated distribution per question -- martingale says this ≈ p0
    p_mean = p_iter.mean(axis=1)      # (N, C)

    # TV distance between mean iterated and initial: 0.5 * ||p_mean - p0||_1
    tv_per_q = 0.5 * np.abs(p_mean - p0).sum(axis=-1)           # (N,)

    # L1 drift at each step: ||p_k - p0||_1
    l1_drift = np.abs(p_iter - p0[:, None, :]).sum(axis=-1)      # (N, K)

    # Drift profile: mean L1 drift at each step (averaged over questions)
    drift_profile = l1_drift.mean(axis=0)                        # (K,)

    # Variance of each class probability across iterations (per question)
    class_variance = p_iter.var(axis=1)                          # (N, C)

    # Ambiguous items have label -1: do not turn unavailable accuracy into 0%.
    pred_labels = p0.argmax(axis=-1)
    true_labels = np.asarray(true_labels)
    labeled = true_labels >= 0
    accuracy = (float((pred_labels[labeled] == true_labels[labeled]).mean())
                if labeled.any() else float('nan'))

    return {
        # Scalar summaries
        "mean_tv": float(tv_per_q.mean()),
        "pass_rate_tv_005": float((tv_per_q < 0.05).mean()),
        "pass_rate_tv_010": float((tv_per_q < 0.10).mean()),
        "mean_l1": float(l1_drift.mean()),
        "accuracy_at_p0": accuracy,
        # Arrays
        "tv_per_question": tv_per_q,
        "mean_l1_per_question": l1_drift.mean(axis=1),
        "drift_profile": drift_profile,
        "class_variance": class_variance,
    }


# ---------------------------------------------------------------------------
# Saving results
# ---------------------------------------------------------------------------

def save_martingale_sampling_results(
    work_dir: str,
    result: dict,
    logger=None,
    filename: str = "martingale_sampling_results.npz",
) -> str:
    """Save every reproducibility tensor from ``run_martingale_sampling_check``.

    Metadata is stored as an object scalar, matching the repository's existing
    NumPy result format. Load with ``np.load(path, allow_pickle=True)``.
    """
    mmengine.mkdir_or_exist(work_dir)
    out_path = osp.join(work_dir, filename)

    # Save all returned values rather than maintaining a second hand-written
    # field list that could silently omit a newly added diagnostic.
    payload = {}
    for key, value in result.items():
        if isinstance(value, dict):
            payload[key] = np.array(value, dtype=object)
        elif isinstance(value, list):
            payload[key] = np.array(value, dtype=object)
        else:
            payload[key] = value
    np.savez_compressed(out_path, **payload)

    if logger is not None:
        logger.info(f"Martingale-sampling results saved to {out_path}")
    return out_path

