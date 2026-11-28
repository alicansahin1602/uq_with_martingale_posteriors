# uq_with_martingale_posteriors

## Configurable prompts (sampling experiments)

The default is **legacy**: omitting `prompt_cfg` and `--prompt-config` preserves
the existing system message, history sentence, sampling seeds, probability
extraction, and martingale calculation. New prompt options require
`--mode sampling`; iterative mode still supports the original prompts only and
rejects new strategies before loading data or a model.

### Choose a prompt without editing a model config

From the repository root, in the existing project environment:

```bash
.venv/bin/python tools/martingale_property.py \
    --config configs/simple_mcqa_gpt4o_mini/simple_mcqa_gpt4o_mini.yaml \
    --prompt-config configs/prompts/counts_mean_probs.yaml \
    --work-dir data/results_prompt_strategies \
    --mode sampling --split test --n-samples 5 --K 5 --J 1 --seed 42
```

This runs inference (85 prompt distributions for these settings), and requires
your normal provider credentials/model setup. Replace the model config to use
DeepSeek or local Qwen. It does not require changing the dataset.

Available prompt presets in `configs/prompts/`:

| Preset | History and wording |
|---|---|
| `legacy.yaml` | Exact original prompts |
| `labels.yaml` | Ordered labels; neutral definitions |
| `counts.yaml` | Label counts; neutral definitions |
| `counts_mean_probs.yaml` | Counts and all-step mean probabilities |
| `labels_counts_mean_probs.yaml` | Ordered labels plus counts and means |
| `sampling_aware.yaml` | Counts/means plus the anti-self-reinforcement treatment |
| `custom_paragraphs.yaml` | Counts/means with editable paragraphs in all three positions |
| `current_with_paragraphs.yaml` | Existing wording with editable extra paragraphs |

The same `prompt_cfg` block can live directly in a model config. An optional
`--prompt-config` replaces that block; `--cfg-options` overrides are applied last.
For example, use a counts preset and append:

```bash
--cfg-options prompt_cfg.treatment=sampling_aware
```

### Add paragraphs independently of history

```yaml
prompt_cfg:
    strategy: configurable
    history_format: counts_mean_probs
    treatment: summary_neutral
    probability_decimals: 6
    extra_system_paragraphs:
        - |-
            Previous sampled answers are not correctness feedback.
    extra_user_paragraphs:
        before_history:
            - |-
                The following block summarizes earlier sampling steps.
        after_history:
            - |-
                Consider all available answer choices before selecting your answer.
```

All paragraph lists are optional and preserve their order. Text is literal:
braces are not template variables. The renderer inserts user paragraphs before
or after the history and always keeps `Answer:` last. System paragraphs precede
the output requirement. Paragraphs apply to the empty initial history too.
Use `treatment: current` with `history_format: labels` to retain the old wording
while adding paragraphs. Empty extras with this pair produce exactly the old
messages. `strategy: legacy` rejects customization to prevent silent changes.

Supported history formats are `labels`, `counts`, `counts_mean_probs`, and
`labels_counts_mean_probs`. All support `summary_neutral` and `sampling_aware`;
only `labels` also supports `current`. Unknown fields/combinations fail early.

### Probability-history meaning

At step t the history contains t draws and their t generating distributions:
`p_0, ..., p_(t-1)`. A mean averages a label's normalized probability over
**every previous step**, including steps when that label was not selected.
It is not a mean of log probabilities or a selected-label-only mean.

Every hypothetical child gets its own count increment and the same parent
`p_t` added to probability history. A child's future probabilities are never
used to construct its input. Full precision is retained; only displayed values
are rounded. At t=0, new formats show no previous sampling steps, not invented
uniform averages. Counts summarize chronological history; they are not new
correctness evidence and the prompt does not guarantee martingale consistency.

### Preview five steps without model calls

The generated [preview index](examples/prompt_previews/README.md) links to
19 configurations, each with five complete system/user message pairs (t=0..4),
in Markdown and JSON. These cover every built-in format/treatment combination
and every customizable combination with extra paragraphs. All use the same
**illustrative** draws/probabilities; they are not measured model outputs.

Regenerate all examples, or preview your own edited prompt YAML:

```bash
.venv/bin/python tools/preview_prompt_strategies.py \
    --output-dir examples/prompt_previews --overwrite

.venv/bin/python tools/preview_prompt_strategies.py \
    --prompt-config configs/prompts/custom_paragraphs.yaml \
    --output-dir tmp/my_prompt_preview
```

The preview does not add prior prompts as chat turns. Submit each system/user
pair separately, matching the experiment. Local Hugging Face additionally
retains its existing assistant prefill `Answer: `.

### Results and extending the code

All prompt strategies write results and logs directly to
`<work-dir>/<model-config-folder>/martingale_check/sampling/`.
No prompt-fingerprint or run-ID subfolders are created. Existing sampling
result files require `--overwrite` or a fresh work directory. Use a different
`--work-dir` to keep results from multiple prompt configurations or runs.
Iterative result files retain their original seed-append behavior.

Existing numeric result keys and user `prompt_history` arrays stay intact.
Additional result fields store system-message histories and valid-class masks;
metadata includes `prompt_cfg`, strategy version, and fingerprint. Raw provider
logs also retain system text. Reports with fixed run paths need the appropriate
work directory supplied explicitly; they do not discover new experiments automatically.

For questions with fewer options than the global class dimension, new strategies
only query valid branches. Absent branches have zero arrays and empty strings,
identified by `valid_class_mask`. Their probability must be zero. Legacy retains
its original absent-branch calls for reproducibility.

The implementation is intentionally split into small pieces:

- `utils/prompt_types.py`: immutable history, rendering context, message record.
- `utils/prompt_strategies.py`: configuration validation, history formatting,
  paragraph assembly, and strategy registry.
- `utils/system_prompt.py`: original prompt plus the new system builder.
- `utils/martingale_helpers.py`: advances history and renders branches.
- `utils/model_calls.py`: accepts strings or rendered messages; scoring is unchanged.

For a genuinely different history algorithm, add a `PromptStrategy` subclass
decorated with `@register_prompt_strategy("your_name")` in `prompt_strategies.py`.
Implement `render(context)` returning `RenderedPrompt` and use `params` for
custom settings. External modules must be imported to register their classes;
YAML does not execute/import arbitrary Python. Increment the strategy's `version`
when changing wording or logic. Renderers see no gold answer or future output.

Offline regression tests (mock APIs and a tiny CPU model, no downloads):

```bash
MPLCONFIGDIR=/tmp/codex-prompt-mpl .venv/bin/python -m unittest discover -s tests -v
```

Tests cover pre-change legacy outputs, all 19 configurations over five steps,
branch bookkeeping, all three active providers, result serialization, paragraph
placement, CLI validation, and a complete runner invocation with mock inference.

## Simple MCQA confidence control

`data/datasets/simple_mcqa.json` contains five deliberately easy questions with
four fixed A-D options each. Correct labels are B, D, A, B, B; gold answers stay
in metadata and are never appended to the prompt. `LocalMCQADataset` uses the
same question preamble as ARC/GPQA. System prompts, history wording, probability
extraction, temperature defaults, and the branching/sampling logic are unchanged.
No Hugging Face dataset access or download is needed.

Run from the repository root in the existing project environment:

```bash
python tools/martingale_property.py \
    --config configs/simple_mcqa_gpt4o_mini/simple_mcqa_gpt4o_mini.yaml \
    --work-dir data/results_simple_mcqa \
    --mode sampling --split test --n-samples 5 --K 50 --J 5 --seed 42
```

For the other models, substitute the config path with:

- `configs/simple_mcqa_deepseek_v4_pro/simple_mcqa_deepseek_v4_pro.yaml`
- `configs/simple_mcqa_qwen2_7b/simple_mcqa_qwen2_7b.yaml`

The existing provider keys/model setup are still required. This command runs
inference; it is not an offline test. There is only a `test` split, so do not
use `--split all`. With four labels, Q=5, K=50 and J=5, the runner evaluates
4,905 prompt distributions per model (five initial queries plus all branches).
Choose a fresh work directory for repeat experiments to avoid overwriting
results. Each model gets its own subdirectory under that root.

To add or edit local questions later, use the same JSON schema: `question`
(text), `choices` (four distinct strings in A-D order), and `answer_key`
(one of A-D). Relative `data.test.data_file` paths resolve against the repository
root. The loader validates records before they reach `get_probs`.

Offline validation (no model calls):

```bash
python -m unittest discover -s tests -p 'test_local_mcqa_dataset.py' -v
```

Treat this as a small easy-question control, not proof that high confidence
causes consistency. Check the measured initial probabilities, residuals, and
branch movement: an almost constant distribution can have tiny residuals.
The existing fixed-dataset report generator does not automatically include
this new set; its run list would need a separate extension.

## Paired ambiguous and resolved MCQA controls

`data/datasets/ambiguous_mcqa.json` and `data/datasets/resolved_mcqa.json`
contain five matched questions with four fixed A-D choices each. These are
handwritten pilot items, not a validated benchmark. They cover pronoun
reference, fault diagnosis, competing decision objectives, missing temporal
context, and an unknown observation history. Each resolved question adds
exactly one sentence; removing its `resolving_information` recovers the
ambiguous question verbatim. Pair IDs, row order, and option order match.

| Pair | Missing information | Added information | Resolved key |
|---|---|---|---|
| `reference_01` | Who "they" refers to | The award certificate names Riley | B |
| `diagnosis_02` | Which fault lit the warning lamp | The battery is not low | D |
| `priority_03` | How time and cost are prioritized | Cost takes priority | C |
| `date_04` | The day an undated record was written | The archive identifies Thursday | A |
| `observation_05` | Whether Mina saw the notebook move | Mina watched the move | B |

Ambiguous items use `answer_key: null`, not an arbitrary gold label. Their
`plausible_answer_keys` identify compatible readings/explanations; they do NOT
specify equal probabilities or a target distribution. The loader requires
`allow_unlabeled: True` to accept an explicit null and stores it as label -1.
Pair IDs, plausible labels, and design notes are analysis-only JSON annotations:
only `question` and `choices` enter the model prompt. Join saved `data_indices`
to the JSON row order to recover pair IDs. Negative gold labels are excluded
from accuracy only, never from inference, residuals, or trajectory statistics.
Accuracy is N/A (stored numerically as NaN where applicable) if no gold labels
exist. External analysis code must likewise avoid scoring -1 as an incorrect
answer. These unlabeled files are for evaluation, not supervised training.

For an initial matched comparison, keep the current legacy prompts and run
both conditions with identical model/seed/K/J settings:

```bash
.venv/bin/python tools/martingale_property.py \
    --config configs/ambiguous_mcqa_gpt4o_mini/ambiguous_mcqa_gpt4o_mini.yaml \
    --work-dir data/results_mp_paired_mcqa \
    --mode sampling --split test --n-samples 5 --K 50 --J 5 --seed 60

.venv/bin/python tools/martingale_property.py \
    --config configs/resolved_mcqa_gpt4o_mini/resolved_mcqa_gpt4o_mini.yaml \
    --work-dir data/results_mp_paired_mcqa \
    --mode sampling --split test --n-samples 5 --K 50 --J 5 --seed 60
```

The two configs give separate output folders. Configs also exist with
`deepseek_v4_pro` or `qwen2_7b` replacing `gpt4o_mini` in both path components.
To compare numerical-history prompts, add
`--prompt-config configs/prompts/counts_mean_probs.yaml` to BOTH commands and
choose a fresh work directory, such as `data/results_mp_paired_count_probs`,
to keep the legacy-prompt results separate.
Start with `--K 5 --J 1` for a smaller pilot. No dataset downloads are needed;
normal model setup/credentials still apply.

The four choices intentionally omit "insufficient information": making that
the unique correct option would change this into a question about detecting
ambiguity. Consequently the unchanged single-best-answer instructions force
a choice even when the supplied facts do not resolve it. Document this design
constraint when interpreting the model's token probabilities; these are not
automatically calibrated probabilities of the possible underlying situations.

No fixed 50/50 or other numerical sampling probability is specified. Nevertheless,
a model could still give a fixed uncertain distribution or become deterministic.
This set cannot guarantee nontrivial martingale-consistent updating. Measure
uncertainty, individual trajectories, branch movement, and conditional residuals;
do not rely on residual size alone. Run paired versions as separate conditions:
the resolving fact is not introduced partway through a trajectory.

## GPQA evaluation

`GPQADataset` combines `Correct Answer` and the three `Incorrect Answer` columns
into four A-D choices before prompts reach the model. All four answers are
shuffled once during dataset preparation, using a per-row seed derived from
`shuffle_seed` (default: 42). Repeated accesses, trajectories and model runs with
the same dataset ordering and shuffle seed retain the same answer mapping. The
gold label is updated after shuffling and remains evaluation metadata.

The shared config `configs/_base_/gpqa.yaml` defaults to `gpqa_main`. GPQA's
Hugging Face split is named `train`; the config exposes it as `data.test` for
evaluation. Use `--split test` (the runner default), not `--split all`: this config
does not create artificial training/validation aliases for the same questions.

Model configs:

- `configs/gpqa_gpt4o_mini/gpqa_gpt4o_mini.yaml`
- `configs/gpqa_deepseek_v4_pro/gpqa_deepseek_v4_pro.yaml`
- `configs/gpqa_qwen2_7b/gpqa_qwen2_7b.yaml`

From the repository root, for example:

```bash
python tools/martingale_property.py \
    --config configs/gpqa_gpt4o_mini/gpqa_gpt4o_mini.yaml \
    --work-dir data/results_gpqa_main \
    --mode sampling --split test --n-samples 30 --K 20 --J 1 --seed 60
```

This uses the existing runner's history-continuation rule without changing it.
`--seed` controls the experiment's question selection; option ordering is
controlled separately by `data.test.shuffle_seed`.

To select Diamond, add
`--cfg-options data.test.dataset_cfg.name=gpqa_diamond` and choose a separate
work directory (for example `data/results_gpqa_diamond`) to preserve both runs.
Keep `data.test.shuffle_seed` identical across models for matched comparisons.

Access to the [official Hugging Face dataset](https://huggingface.co/datasets/Idavidrein/gpqa)
requires accepting its access conditions and authenticating with an authorized
Hugging Face account (for example via `hf auth login`). The adapter uses the
standard Hugging Face authentication mechanism; do not put tokens in configs.
The example command makes model calls and requires that provider's normal setup.

Offline checks use synthetic rows and a mock probability provider; they do not
download GPQA, load model weights, or make API calls:

```bash
python -m unittest discover -s tests -p 'test_gpqa_dataset.py' -v
```

## Repeated scoring to reduce API noise (`--prompt-rep`)

API providers do not return identical probabilities for an identical prompt:
requests can be served by different backends, and GPU arithmetic is not exactly
reproducible. Section 23 of `tools/martingale_property_test_sampling_v2.ipynb`
measures this noise from prompts that the experiment already sends more than once.

`--prompt-rep R` (sampling mode only) scores every prompt with R separate requests
and uses the arithmetic mean of the R label-probability vectors:

```bash
.venv/bin/python tools/martingale_property.py \
    --config configs/ambiguous_mcqa_gpt4o_mini/ambiguous_mcqa_gpt4o_mini.yaml \
    --work-dir data/results_mp_ambiguous_mcqa_rep5 \
    --mode sampling --split test --n-samples 5 --K 50 --J 5 --seed 60 --prompt-rep 5
```

- The default `1` makes one call per prompt: results and logs are unchanged.
  `api_model.prompt_rep` in a model config sets a default; the CLI flag overrides it.
  Iterative mode rejects values other than 1.
- Cost is R times the scoring calls (4,905 → 24,525 calls for the command above).
  If calls are independent, the noise standard deviation shrinks roughly like 1/√R.
- Each repetition is its own request, not `n=R` choices of one request (those
  typically share one forward pass of the prompt).
- Returned probabilities are the mean over repetitions; class scores are the log of
  that mean (normalized over the prompt's valid labels; absent labels keep the usual
  finite floor). With R = 1 the scores stay the raw provider log-probabilities.
- The raw log keeps one record per call with that call's `resulting_probs`, plus
  `query_id`, `prompt_repetitions`, `repeat_index`, `averaged_probs` and
  `averaged_class_scores`. Result metadata stores `prompt_repetitions` and
  `repetition_aggregation`.
- Local Hugging Face scoring is deterministic, so R > 1 only repeats identical
  forward passes (a warning is logged).
- Averaging reduces call-to-call noise; it does not remove systematic differences
  between backends. A run served by several backends averages over that mix.

Offline tests (mocked providers, no API calls):

```bash
MPLCONFIGDIR=/tmp/codex-prompt-mpl .venv/bin/python -m unittest discover -s tests -p 'test_prompt_repetition.py' -v
```

## Prompt ladder: which wording keeps the model martingale-consistent?

Each variant changes **one** thing compared with the variant it is built on, so a change in
behaviour can be traced back to that one change. Exact messages for t = 0..5:
`examples/prompt_previews/ladder/` (regenerate with `tools/prompt_ladder.py preview`).

| id | variant (prompt file) | built on | the one change |
|---|---|---|---|
| V0 | `configs/prompts/legacy.yaml` | – | baseline |
| V1 | `configs/prompts/labels.yaml` | V0 | neutral HISTORY block, same format from t=0 |
| V2 | `configs/prompts/ladder/labels_sampling_aware.yaml` | V1 | history = random samples, not verified answers |
| V3 | `configs/prompts/ladder/labels_sampling_aware_no_flip.yaml` | V2 | a sampled label is not a challenge |
| V4 | `configs/prompts/ladder/next_draw.yaml` | V1 | task: predict the next random draw (`task_framed`) |
| V5 | `configs/prompts/ladder/next_draw_urn_n4.yaml` | V4 | explicit Pólya-urn rule, N = 4 (instructed) |
| V6 | `configs/prompts/ladder/labels_sampling_aware_no_flip_urn_n4.yaml` | V3 | explicit Pólya-urn rule, N = 4 (instructed) |
| C1 | `configs/prompts/ladder/control_ignore_history.yaml` | V1 | control: ignore the history |
| C2 | `configs/prompts/ladder/control_challenge.yaml` | V0 | control: reconsider previous answers |

`strategy: task_framed` is `configurable` with both task sentences replaced by literal text
(`params.system_task`, `params.user_task`). Older prompt files render exactly as before.

```bash
.venv/bin/python tools/prompt_ladder.py preview                                   # read the prompts, no calls
.venv/bin/python tools/prompt_ladder.py run --model qwen2_7b --stage screen        # local, free
.venv/bin/python tools/prompt_ladder.py run --model gpt4o_mini --stage screen --dry-run
.venv/bin/python tools/prompt_ladder.py run --model gpt4o_mini --stage screen
.venv/bin/python tools/prompt_ladder.py compare data/prompt_ladder/screen          # one Excel table
```

- `screen`: K=4, J=2, prompt_rep 5 (1 for local models): 625 calls per variant and dataset
  (5 questions). `full`: K=15, J=5, prompt_rep 5, for the best two or three variants
  (`--variants legacy next_draw ...`).
- Results: `data/prompt_ladder/<stage>/<variant>/<dataset>_<model>/martingale_check/sampling/`.
  Finished runs are skipped, so a stopped sweep can be restarted with the same command.
- `compare` writes `prompt_ladder_comparison.xlsx` (drift share per window, residual vs. scoring
  noise, reaction to the favourite's first appearance, p0 guardrails, verdict) and an
  `update_rule_analysis.xlsx` next to every run. Edit `THRESHOLDS` in `tools/prompt_ladder.py`
  before looking at results.

History probe (fixed, hand-built histories instead of sampled ones; per question about 25 prompts):

```bash
.venv/bin/python tools/history_probe.py \
    --config configs/ambiguous_mcqa_gpt4o_mini/ambiguous_mcqa_gpt4o_mini.yaml \
    --prompt-config configs/prompts/ladder/next_draw.yaml \
    --work-dir data/prompt_ladder/probe/next_draw --prompt-rep 5
```

It writes `history_probe.xlsx`: first reaction to every label, the urn strength N and schedule
slope when the favourite / runner-up is drawn repeatedly, and the order effect of (f, f, s).

Offline tests (mock models, no API calls):

```bash
.venv/bin/python -m unittest tests/test_prompt_ladder.py tests/test_history_probe.py -v
```

### GPT-6 Luna

The `gpt6_luna` configs mirror every `gpt4o_mini` dataset config. For example:

```bash
.venv/bin/python tools/martingale_property.py \
    --config configs/ambiguous_mcqa_gpt6_luna/ambiguous_mcqa_gpt6_luna.yaml \
    --work-dir data/results_mp_gpt6_luna_ambiguous_mcqa \
    --mode sampling --split test --n-samples 5 --K 20 --J 5 --seed 60 --prompt-rep 5
```

Use the same `OPENAI_API_KEY` and optional `--prompt-config` as for GPT-4o mini.
The model ID is `gpt-6-luna`. Its base config explicitly sets
`api_model.reasoning_effort: "none"`: reasoning must be disabled for this
temperature/logprob scoring protocol. The provider forwards that setting and
records it in the sampling result metadata; existing configs omit it and retain
their previous request settings. This experiment therefore evaluates Luna with
reasoning disabled, not its default reasoning mode.

Sampling keeps temperature 0.5. It requests `top_logprobs=5` for GPT-6 Luna
and its dated snapshots, and `20` for other models. Luna's config sets
`max_completion_tokens=16` because a budget of 1 produced an output-limit
error. This is an initial budget to try, not a documented minimum. Override it
with `--cfg-options api_model.max_completion_tokens=32` if needed. Other
configs retain the default budget of 1. OpenAI sampling always scores only
the first output-token position, regardless of the allowed completion length;
it never searches later generated text for an answer letter. The actual budget
and scoring position are recorded in the logs and sampling metadata.
Dataset preparation, prompt selection, label sampling, and branch weighting are
shared with GPT-4o mini. `--prompt-rep 5` repeats every scoring call five times;
omit it for one call per prompt.

Compatibility reference: [OpenAI deployment checklist](https://developers.openai.com/api/docs/guides/deployment-checklist).

Offline validation (no API requests):

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_gpt6_luna.py' -v
```
