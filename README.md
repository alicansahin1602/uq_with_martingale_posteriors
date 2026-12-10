# Predictive Coherence and Uncertainty Quantification in LLMs via Martingale Posteriors

Code for the master's thesis of the same name (Department of Statistics, LMU Munich, 2026).

Martingale posteriors quantify uncertainty by repeatedly imputing future observations from a
predictive distribution, without a prior or a likelihood. A large language model (LLM) could
supply that predictive distribution, but only if its updates are **coherent**: when the model's
own randomly sampled answers are added to its prompt, its beliefs must not change *in
expectation*. This is the martingale property.

This repository tests that property on multiple-choice questions. A model answers the same
question repeatedly, each answer is sampled from its own answer distribution and appended to the
prompt, and at every step the expected next distribution is computed exactly by trying every
possible next answer.

**Main findings**

- On ARC and CommonsenseQA, GPT-4o mini and DeepSeek V4 Pro show only small deviations, but
  mostly because their predictions barely change. Qwen2-7B violates the property.
- On GPQA and on deliberately ambiguous questions, all three models violate the property,
  mostly in the first updates. For the API models the deviations exceed the noise of repeated
  API calls.
- Showing the history as label counts and mean probabilities reduces the deviations, but the
  predictions become almost deterministic, which is not useful for a martingale posterior.

---

## Contents

- [How the check works](#how-the-check-works)
- [Models, datasets and prompts](#models-datasets-and-prompts)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Running an experiment](#running-an-experiment)
- [Output files](#output-files)
- [Analysing the results](#analysing-the-results)
- [Reproducibility](#reproducibility)
- [Extending the code](#extending-the-code)
- [Citation](#citation)

---

## How the check works

For a question $x$ with answer labels $\mathcal{Y}$ (for example A–D), let $H_t = (y_1, \dots, y_t)$ be the
answers sampled so far and $p_t = p(\cdot \mid x, H_t)$ the model's distribution over the labels at step $t$.
The model is martingale-consistent if

$$
\mathbb{E}\left[\, p_{t+1} \mid x, H_t \,\right] = p_t .
$$

At every step of a trajectory the runner:

1. **Reads $p_t$.** The prompt contains the question, its options and the history $H_t$.
2. **Builds one branch per label.** For every $y \in \mathcal{Y}$ it appends $y$ to the history and reads the
   model's next distribution $p_{t+1}^{(y)}$.
3. **Computes the expected next distribution and the residual.**

   $$
   \bar p_{t+1} = \sum_{y \in \mathcal{Y}} p_t(y)\, p_{t+1}^{(y)}, \qquad r_t = \bar p_{t+1} - p_t .
   $$

   A martingale has $r_t = 0$, even if the individual branches move.
4. **Continues the trajectory.** It samples $Y_{t+1} \sim \mathrm{Categorical}(p_t)$ and reuses that branch's
   distribution as $p_{t+1}$, so the next step needs no extra call.

```
             ┌─ append A ─► p_{t+1}^(A) ─┐
 H_t ─► p_t ─┼─ append B ─► p_{t+1}^(B) ─┼─► weighted by p_t ─► p̄_{t+1}  vs.  p_t
             ├─ append C ─► p_{t+1}^(C) ─┤
             └─ append D ─► p_{t+1}^(D) ─┘
      sample Y_{t+1} ~ p_t, keep that branch, repeat
```

Each question is run for $J$ independent trajectories of $K$ stored steps ($p_0, \dots, p_{K-1}$). All
trajectories of a question start from the same $p_0$.

The thesis summarises the residuals with two measures. The first is the **total variation distance**
$D_t = \tfrac12 \sum_c |r_t(c)|$, which is 0 for a martingale and at most 1. The second is the
**expected branch movement** $M_t = \sum_y p_t(y)\, \mathrm{TV}(p_{t+1}^{(y)}, p_t)$, which separates
"consistent" from "does not react at all". It always holds that $0 \le D_t \le M_t \le 1$: a small $D_t$
together with a small $M_t$ means the model ignores its history rather than updating coherently.

## Models, datasets and prompts

**Models**

| Config name | Model | Access | How the label probabilities are read |
|---|---|---|---|
| `gpt4o_mini` | GPT-4o mini (`gpt-4o-mini`) | OpenAI API | log-probabilities of the top 20 tokens at the single output token, temperature 0.5 |
| `deepseek_v4_pro` | DeepSeek V4 Pro (`deepseek-v4-pro`) | DeepSeek API, thinking disabled | same as GPT-4o mini |
| `qwen2_7b` | Qwen2-7B (`Qwen/Qwen2-7B`) | local, Hugging Face | full next-token distribution after the assistant prefix `Answer: ` |

The scores of all tokens that spell a label (`A`, ` A`, `a`, …) are combined, and the result is
normalised over the question's valid labels. The APIs only return the 20 most likely tokens, so a
label that is not among them gets the small probability $\min(10^{-10},\, p_{\min}/10)$ before
normalisation. Here $p_{\min}$ is the smallest returned token probability.

**Datasets**

| Config name | Dataset | Source | Split used |
|---|---|---|---|
| `arc_e` | ARC-Easy | Hugging Face `allenai/ai2_arc` | test |
| `arc_c` | ARC-Challenge | Hugging Face `allenai/ai2_arc` | test |
| `csqa` | CommonsenseQA | Hugging Face `tau/commonsense_qa` | validation (test labels are not public) |
| `gpqa` | GPQA, main subset | Hugging Face `Idavidrein/gpqa` (gated) | its single split; options shuffled once with a fixed seed |
| `ambiguous_mcqa` | 24 custom ambiguous questions | `data/datasets/ambiguous_mcqa.json` | all |

The ambiguous questions leave out the information needed to decide between two or more options,
for example through an unresolved pronoun or a missing date. They have no correct answer
(`answer_key: null`). Only `question` and `choices` enter the prompt; the other fields
(`ambiguity_type`, `plausible_answer_keys`, `design_note`, `pair_id`) are annotations for
analysis.

**Prompt configurations** (`configs/prompts/`)

Both configurations ask for a single uppercase label and never reveal the correct answer.

<details>
<summary><code>legacy.yaml</code>: the ordered history of earlier answers (default)</summary>

```text
--- system ---
You are a multiple-choice question answering assistant. Your sole task is to select the
single best answer for each question from the provided set of labeled options.
...
PREVIOUS ANSWERS
----------------
Some questions may include a line of the form:

    Your prior answers in previous steps to this specific question were: <label>, <label>, ...

This line records the answers that were given to the same question in earlier rounds of this
session by yourself. It is provided as factual context about what was answered before. Answer
each question on its own merits based on the question text and the answer choices ...

--- user (step t = 2) ---
Return the label of the correct answer for the question below.

Question: A note says, 'Morgan called Riley after they received the award.' Exactly one of
Morgan and Riley received the award. Who received the award?
Choices:
A) Morgan
B) Riley
C) Both Morgan and Riley
D) Neither Morgan nor Riley
Your prior answers in previous steps to this specific question were: B, A
Answer:
```
</details>

<details>
<summary><code>counts_mean_probs.yaml</code>: how often each label was sampled and its mean probability so far</summary>

```text
--- system ---
You are a multiple-choice question answering assistant. Select the single best answer from
the provided options.
...
PREVIOUS ANSWERS
History records earlier sampling steps for this same question.
Times sampled counts how often each label was drawn.
Mean previous probability is the arithmetic mean of that label's normalized answer probability
over ALL preceding sampling steps, including steps when that label was not drawn. Displayed
values are rounded.
No correctness feedback was provided.
...
--- user (step t = 2) ---
Return the label of the correct answer for the question below.

Question: A note says, 'Morgan called Riley after they received the award.' ...
Choices:
A) Morgan
...

HISTORY
Completed sampling steps: 2
Label | Times sampled | Mean previous probability
A | 1 | 0.325000
B | 1 | 0.525000
C | 0 | 0.100000
D | 0 | 0.050000
Answer:
```
</details>

At step 0 there is no history: the legacy prompt omits the history line, and the counts prompt
shows no sampling steps.

## Repository structure

```
├── configs/
│   ├── _base_/                    # building blocks: one file per dataset and per model
│   ├── prompts/                   # legacy.yaml, counts_mean_probs.yaml
│   └── <dataset>_<model>/         # 15 run configs (5 datasets × 3 models)
├── data/datasets/
│   └── ambiguous_mcqa.json        # the custom ambiguous questions
├── martingale_consistency_and_posteriors/
│   ├── datasets/                  # loaders for ARC, CommonsenseQA, GPQA and local JSON files
│   ├── models/builder.py          # loads the local Hugging Face model
│   └── utils/
│       ├── martingale_helpers.py  # trajectories, branches, residuals, checkpoints, saving
│       ├── model_calls.py         # probability readers for OpenAI, DeepSeek and Hugging Face
│       ├── prompt_strategies.py   # how the answer history is written into the prompt
│       ├── prompt_types.py        # history and prompt data objects
│       └── system_prompt.py       # system prompt texts
├── tools/
│   ├── martingale_property.py     # command-line runner
│   ├── martingale_analysis.ipynb  # figures and tables of the thesis results chapter
│   └── martingale_analysis_lib.py # the calculations behind the notebook
└── pyproject.toml
```

A run config combines one dataset and one model, for example
`configs/arc_c_gpt4o_mini/arc_c_gpt4o_mini.yaml`:

```yaml
_base_: ['../_base_/arc_c.yaml', '../_base_/gpt4o_mini.yaml']
```

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/alicansahin1602/uq_with_martingale_posteriors.git
cd uq_with_martingale_posteriors
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For the analysis notebook, also install Jupyter with `pip install -e ".[dev]"`.

For Qwen2-7B on a GPU, install the PyTorch build for your CUDA version first
(see [pytorch.org](https://pytorch.org/get-started/locally/)), then run `pip install -e .`.
The model needs about 16 GB of GPU memory in bfloat16. Without a GPU it runs on the CPU, which
is very slow.

**API keys.** Put the key for the provider you use in a `.env` file in the project root
(it is git-ignored) or export it in your shell:

```bash
OPENAI_API_KEY=...
DEEPSEEK_API_KEY=...
```

**GPQA access.** GPQA is gated. Accept its terms on the
[dataset page](https://huggingface.co/datasets/Idavidrein/gpqa) and log in with `hf auth login`.
The other datasets download automatically.

## Running an experiment

Run from the project root. This example runs GPT-4o mini on ARC-Challenge with the thesis settings:

```bash
python -m tools.martingale_property \
    --config configs/arc_c_gpt4o_mini/arc_c_gpt4o_mini.yaml \
    --prompt-config configs/prompts/counts_mean_probs.yaml \
    --work-dir data/results_counts_mean_probs \
    --n-samples 24 --J 10 --K 15 --seed 60
```

| Option | Meaning | Default |
|---|---|---|
| `--config` | run config (`configs/<dataset>_<model>/...yaml`) | required |
| `--work-dir`, `-w` | root folder for the results | required |
| `--prompt-config` | prompt configuration from `configs/prompts/` | legacy prompt |
| `--n-samples` | number of questions $Q$, drawn at random from the split | whole split |
| `--J` | trajectories per question | 1 |
| `--K` | stored steps per trajectory, including $p_0$ ($K-1$ updates) | 20 |
| `--seed` | selects the questions and drives the label sampling | 60 (as in the thesis) |
| `--split` | `test`, `val`, `train`, or `all` (ARC and CommonsenseQA only) | `test` |
| `--prompt-rep` | score every prompt $R$ times and average, to reduce API noise | 1 |
| `--gpu-id` | GPU for the local model | 0 |
| `--cfg-options`, `-o` | override config values, e.g. `-o api_model.batch_size=4` for the local model | |
| `--overwrite` | replace existing results instead of stopping | |
| `--test-run` | quick check: 8 questions, $K = 3$ | |

**Cost.** A run makes about $Q \cdot J \cdot (K-1) \cdot C$ scoring calls, where $C$ is the
number of answer labels. With the thesis settings and four options that is about 13,500 calls
per model, dataset and prompt.

**Reproducing all thesis runs.** The thesis ran every dataset and model with both prompt
configurations, using 24 questions, 10 trajectories, 15 steps and seed 60 (the default):

```bash
for prompt in legacy counts_mean_probs; do
  for dataset in arc_e arc_c csqa gpqa ambiguous_mcqa; do
    for model in gpt4o_mini deepseek_v4_pro qwen2_7b; do
      python -m tools.martingale_property \
          --config configs/${dataset}_${model}/${dataset}_${model}.yaml \
          --prompt-config configs/prompts/${prompt}.yaml \
          --work-dir data/results_${prompt} \
          --n-samples 24 --J 10 --K 15 --seed 60
    done
  done
done
```

## Output files

Each run writes to `<work-dir>/<dataset>_<model>/martingale_check/sampling/`:

```
martingale_sampling_results.npz               # all results (see below)
<timestamp>.log                               # config and progress
raw_direct_query_responses_<timestamp>.jsonl  # every request and the raw model response
```

The main arrays in `martingale_sampling_results.npz` ($Q$ questions, $J$ trajectories, $K$ steps,
$C$ labels):

| Key | Shape | Content |
|---|---|---|
| `probs` | (Q, J, K, C) | $p_t$ at every step |
| `branch_probs` | (Q, J, K−1, C, C) | $p_{t+1}^{(y)}$; index `[..., y, :]` is the branch that appends label `y` |
| `expected_next` | (Q, J, K−1, C) | $\bar p_{t+1}$ |
| `residuals` | (Q, J, K−1, C) | $r_t = \bar p_{t+1} - p_t$ |
| `labels` | (Q, J, K−1) | index of the sampled label $Y_{t+1}$ |
| `valid_class_mask` | (Q, C) | which labels each question actually has |
| `true_labels` | (Q,) | index of the correct label; −1 if there is none (ambiguous set) |
| `data_indices` | (Q,) | row of each question in the dataset |
| `prompt_history`, `system_prompt_history` | (Q, J, K) | exact messages of every main step |
| `branch_prompt_history`, `branch_system_prompt_history` | (Q, J, K−1, C) | exact messages of every branch |
| `trajectory_seeds` | (Q, J) | seed of each trajectory's draws |
| `metadata` | dict | model, decoding parameters, prompt configuration and fingerprint, seeds |

The file also holds the raw scores (`logits`, `branch_logits`) and a few convenience summaries.
$C$ is the dataset's label count (A–E for ARC and CommonsenseQA, A–D for GPQA and the ambiguous
set). Labels a question does not have get probability 0.

Computing the two thesis measures from a results file:

```python
import numpy as np

run = np.load("data/results_counts_mean_probs/arc_c_gpt4o_mini/martingale_check/sampling/"
              "martingale_sampling_results.npz", allow_pickle=True)
p = run["probs"][:, :, :-1]          # p_t at every step that has branches, (Q, J, K-1, C)
branches = run["branch_probs"]       # p_{t+1}^{(y)}, (Q, J, K-1, C, C)

D = 0.5 * np.abs(run["expected_next"] - p).sum(-1)                   # TV distance D_t
M = (p * 0.5 * np.abs(branches - p[..., None, :]).sum(-1)).sum(-1)   # branch movement M_t

print("mean TV distance per question:", D.mean(axis=(1, 2)))
print("mean TV distance:", D.mean(), " mean branch movement:", M.mean())
print("model and decoding:", run["metadata"].item()["decoding_parameters"])
```

## Analysing the results

`tools/martingale_analysis.ipynb` turns saved runs into the figures and tables of the thesis
results chapter. It makes no model calls; the calculations are in
`tools/martingale_analysis_lib.py`. The thesis results themselves are not in the repository
(several GB), so run the experiments first.

1. Open the notebook with the project's environment as the kernel.
2. In the configuration cell, set `RESULTS_DIRS` to your work directories under `data/`, for
   example `['results_legacy']` for the loop above. Narrow the selection with `DATASETS`,
   `MODELS` and `EXCLUDE_RUNS` (`None` means all).
3. Run all cells. Figures (PDF and PNG) and tables (CSV and LaTeX) are written to
   `output/thesis/<ANALYSIS_NAME>/`, together with the analysis settings (`settings.json`).

| Section | Content |
|---|---|
| 0. Validation | checks every results file: the residuals match the stored probabilities, each next state is the branch of the drawn answer, and replaying the seeds reproduces every draw |
| 1. Setup and difficulty | accuracy of $p_0$, how uncertain $p_0$ is, and its top probability, per dataset and model |
| 2. TV distance | $D_t$ per step and its distribution, the distance to $p_0$, the shift of the average belief, the largest deviations, top probabilities, and the pooled regression of $\bar p_{t+1}(c)$ on $p_t(c)$ with a test of slope 1 |
| 3. How the property is violated | when (first, early and late updates), how one-sided ($D/M$), in which direction (reinforcing or abandoning the favourite answer), which probabilities move, and how the deviations compare with the scoring noise of the API models |

Intervals are 95% bootstrap intervals that resample whole questions, and the regression uses
standard errors clustered by question. These and the other analysis choices are set in
`SETTINGS` in the configuration cell.

## Reproducibility

- **Seeds.** `--seed` fixes which questions are selected, so all models see the same questions.
  Each trajectory draws its labels from its own seed, derived from (seed, question, trajectory),
  so results do not depend on the order in which trajectories run.
- **Resuming.** Progress is saved to `martingale_sampling_checkpoint.npz` after every finished
  trajectory. Running the same command again continues where it stopped; `--overwrite` starts
  from scratch. The checkpoint is deleted once the final results are saved.
- **Exact prompts.** Every message sent to a model is stored in the results file and the raw
  log. The metadata records the prompt configuration and a fingerprint of it.
- **API noise.** API models do not always return the same probabilities for the same prompt.
  `--prompt-rep R` sends every prompt $R$ times and averages the probabilities. The local model
  is deterministic, so repetition only adds compute there.

## Extending the code

- **Another OpenAI or DeepSeek model.** Copy `configs/_base_/gpt4o_mini.yaml` or
  `deepseek_v4_pro.yaml` and change `model_name`. The model must return token log-probabilities.
- **Another local model.** Copy `configs/_base_/qwen2_7b.yaml` and change `model_name` (any
  Hugging Face causal language model with a chat template).
- **Another dataset.**
  - For your own questions, use a JSON file with the same fields as `ambiguous_mcqa.json`
    (`question`, `choices`, `answer_key`) and the `LocalMCQADataset` type, as in
    `configs/_base_/ambiguous_mcqa.yaml`.
  - For other sources, add a dataset class registered with `@DATASETS.register_module()`.
- **Another history format.** The `configurable` prompt strategy also supports
  `history_format: labels | counts | counts_mean_probs | labels_counts_mean_probs` and
  `treatment: summary_neutral | sampling_aware`. For an entirely new format, subclass
  `PromptStrategy` in `utils/prompt_strategies.py` and register it with
  `@register_prompt_strategy("name")`.

## Citation

```bibtex
@mastersthesis{sahin2026martingale,
  author = {Sahin, Ali Can},
  title  = {Predictive Coherence and Uncertainty Quantification in LLMs via Martingale Posteriors},
  school = {Ludwig-Maximilians-Universit{\"a}t M{\"u}nchen, Department of Statistics},
  year   = {2026}
}
```

## License

MIT; see [LICENSE](LICENSE).
