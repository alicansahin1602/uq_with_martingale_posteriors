"""Cross-run martingale analysis for the thesis: the computations behind tools/martingale_analysis.ipynb.

Offline only: reads saved ``martingale_sampling_results.npz`` files and makes no model calls.

Notation (every distance is total variation, TV = half the L1 distance)
------------------------------------------------------------------------
    Q, R, K    questions, trajectories per question, stored steps per trajectory
    p_t        answer distribution after t sampled answers (the current belief)
    b_{t,y}    the next distribution if answer y were appended to the history
    D_t        TV(sum_y p_t(y) b_{t,y}, p_t)       martingale residual; 0 for a martingale
    J_t        sum_y p_t(y) TV(b_{t,y}, p_t)       expected movement; always 0 <= D_t <= J_t
    G_t        1 - sum_c p_t(c)^2                  Gini uncertainty (0 = one answer certain)
    frozen     J_t < frozen_j: appending any answer barely changes the belief
    drift_t    TV(mean_j p_{j,t}, mean_j p_{j,0})  how far the average belief has moved
    A_t        sum_{s<t} r_s along a path           predictable (Doob) part of p_t - p_0; 0 for
                                                     a martingale, the rest is sampling luck

The unit of inference is the question. Every interval resamples whole questions (all of
their trajectories and steps together).

Answer labels that do not exist for a question (e.g. 'E' on a four-option question) are
removed and every distribution is renormalised over the real options.
"""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd


RESULT_FILE = 'martingale_check/sampling/martingale_sampling_results.npz'

# Display order: roughly easy -> hard -> ambiguous. Unknown names are appended alphabetically.
KNOWN_DATASETS = ('arc_e', 'arc_c', 'csqa', 'gpqa', 'ambiguous_mcqa')
DATASET_LABELS = {
    'arc_e': 'ARC-Easy', 'arc_c': 'ARC-Challenge', 'csqa': 'CommonsenseQA', 'gpqa': 'GPQA',
    'ambiguous_mcqa': 'Ambiguous MCQA',
}
MODEL_ORDER = ('gpt4o_mini', 'deepseek_v4_pro', 'qwen2_7b')
MODEL_LABELS = {'gpt4o_mini': 'GPT-4o mini', 'deepseek_v4_pro': 'DeepSeek V4 Pro', 'qwen2_7b': 'Qwen2-7B'}

# Analysis choices, not established thresholds. All of them are written to the output folder.
DEFAULT_SETTINGS = {
    'frozen_j': 0.01,              # J_t below this = frozen step (the model barely reacts)
    'n_boot': 5000,                # question resamples for every interval
    'ci_level': 0.95,
    'seed': 20261015,
}


def make_settings(**overrides):
    """DEFAULT_SETTINGS with overrides; unknown names and impossible values raise."""
    unknown = sorted(set(overrides) - set(DEFAULT_SETTINGS))
    if unknown:
        raise ValueError(f'Unknown setting(s): {unknown}. Known: {sorted(DEFAULT_SETTINGS)}')
    s = {**DEFAULT_SETTINGS, **overrides}
    if not 0 < s['ci_level'] < 1:
        raise ValueError('ci_level must lie in (0, 1).')
    if int(s['n_boot']) < 200:
        raise ValueError('n_boot must be at least 200.')
    if s['frozen_j'] < 0:
        raise ValueError('frozen_j must be non-negative.')
    return s


# ---------------------------------------------------------------------------
# 1. Finding and loading runs
# ---------------------------------------------------------------------------

def identify_run(folder_name, known_datasets=KNOWN_DATASETS):
    """'arc_c_gpt4o_mini' -> ('arc_c', 'gpt4o_mini'); (None, None) for an unknown dataset."""
    for dataset in sorted(known_datasets, key=len, reverse=True):
        if folder_name.startswith(dataset + '_'):
            return dataset, folder_name[len(dataset) + 1:]
    return None, None


def _order_key(value, order):
    return (order.index(value), '') if value in order else (len(order), str(value))


def ordered(values, order):
    """Unique values sorted by a preferred order; unknown values last, alphabetically."""
    return sorted(dict.fromkeys(values), key=lambda v: _order_key(v, list(order)))


def resolve_folder(folder, data_root):
    """A results folder given by name (under data_root) or as a path."""
    path = Path(folder).expanduser()
    if not path.is_absolute():
        candidate = Path(data_root) / path
        path = candidate if candidate.is_dir() else path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f'Results folder not found: {folder} (looked in {data_root} and as a path)')
    return path


def find_runs(results_dirs, data_root, datasets=None, models=None, exclude_runs=(),
              known_datasets=KNOWN_DATASETS):
    """One row per saved run below the given results folders.

    results_dirs  folder name(s) under data_root (e.g. 'results_mp_sampling_extended') or paths
    datasets      None = all; otherwise e.g. ['arc_c', 'gpqa']
    models        None = all; otherwise e.g. ['gpt4o_mini']
    exclude_runs  run folder names ('arc_c_gpt4o_mini') or '<results folder>/<run>'

    The same dataset and model may appear only once: two versions of one run would be mixed
    into the same figures. Choose one with the filters above.
    """
    if isinstance(results_dirs, (str, Path)):
        results_dirs = [results_dirs]
    rows, unknown = [], []
    for item in results_dirs:
        folder = resolve_folder(item, data_root)
        for path in sorted(folder.glob('**/' + RESULT_FILE)):
            run_folder = path.parents[2].name
            dataset, model = identify_run(run_folder, known_datasets)
            if dataset is None:
                unknown.append(str(path))
                continue
            rows.append(dict(run=run_folder, dataset=dataset, model=model,
                             results_folder=folder.name, path=path))
    if unknown:
        warnings.warn(f'{len(unknown)} run(s) skipped: unknown dataset prefix (add it to known_datasets): '
                      + ', '.join(unknown[:5]))
    if not rows:
        raise FileNotFoundError(f'No {RESULT_FILE} found below {list(results_dirs)}.')
    registry = pd.DataFrame(rows)
    keep = pd.Series(True, index=registry.index)
    if datasets is not None:
        keep &= registry.dataset.isin(list(datasets))
    if models is not None:
        keep &= registry.model.isin(list(models))
    excluded = set(exclude_runs or ())
    keep &= ~(registry.run.isin(excluded) | (registry.results_folder + '/' + registry.run).isin(excluded))
    registry = registry.loc[keep]
    if registry.empty:
        raise ValueError(f'No runs left after the filters DATASETS={datasets}, MODELS={models}, '
                         f'EXCLUDE_RUNS={sorted(excluded)}.')
    duplicated = registry[registry.duplicated(['dataset', 'model'], keep=False)]
    if len(duplicated):
        listing = '\n'.join(f'  {r.results_folder}/{r.run}' for r in duplicated.itertuples())
        raise ValueError('The same dataset and model were found more than once:\n' + listing +
                         '\nKeep one of them with DATASETS, MODELS or EXCLUDE_RUNS '
                         "(e.g. EXCLUDE_RUNS = ['<results folder>/<run>']).")
    registry = registry.assign(
        _d=[_order_key(d, list(known_datasets)) for d in registry.dataset],
        _m=[_order_key(m, list(MODEL_ORDER)) for m in registry.model])
    return registry.sort_values(['_d', '_m']).drop(columns=['_d', '_m']).reset_index(drop=True)


def valid_label_mask(run):
    """(Q, C) bool: answer labels that exist for each question.

    Newer runs save 'valid_class_mask'. For older runs the 'A) ...' choice lines of the
    prompt are read; tiny imputed probabilities are not evidence that a label exists.
    """
    probs = np.asarray(run['probs'])
    n_questions, n_classes = probs.shape[0], probs.shape[-1]
    if 'valid_class_mask' in run:
        return np.asarray(run['valid_class_mask'], bool)
    labels = label_names(run)
    prompts = run.get('input_texts', [''] * n_questions)
    mask = np.ones((n_questions, n_classes), bool)
    for q, prompt in enumerate(prompts):
        found = re.findall(r'(?m)^([A-Z])\)\s+', str(prompt))
        if found:
            mask[q] = [label in found for label in labels]
    return mask


def label_names(run):
    n_classes = np.asarray(run['probs']).shape[-1]
    return [str(x) for x in run['metadata'].get('label_chars', [chr(65 + c) for c in range(n_classes)])]


def run_info(path, run):
    """Short description of a run, taken from its folder names and saved metadata."""
    meta = run['metadata']
    cfg = meta.get('prompt_cfg') or {}
    cfg = cfg if isinstance(cfg, dict) else {}
    legacy = cfg.get('strategy', 'legacy') == 'legacy'
    # Runs started with --prompt-config save the file name (two prompts can share format/treatment).
    prompt = meta.get('prompt_name') or (
        'legacy' if legacy else f"{cfg.get('history_format')}/{cfg.get('treatment')}")
    Q, J, K, C = np.asarray(run['probs']).shape
    return {
        'results_folder': path.parents[3].name,
        'run': path.parents[2].name,
        'model': meta.get('model_identifier', ''),
        'prompt': prompt,
        'prompt_fingerprint': meta.get('prompt_fingerprint', ''),
        'prompt_repetitions': meta.get('prompt_repetitions', 1),
        'temperature': (meta.get('decoding_parameters') or {}).get('temperature', meta.get('temperature')),
        'questions': Q, 'trajectories': J, 'steps': K, 'labels': C,
    }


def load_run(npz_path):
    """Read one saved run; adds 'valid' (label mask) and 'info' (description)."""
    path = Path(npz_path)
    with np.load(path, allow_pickle=True) as saved:  # pickle: this project's own metadata
        run = {key: saved[key] for key in saved.files}
    meta = run.get('metadata')
    run['metadata'] = meta.item() if isinstance(meta, np.ndarray) else (meta or {})
    run['valid'] = valid_label_mask(run)
    run['info'] = run_info(path, run)
    return run


def _check_run(run):
    probs = np.asarray(run['probs'])
    if probs.ndim != 4 or probs.shape[2] < 2:
        raise ValueError(f'probs must have shape (Q, R, K>=2, C), got {probs.shape}')
    Q, R, K, C = probs.shape
    if np.asarray(run['branch_probs']).shape != (Q, R, K - 1, C, C):
        raise ValueError(f'branch_probs has shape {np.asarray(run["branch_probs"]).shape}, '
                         f'expected {(Q, R, K - 1, C, C)}')
    if np.asarray(run['labels']).shape[:2] != (Q, R) or np.asarray(run['labels']).shape[2] < K - 1:
        raise ValueError('labels do not match probs.')


def load_runs(registry):
    """Load every run of the registry. A run that cannot be read (e.g. still being written)
    is reported in the second return value instead of stopping the whole analysis."""
    runs, problems = {}, []
    for row in registry.itertuples():
        try:
            run = load_run(row.path)
            _check_run(run)
        except Exception as error:  # noqa: BLE001 - report every unreadable run, keep the rest
            problems.append(dict(run=row.run, results_folder=row.results_folder,
                                 problem=f'{type(error).__name__}: {error}'))
            continue
        run.update(name=row.run, dataset=row.dataset, model=row.model,
                   results_folder=row.results_folder, path=Path(row.path))
        runs[row.run] = run
    return runs, pd.DataFrame(problems, columns=['run', 'results_folder', 'problem'])


def question_text(prompt, limit=110):
    """The question sentence of a saved prompt, shortened for figure titles."""
    text = str(prompt)
    found = re.search(r'Question:\s*(.*?)\n\s*Choices:', text, flags=re.S)
    text = ' '.join((found.group(1) if found else text).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


# ---------------------------------------------------------------------------
# 2. Quantities at every visited history
# ---------------------------------------------------------------------------

def _restrict(x, valid):
    """Zero labels that do not exist and renormalise; rows that sum to 0 stay 0."""
    x = np.where(valid, np.asarray(x, float), 0.0)
    total = x.sum(-1, keepdims=True)
    return np.divide(x, total, out=np.zeros_like(x), where=total > 0)


def tv(a, b):
    return 0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum(-1)


def gini(p):
    return np.clip(1.0 - np.square(np.asarray(p, float)).sum(-1), 0.0, 1.0)


def run_arrays(run, settings):
    """Every per-history quantity of one run, as arrays with axes (question, trajectory, step)."""
    probs = np.asarray(run['probs'], float)
    branch_raw = np.asarray(run['branch_probs'], float)
    Q, R, K, C = probs.shape
    T = K - 1
    valid = np.asarray(run['valid'], bool)
    p = _restrict(probs, valid[:, None, None, :])
    branch = _restrict(branch_raw, valid[:, None, None, None, :])
    scored = branch_raw.sum(-1) > 0                                  # branch y was queried
    current = p[:, :, :-1, :]
    expected = np.einsum('...y,...yc->...c', current, branch)
    residual = expected - current
    branch_tv = tv(branch, current[..., None, :])
    movement = (current * np.where(scored, branch_tv, 0.0)).sum(-1)

    # Doob decomposition of every path: p_t - p_0 = A_t + N_t, with the predictable part
    # A_t = sum_{s<t} r_s (0 for a martingale) and the martingale part N_t (sampling luck).
    sampled = np.asarray(run['labels'], int)[:, :, :T]
    chosen = np.take_along_axis(branch, sampled[..., None, None], axis=-2)[..., 0, :]
    predictable = np.concatenate([np.zeros_like(p[:, :, :1]), residual.cumsum(2)], axis=2)   # (Q, R, K, C)
    displacement = p - p[:, :, :1]

    true = np.asarray(run.get('true_labels', np.full(Q, -1)), int).reshape(-1)[:Q]
    has_truth = true >= 0
    argmax = p.argmax(-1)                                             # (Q, R, K)
    correct = np.where(has_truth[:, None, None], argmax == true[:, None, None], False)
    indices = np.asarray(run.get('data_indices', np.arange(Q))).reshape(-1)[:Q]
    texts = run.get('input_texts')
    return dict(
        Q=Q, R=R, K=K, T=T, C=C, valid=valid, p=p, current=current, branch=branch, scored=scored,
        expected=expected, residual=residual,
        sampled=sampled,                                              # (Q, R, T): answer drawn at each step

        continuation_error=float(np.abs(chosen - p[:, :, 1:]).max()),
        drift=tv(displacement.mean(1), 0),                            # (Q, K): average belief vs p_0
        predictable_drift=tv(predictable.mean(1), 0),                 # (Q, K): average of A_t
        martingale_part=tv((displacement - predictable).mean(1), 0),  # (Q, K): average of N_t
        D=tv(expected, current), J=movement, G=gini(current), max_p=current.max(-1),
        frozen=movement < settings['frozen_j'],
        has_truth=has_truth, true=true, correct=correct,
        flip=argmax[:, :, -1] != argmax[:, :, 0],                    # (Q, R)
        p0=p[:, :, 0, :].mean(1),                                     # (Q, C)
        dataset_index=indices,
        question_text=[question_text(texts[q]) if texts is not None else '' for q in range(Q)],
        unscored_weight=float(np.where(scored, 0.0, current).max()) if (~scored).any() else 0.0,
    )


# ---------------------------------------------------------------------------
# 3. Validation: does the artifact implement the stated residual and sampling rule?
# ---------------------------------------------------------------------------

def replay_sampling(run):
    """Replay every trajectory seed: were the continuations drawn from p_t (not argmax)?"""
    probabilities = np.asarray(run['probs'], float)[:, :, :-1, :]
    labels = np.asarray(run['labels'], int)[:, :, :probabilities.shape[2]]
    non_argmax = float((labels != probabilities.argmax(-1)).mean())
    if 'trajectory_seeds' not in run:
        return dict(seed_replay_share=np.nan, non_argmax_share=non_argmax, sampling='no saved seeds')
    replay = np.empty_like(labels)
    for q, j in np.ndindex(labels.shape[:2]):
        rng = np.random.default_rng(int(run['trajectory_seeds'][q, j]))
        replay[q, j] = [rng.choice(probabilities.shape[-1], p=x / x.sum()) for x in probabilities[q, j]]
    share = float((replay == labels).mean())
    if share == 1.0:
        verdict = 'sampling reproduced' if non_argmax > 0 else 'reproduced (all draws were argmax)'
    else:
        verdict = 'NOT reproduced'
    return dict(seed_replay_share=share, non_argmax_share=non_argmax, sampling=verdict)


def integrity_row(name, run, arrays):
    probs = np.asarray(run['probs'], float)
    branch = np.asarray(run['branch_probs'], float)
    current = probs[:, :, :-1, :]
    residual_full = np.einsum('...y,...yc->...c', current, branch) - current
    saved = run.get('residuals')
    reconstruction = (float(np.abs(np.asarray(saved) - residual_full).max())
                      if saved is not None and np.shape(saved) == residual_full.shape else np.nan)
    scored = arrays['scored']
    normalisation = max(float(np.abs(probs.sum(-1) - 1).max()),
                        float(np.abs(np.where(scored, branch.sum(-1) - 1, 0)).max()))
    invalid_mass = float((current * ~arrays['valid'][:, None, None, :]).sum(-1).max())
    finite = bool(np.isfinite(probs).all() and np.isfinite(branch).all())
    ok = (finite and normalisation < 1e-6 and arrays['continuation_error'] < 1e-6
          and (np.isnan(reconstruction) or reconstruction < 1e-6))
    return dict(run=name, finite=finite, max_residual_reconstruction_error=reconstruction,
                max_normalisation_error=normalisation, max_invalid_label_mass=invalid_mass,
                max_weight_on_unscored_branch=arrays['unscored_weight'],
                max_continuation_error=arrays['continuation_error'],
                **replay_sampling(run), integrity='PASS' if ok else 'FAIL')


# ---------------------------------------------------------------------------
# 4. Replicate prompts: the pairs behind the scoring noise of section 3.6
# ---------------------------------------------------------------------------

def _texts(run, key, shape):
    if key not in run:
        return np.full(shape, '', dtype=object)
    values = np.asarray(run[key], dtype=object)
    if values.shape != shape:
        raise ValueError(f'{key} has shape {values.shape}, expected {shape}.')
    return values


def prompt_shows_probabilities(run):
    cfg = run.get('metadata', {}).get('prompt_cfg') or {}
    cfg = cfg if isinstance(cfg, dict) else {}
    return cfg.get('strategy', 'legacy') != 'legacy' and 'mean_probs' in str(cfg.get('history_format', ''))


def replicate_groups(run, arrays):
    """Trajectories of a question that sent identical current AND branch prompts at the same step
    (always the case at step 0). Their readings differ only by scoring noise (noise_by_window).

    Returns dict(groups, note): one row of groups per (question, step) with two or more such
    trajectories and their positions; note says why groups are missing or limited (else None).
    """
    Q, R, T, C = arrays['residual'].shape
    columns = ['question', 'step', 'replicates', 'trajectories']
    if 'prompt_history' not in run or 'branch_prompt_history' not in run:
        return dict(groups=pd.DataFrame(columns=columns), note='no prompt texts saved: noise not estimated')
    max_step = 0 if prompt_shows_probabilities(run) else None
    user = _texts(run, 'prompt_history', (Q, R, T + 1))
    system = _texts(run, 'system_prompt_history', (Q, R, T + 1))
    branch_user = _texts(run, 'branch_prompt_history', (Q, R, T, C))
    branch_system = _texts(run, 'branch_system_prompt_history', (Q, R, T, C))
    groups = defaultdict(list)
    for q, j, t in np.ndindex(Q, R, T):
        if max_step is not None and t > max_step:
            continue
        key = (q, t, str(system[q, j, t] or ''), str(user[q, j, t]),
               tuple(str(x or '') for x in branch_system[q, j, t]),
               tuple(str(x or '') for x in branch_user[q, j, t]))
        groups[key].append(j)
    rows = [dict(question=q, step=t, replicates=len(js), trajectories=tuple(js))
            for (q, t, *_), js in groups.items() if len(js) >= 2]
    note = 'prompt shows earlier probabilities: noise from step 0 only' if max_step == 0 else None
    return dict(groups=pd.DataFrame(rows, columns=columns), note=note)


# ---------------------------------------------------------------------------
# 5. Bootstrap helpers
# ---------------------------------------------------------------------------

def question_weights(n_questions, settings):
    """(n_boot, Q): how often each question appears in a resample of whole questions."""
    rng = np.random.default_rng(settings['seed'])
    return rng.multinomial(n_questions, np.full(n_questions, 1 / n_questions), size=int(settings['n_boot']))


def ratio_ci(numerator_q, denominator_q, weights, settings):
    """Percentile interval of sum(numerator) / sum(denominator) over resampled questions."""
    if len(numerator_q) < 2:
        return np.nan, np.nan
    denominator = weights @ denominator_q
    ok = denominator > 0
    if not ok.any():
        return np.nan, np.nan
    draws = (weights[ok] @ numerator_q) / denominator[ok]
    tail = (1 - settings['ci_level']) / 2
    return tuple(np.quantile(draws, [tail, 1 - tail]))


def ratio_estimate(numerator_q, denominator_q, weights, settings):
    """sum(numerator) / sum(denominator) over questions, with a question-bootstrap interval."""
    numerator_q, denominator_q = np.asarray(numerator_q, float), np.asarray(denominator_q, float)
    total = denominator_q.sum()
    estimate = numerator_q.sum() / total if total > 0 else np.nan
    low, high = ratio_ci(numerator_q, denominator_q, weights, settings) if total > 0 else (np.nan, np.nan)
    return float(estimate), float(low), float(high)


def mean_estimate(values_q, weights, settings):
    values_q = np.asarray(values_q, float)
    return ratio_estimate(values_q, np.ones_like(values_q), weights, settings)


def _add(row, name, estimate):
    row[name], row[name + '_lo'], row[name + '_hi'] = estimate


# ---------------------------------------------------------------------------
# 6. The whole analysis
# ---------------------------------------------------------------------------

def analyse_runs(runs, settings):
    """Compute everything the notebook shows. Returns a dict of tables and per-run arrays."""
    arrays, replicates = {}, {}
    run_rows, question_frames, history_frames, drift_rows, integrity = [], [], [], [], []
    for name, run in runs.items():
        a = run_arrays(run, settings)
        arrays[name] = a
        replicates[name] = replicate_groups(run, a)
        W = question_weights(a['Q'], settings)
        integrity.append(integrity_row(name, run, a))
        run_rows.append(summarise_run(run, a, W, settings))
        question_frames.append(question_frame(run, a))
        history_frames.append(history_frame(run, a))
        drift_rows += drift_profile(dict(run=name, dataset=run['dataset'], model=run['model']), a, W, settings)
    return dict(
        settings=settings, arrays=arrays, replicates=replicates,
        runs=pd.DataFrame(run_rows), questions=pd.concat(question_frames, ignore_index=True),
        histories=pd.concat(history_frames, ignore_index=True), drift=pd.DataFrame(drift_rows),
        integrity=pd.DataFrame(integrity))


def summarise_run(run, a, W, settings):
    """One row per run: setup and difficulty (Table 1), mean residual D, mean movement J and D/J."""
    Q, R, T = a['D'].shape
    meta, info = run.get('metadata', {}), run.get('info', {})
    ones = np.full(Q, R * T, float)
    row = dict(run=run['name'], dataset=run['dataset'], model=run['model'],
               results_folder=run['results_folder'], model_identifier=meta.get('model_identifier', ''),
               prompt=info.get('prompt', ''), temperature=info.get('temperature'),
               questions=Q, trajectories=R, steps=a['K'], options=int(np.median(a['valid'].sum(1))))
    truth = a['has_truth']
    row['accuracy_t0'] = float(a['correct'][truth, 0, 0].mean()) if truth.any() else np.nan
    row['gini_t0'] = float(gini(a['p0']).mean())
    row['max_p_t0'] = float(a['p0'].max(-1).mean())

    D, Jm = a['D'], a['J']
    _add(row, 'D_mean', ratio_estimate(D.sum((1, 2)), ones, W, settings))
    _add(row, 'J_mean', ratio_estimate(Jm.sum((1, 2)), ones, W, settings))
    # D/J is undefined when the model never moves: it would be a ratio of rounding errors.
    _add(row, 'D_over_J', ratio_estimate(D.sum((1, 2)), Jm.sum((1, 2)), W, settings)
         if (~a['frozen']).any() else (np.nan,) * 3)
    return row


def question_frame(run, a):
    """One row per question: mean residual D and mean movement J (section 3.2)."""
    return pd.DataFrame(dict(
        run=run['name'], dataset=run['dataset'], model=run['model'],
        question=np.arange(a['Q']), dataset_index=a['dataset_index'], question_text=a['question_text'],
        D_mean=a['D'].mean((1, 2)), J_mean=a['J'].mean((1, 2))))


def history_frame(run, a):
    """One row per visited history (question, trajectory, source step)."""
    Q, R, T = a['D'].shape
    q, j, t = (x.ravel() for x in np.indices((Q, R, T)))
    labels = np.asarray(label_names(run))
    return pd.DataFrame(dict(
        run=run['name'], dataset=run['dataset'], model=run['model'],
        question=q, dataset_index=a['dataset_index'][q], trajectory=j, step=t,
        sampled_label=labels[a['sampled'].ravel()], D=a['D'].ravel(), J=a['J'].ravel(),
        gini=a['G'].ravel(), max_p=a['max_p'].ravel(), frozen=a['frozen'].ravel()))


def drift_profile(base, a, W, settings):
    """Per stored step: TV distance of the average belief to p_0 (section 2.4), averaged over
    questions, with a band that resamples questions (one set of weights for all steps)."""
    tail = (1 - settings['ci_level']) / 2
    values = a['drift']                                                 # (Q, K)
    low, high = np.quantile(W @ values / values.shape[0], [tail, 1 - tail], axis=0)
    return [dict(**base, step=t, drift=values[:, t].mean(), drift_lo=low[t], drift_hi=high[t])
            for t in range(a['K'])]


# ---------------------------------------------------------------------------
# 7. Section 2: TV distance, certainty, average belief and regression
# ---------------------------------------------------------------------------

def normalised_entropy(p, n_options):
    """Shannon entropy divided by log(number of answer options): 0 = certain, 1 = uniform.

    p (..., C); n_options broadcastable to p.shape[:-1]. With one option the entropy is 0.
    """
    p = np.asarray(p, float)
    entropy = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum(-1)
    scale = np.log(np.broadcast_to(np.asarray(n_options, float), entropy.shape))
    return np.divide(entropy, scale, out=np.zeros_like(entropy), where=scale > 0)


def tv_distance_statistics(results, thresholds=(0.01, 0.1), question_threshold=0.01, confident=0.9):
    """Descriptive statistics of the TV distance between the expected next distribution and
    the current one, over all visited histories (question x trajectory x update) of each run.

    Spread and quantiles describe the histories, which are dependent within a question;
    only the interval of the mean (whole questions resampled) accounts for that.

    movement_mean is the mean expected movement M_t = sum_y p_t(y) TV(b_{t,y}, p_t) over the same
    histories, with the same question-bootstrap interval; it is never below the mean TV distance.

    Certainty of the model at the same histories: mean top probability max_c p_t(c), mean
    normalised entropy, the share of confident histories (top probability >= `confident`)
    and the mean TV distance separately in confident and in uncertain histories.
    """
    settings = results['settings']
    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        values = a['D'].ravel()
        is_confident = a['max_p'] >= confident
        entropy = normalised_entropy(a['current'], a['valid'].sum(1)[:, None, None])
        q1, median, q3, p90, p95 = np.quantile(values, [0.25, 0.5, 0.75, 0.9, 0.95])
        ones, W = np.full(a['Q'], a['R'] * a['T'], float), question_weights(a['Q'], settings)
        mean = ratio_estimate(a['D'].sum((1, 2)), ones, W, settings)
        movement = ratio_estimate(a['J'].sum((1, 2)), ones, W, settings)   # expected movement M_t
        row = dict(run=run.run, dataset=run.dataset, model=run.model, histories=values.size,
                   mean=mean[0], mean_lo=mean[1], mean_hi=mean[2],
                   movement_mean=movement[0], movement_mean_lo=movement[1], movement_mean_hi=movement[2],
                   sd=float(values.std(ddof=1)) if values.size > 1 else np.nan,
                   min=float(values.min()), q1=q1, median=median, q3=q3, iqr=q3 - q1,
                   p90=p90, p95=p95, max=float(values.max()))
        for threshold in thresholds:
            row[f'share_above_{threshold:g}'] = float((values > threshold).mean())
        question_means = a['D'].mean((1, 2))
        row['questions'] = a['Q']
        row[f'questions_mean_above_{question_threshold:g}'] = int((question_means > question_threshold).sum())
        row.update(mean_max_p=float(a['max_p'].mean()), mean_entropy=float(entropy.mean()),
                   share_confident=float(is_confident.mean()),
                   tv_mean_confident=float(a['D'][is_confident].mean()) if is_confident.any() else np.nan,
                   tv_mean_uncertain=float(a['D'][~is_confident].mean()) if (~is_confident).any() else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def tv_distance_by_step(results):
    """Mean TV distance at every update, with its range over trajectories.

    Trajectory number j is one full replicate of the experiment over all questions (with its own
    random answers). Its curve is the mean over questions at each update; trajectory_min and
    trajectory_max are the lowest and highest of these R curves at that update. 'mean' is the mean
    over all questions and trajectories (= the mean of the R curves).
    """
    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        curves = a['D'].mean(0)                                         # (R, T): mean over questions
        for t in range(a['T']):
            rows.append(dict(run=run.run, dataset=run.dataset, model=run.model, step=t,
                             mean=float(curves[:, t].mean()), trajectory_min=float(curves[:, t].min()),
                             trajectory_max=float(curves[:, t].max()), trajectories=a['R'], questions=a['Q']))
    return pd.DataFrame(rows)


def tv_to_initial_by_step(results):
    """TV distance to the initial distribution p_0 at every stored step t = 0..K-1.

    mean             mean over questions and trajectories of TV(p_{j,t}, p_{j,0}): how far single
                     trajectories have moved from their first distribution after t sampled answers.
    trajectory_min/max  lowest and highest of the R trajectory curves (each averaged over questions),
                     as in tv_distance_by_step.
    average_belief   mean over questions of TV(mean_j p_{j,t}, mean_j p_{j,0}): the shift of the average
                     belief, which a martingale keeps near 0 (its value at the last step is 'average'
                     in first_last_statistics).
    """
    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        curves = tv(a['p'], a['p'][:, :, :1]).mean(0)                   # (R, K): mean over questions
        for t in range(a['K']):
            rows.append(dict(run=run.run, dataset=run.dataset, model=run.model, step=t,
                             mean=float(curves[:, t].mean()), trajectory_min=float(curves[:, t].min()),
                             trajectory_max=float(curves[:, t].max()),
                             average_belief=float(a['drift'][:, t].mean()),
                             trajectories=a['R'], questions=a['Q']))
    return pd.DataFrame(rows)


def first_last_statistics(results):
    """TV distance between the first stored step (no history) and the last one, per run.

    single           mean over questions and trajectories of TV(p_{j,0}, p_{j,K-1}). A martingale may
                     move far along one path, so this need not be small.
    answer_changed   share of trajectories whose most likely answer differs between the two steps.
    average          mean over questions of TV(mean_j p_{j,K-1}, mean_j p_{j,0}). A martingale keeps
                     E[p_{K-1}] = p_0, so this is small up to the luck of averaging R trajectories.
    predictable      the part of that average displacement caused by the summed residuals (Doob);
                     exactly 0 for a martingale.
    random_part      the part caused by the random answers drawn (the martingale part of Doob).
    Intervals resample whole questions.
    """
    settings = results['settings']
    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        single = tv(a['p'][:, :, -1], a['p'][:, :, 0])                  # (Q, R)
        W = question_weights(a['Q'], settings)
        row = dict(run=run.run, dataset=run.dataset, model=run.model, questions=a['Q'],
                   trajectories=a['R'], first_step=0, last_step=a['K'] - 1)
        _add(row, 'single', mean_estimate(single.mean(1), W, settings))
        row['single_median'] = float(np.median(single))
        _add(row, 'answer_changed', mean_estimate(a['flip'].mean(1), W, settings))
        _add(row, 'average', mean_estimate(a['drift'][:, -1], W, settings))
        _add(row, 'predictable', mean_estimate(a['predictable_drift'][:, -1], W, settings))
        _add(row, 'random_part', mean_estimate(a['martingale_part'][:, -1], W, settings))
        rows.append(row)
    return pd.DataFrame(rows)


def box_statistics(values, whis=1.5):
    """Box-plot statistics as in matplotlib's boxplot: quartiles with linear interpolation, whiskers at
    the most extreme values within whis x IQR of the box; values beyond them are outliers."""
    values = np.asarray(values, float).ravel()
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    inside = values[(values >= q1 - whis * iqr) & (values <= q3 + whis * iqr)]
    return dict(histories=values.size, mean=float(values.mean()), q1=q1, median=median, q3=q3, iqr=iqr,
                whisker_low=float(inside.min()), whisker_high=float(inside.max()),
                outliers=values.size - inside.size, outlier_share=1 - inside.size / values.size,
                max=float(values.max()))


def top_probability_by_step(results, whis=1.5):
    """Box-plot statistics of the top probability max_c p_t(c) at every stored step t = 0..K-1.

    One row per run and step, over the questions and trajectories of the run ('histories' = Q x R values).
    As in tv_to_initial_by_step, the last stored step is included, so there is one step more than in the
    one-step TV distance. At step 0 there is no previous answer yet, so the trajectories of a question only
    differ by scoring noise.
    """
    rows = []
    for run in results['runs'].itertuples():
        top = results['arrays'][run.run]['p'].max(-1)                    # (Q, R, K)
        for t in range(top.shape[2]):
            rows.append(dict(run=run.run, dataset=run.dataset, model=run.model, step=t,
                             **box_statistics(top[:, :, t], whis)))
    return pd.DataFrame(rows)


def _range_shares(results, key, edges, right_closed):
    """Share of the visited histories of each run whose value of arrays[key] falls in each range.
    right_closed: ranges (lower, upper], else [lower, upper). One row per run and range, lowest first."""
    edges = sorted(float(e) for e in edges)
    middle = [f'{a:g} to {b:g}' for a, b in zip(edges[:-1], edges[1:])]
    if right_closed:
        names = [f'up to {edges[0]:g}'] + middle + [f'above {edges[-1]:g}']
    else:
        names = [f'below {edges[0]:g}'] + middle + [f'{edges[-1]:g} or more']
    lowers, uppers = [0.0] + edges, edges + [1.0]
    rows = []
    for run in results['runs'].itertuples():
        values = results['arrays'][run.run][key].ravel()
        index = np.searchsorted(edges, values, side='left' if right_closed else 'right')
        counts = np.bincount(index, minlength=len(names))
        for name, lower, upper, count in zip(names, lowers, uppers, counts):
            rows.append(dict(run=run.run, dataset=run.dataset, model=run.model, range=name, lower=lower,
                             upper=upper, histories=values.size, count=int(count), share=count / values.size))
    return pd.DataFrame(rows)


def tv_distance_shares(results, edges=(0.01, 0.1, 0.5)):
    """Share of the visited histories of each run whose one-step TV distance falls in each range.

    The ranges are closed on the right, (lower, upper], like share_above_* in tv_distance_statistics:
    'up to 0.01', '0.01 to 0.1', '0.1 to 0.5', 'above 0.5'. One row per run and range, lowest range first.
    """
    return _range_shares(results, 'D', edges, right_closed=True)


def top_probability_shares(results, edges=(0.5, 0.9, 0.99)):
    """Share of the visited histories of each run whose top probability max_c p_t(c) falls in each range.

    The ranges are closed on the left, [lower, upper), like the confident share (top probability at least
    the threshold) in tv_distance_statistics: 'below 0.5', '0.5 to 0.9', '0.9 to 0.99', '0.99 or more'.
    """
    return _range_shares(results, 'max_p', edges, right_closed=False)


def pooled_regression(results, alpha=0.05):
    """Pooled OLS of the expected next probability on the current one, E[p_{t+1}(c)] = a + b p_t(c), over all
    real answer options, questions, trajectories and steps of each run.

    Standard errors are clustered by question (statsmodels, small-sample corrected, t with Q - 1 degrees of
    freedom). A martingale gives a = 0 and b = 1. Every history's probabilities sum to 1, so the fit always has
    a = (1 - b) * mean(p_t(c)): both restrictions are the same, and one test is reported, H0: b = 1
    (F test with 1 and Q - 1 degrees of freedom). Inference is left empty for a perfect or unidentified fit.
    """
    import statsmodels.api as sm

    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        mask = np.broadcast_to(a['valid'][:, None, None, :], a['current'].shape)
        x, y = a['current'][mask], a['expected'][mask]
        groups = np.broadcast_to(np.arange(a['Q'])[:, None, None, None], mask.shape)[mask]
        row = dict(run=run.run, dataset=run.dataset, model=run.model, observations=int(x.size), questions=a['Q'],
                   mean_current=float(x.mean()), intercept=np.nan, slope=np.nan, r_squared=np.nan,
                   intercept_se=np.nan, intercept_lo=np.nan, intercept_hi=np.nan,
                   slope_se=np.nan, slope_lo=np.nan, slope_hi=np.nan,
                   F=np.nan, df_num=np.nan, df_denom=np.nan, p_value=np.nan, status='not identified')
        if np.ptp(x) > 1e-10:
            ols = sm.OLS(y, np.column_stack([np.ones_like(x), x])).fit()
            row.update(intercept=float(ols.params[0]), slope=float(ols.params[1]), r_squared=float(ols.rsquared),
                       status='perfect linear fit: no inference')
            if np.abs(ols.resid).max() > 1e-12 and a['Q'] > 1:
                robust = ols.get_robustcov_results(cov_type='cluster', groups=groups, use_correction=True,
                                                   df_correction=True, use_t=True)
                se, ci = robust.bse, robust.conf_int(alpha=alpha)
                test = robust.wald_test((np.array([[0.0, 1.0]]), np.array([1.0])), use_f=True, scalar=True)
                row.update(intercept_se=float(se[0]), slope_se=float(se[1]),
                           intercept_lo=float(ci[0, 0]), intercept_hi=float(ci[0, 1]),
                           slope_lo=float(ci[1, 0]), slope_hi=float(ci[1, 1]),
                           F=float(test.statistic), df_num=float(test.df_num), df_denom=float(test.df_denom),
                           p_value=float(test.pvalue), status='question-clustered')
        rows.append(row)
    return pd.DataFrame(rows)


def extreme_histories(results, threshold=0.5):
    """Per run: the history with the largest one-step TV distance, and how many histories have a TV
    distance above the threshold and from how many questions they come.

    question/trajectory/step are array positions; top_current/top_expected/correct are option indices
    (correct is -1 when the dataset has no answer key). previous_answers are the option indices already in
    the prompt at that step (the answers drawn at steps 0..step-1 of the trajectory).
    trajectories_above_later counts the trajectories of the same question with a TV distance above the
    threshold at some step t >= 1. Step 0 is left out because its prompt (no previous answers) is the same
    in every trajectory, so it would count one situation R times.
    """
    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        D = a['D']                                                      # (Q, R, T)
        q, j, t = (int(i) for i in np.unravel_index(np.argmax(D), D.shape))
        above = D > threshold
        rows.append(dict(run=run.run, dataset=run.dataset, model=run.model, question=q,
                         dataset_index=a['dataset_index'][q], trajectory=j, step=t, tv=float(D[q, j, t]),
                         previous_answers=tuple(int(y) for y in a['sampled'][q, j, :t]),
                         trajectories_above_later=int(above[q, :, 1:].any(axis=1).sum()), trajectories=a['R'],
                         top_current=int(a['current'][q, j, t].argmax()),
                         top_expected=int(a['expected'][q, j, t].argmax()),
                         correct=int(a['true'][q]) if a['has_truth'][q] else -1,
                         histories=D.size, histories_above=int(above.sum()), share_above=float(above.mean()),
                         questions=a['Q'], questions_above=int(above.any(axis=(1, 2)).sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. Section 3: how the property is violated (timing, direction, noise) of r_t = E[p_{t+1}] - p_t
# ---------------------------------------------------------------------------
def _window_label(first, last):
    """'t = 0' or 't = 1–4' (en dash; no '≥', which a LaTeX table cannot print without extra packages)."""
    return f't = {first}' if first == last else f't = {first}–{last}'


def violation_timing(results, windows=((0, 1), (1, 5), (5, None))):
    """Size and balance of the residual in windows of updates t -> t+1 (t = 0 is the first update).

    windows   (first, stop) pairs of update indices, stop exclusive; None = up to the last update.
    One row per run and window:
      update_share     share of the run's updates that fall in the window (the reference for
                       residual_share: a residual spread evenly over the steps has residual_share = update_share)
      residual_share   share of the run's summed residual sum D_t that comes from the window
      D                mean residual D_t in the window
      moving_share     share of moving steps (J_t >= frozen_j) in the window
      D_over_J         sum D / sum J in the window: 0 = changes cancel, 1 = every change goes one way
    Every interval resamples whole questions.
    """
    settings = results['settings']
    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        D, J, moving = a['D'], a['J'], ~a['frozen']
        Q, R, T = D.shape
        W = question_weights(Q, settings)
        total = D.sum((1, 2))
        for first, stop in windows:
            stop = T if stop is None else min(stop, T)
            if first >= stop:
                continue
            w = slice(first, stop)
            n = stop - first
            row = dict(run=run.run, dataset=run.dataset, model=run.model, window=_window_label(first, stop - 1),
                       first_update=first, last_update=stop - 1, updates=n, update_share=n / T,
                       histories=Q * R * n)
            _add(row, 'residual_share', ratio_estimate(D[:, :, w].sum((1, 2)), total, W, settings))
            _add(row, 'D', ratio_estimate(D[:, :, w].sum((1, 2)), np.full(Q, R * n, float), W, settings))
            _add(row, 'moving_share', ratio_estimate(moving[:, :, w].sum((1, 2)), np.full(Q, R * n, float), W, settings))
            _add(row, 'D_over_J', ratio_estimate(D[:, :, w].sum((1, 2)), J[:, :, w].sum((1, 2)), W, settings)
                 if moving[:, :, w].any() else (np.nan,) * 3)
            rows.append(row)
    return pd.DataFrame(rows)


def noise_by_window(results, windows=((0, 1), (1, 5), (5, None))):
    """Scoring noise N_t next to the TV distance D_t, in the windows of violation_timing.

    Two trajectories j != j' of a question that sent identical prompts at step t (always the
    case at t = 0, later only when they sampled the same answers in the same order) evaluate
    the same expected next-step vector twice, so
        N_t(j, j') = TV(pbar_{j,t+1}, pbar_{j',t+1})
    is scoring noise alone. D_t is averaged over the same pairs, as (D_{j,t} + D_{j',t}) / 2,
    so after t = 0 only histories reached by two or more trajectories count. For a martingale
    scored with noise, D_t is about as large as N_t. A deterministic scorer has N_t = 0.
    One row per run and window: pairs, questions with a pair, the means D and N over the pairs
    and their ratio D_over_N (NaN without noise), with question-bootstrap intervals.
    """
    settings = results['settings']
    rows = []
    for run in results['runs'].itertuples():
        a, replicates = results['arrays'][run.run], results['replicates'][run.run]
        groups, Q, T = replicates['groups'], a['Q'], a['T']
        W = question_weights(Q, settings)
        for first, stop in windows:
            stop = T if stop is None else min(stop, T)
            if first >= stop:
                continue
            pairs, D_sum, N_sum = np.zeros(Q), np.zeros(Q), np.zeros(Q)
            inside = groups[(groups['step'] >= first) & (groups['step'] < stop)] if len(groups) else groups
            for g in inside.itertuples():
                q, t = g.question, g.step
                for i, j in combinations(g.trajectories, 2):
                    pairs[q] += 1
                    D_sum[q] += 0.5 * (a['D'][q, i, t] + a['D'][q, j, t])
                    N_sum[q] += tv(a['expected'][q, i, t], a['expected'][q, j, t])
            row = dict(run=run.run, dataset=run.dataset, model=run.model, window=_window_label(first, stop - 1),
                       first_update=first, last_update=stop - 1, pairs=int(pairs.sum()),
                       questions=int((pairs > 0).sum()), note=replicates['note'] or '')
            _add(row, 'D', ratio_estimate(D_sum, pairs, W, settings))
            _add(row, 'N', ratio_estimate(N_sum, pairs, W, settings))
            _add(row, 'D_over_N', ratio_estimate(D_sum, N_sum, W, settings))      # pairs cancel
            rows.append(row)
    return pd.DataFrame(rows)


def predictable_drift_without_first(results):
    """Predictable (Doob) drift of the average belief at the last step, with and without the first update.

    predictable_end          mean over questions of TV(mean_j sum_{s>=0} r_s, 0) (= predictable of first_last_statistics)
    predictable_end_later    the same with the first update left out, sum_{s>=1} r_s. If most of the drift remains,
                             it is not only caused by the change of prompt format at the first update.
    """
    settings = results['settings']
    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        r = a['residual']                                                  # (Q, R, T, C)
        W = question_weights(a['Q'], settings)
        row = dict(run=run.run, dataset=run.dataset, model=run.model)
        _add(row, 'predictable_end', mean_estimate(tv(r.sum(2).mean(1), 0), W, settings))
        _add(row, 'predictable_end_later', mean_estimate(tv(r[:, :, 1:].sum(2).mean(1), 0), W, settings))
        rows.append(row)
    return pd.DataFrame(rows)


def favourite_terms(a):
    """Expected change of the current favourite f = argmax p_t at every history, split by the appended answer.

    Returns arrays of shape (Q, R, T):
      p_fav         p_t(f)
      self_change   b_{t,f}(f) - p_t(f): change of f when f itself is appended
      other_change  sum_{y != f} p_t(y) (b_{t,y}(f) - p_t(f)) / (1 - p_t(f)): average change of f when another
                    answer is appended (NaN when p_t(f) = 1)
      self_part     p_t(f) * self_change: contribution of "f is appended" to the expected change of f
      other_part    sum_{y != f} p_t(y) (b_{t,y}(f) - p_t(f)) = (1 - p_t(f)) * other_change: contribution of
                    "another answer is appended"
      net           self_part + other_part = r_t(f), the expected change of f; 0 for a martingale, where
                    the two parts cancel (a Polya urn: self_part > 0, other_part < 0)
    """
    p, branch = a['current'], a['branch']                                  # (Q,R,T,C), (Q,R,T,C,C)
    f = p.argmax(-1)
    p_fav = np.take_along_axis(p, f[..., None], -1)[..., 0]
    to_f = np.take_along_axis(branch, f[..., None, None], -1)[..., 0]     # (Q,R,T,C): b_{t,y}(f) for every y
    change = to_f - p_fav[..., None]                                       # b_{t,y}(f) - p_t(f)
    is_f = np.arange(p.shape[-1]) == f[..., None]
    self_change = np.take_along_axis(change, f[..., None], -1)[..., 0]
    weighted_other = np.where(is_f, 0.0, p * change).sum(-1)
    rest = 1.0 - p_fav
    other_change = np.divide(weighted_other, rest, out=np.full_like(rest, np.nan), where=rest > 1e-12)
    self_part = p_fav * self_change
    return dict(p_fav=p_fav, self_change=self_change, other_change=other_change, self_part=self_part,
                other_part=weighted_other, net=self_part + weighted_other)


def favourite_balance(results, first_step=0, moving_only=True):
    """Does the model reinforce or abandon its current favourite? One row per run.

    Uses the histories from update first_step on, and only moving steps (J_t >= frozen_j) when moving_only
    (frozen steps add zeros). Under the martingale property the favourite's expected change is 0: what it
    gains or loses when it is appended (self_part) is cancelled by what happens when another answer is
    appended (other_part).
      self_part, other_part, net   means of favourite_terms (net > 0: herding toward the favourite;
                          net < 0: the model expects to lose confidence in its own favourite)
      self_change         mean change of the favourite when it is appended
      other_change        mean change of the favourite when another answer is appended
      net_positive_share  share of the histories with net > 0
      correct_change      mean expected change r_t(true) of the correct answer (questions with a known answer)
    """
    settings = results['settings']
    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        terms = favourite_terms(a)
        Q, R, T = a['D'].shape
        W = question_weights(Q, settings)
        use = np.broadcast_to(np.arange(T) >= first_step, (Q, R, T)) & (~a['frozen'] if moving_only else True)
        count = use.sum((1, 2)).astype(float)
        row = dict(run=run.run, dataset=run.dataset, model=run.model, first_step=first_step,
                   moving_only=moving_only, histories=int(count.sum()),
                   share_of_histories=float(count.sum() / (Q * R * max(T - first_step, 0) or 1)))
        for key in ('self_part', 'other_part', 'net', 'self_change'):
            _add(row, key, ratio_estimate(np.where(use, terms[key], 0.0).sum((1, 2)), count, W, settings))
        other = use & np.isfinite(terms['other_change'])
        _add(row, 'other_change', ratio_estimate(np.where(other, terms['other_change'], 0.0).sum((1, 2)),
                                                 other.sum((1, 2)), W, settings))
        row['net_positive_share'] = float((terms['net'][use] > 0).mean()) if use.any() else np.nan
        truth = use & a['has_truth'][:, None, None]
        if truth.any():
            true = np.clip(a['true'], 0, None)
            r_true = np.take_along_axis(a['residual'], true[:, None, None, None], -1)[..., 0]
            _add(row, 'correct_change', ratio_estimate(np.where(truth, r_true, 0.0).sum((1, 2)),
                                                       truth.sum((1, 2)), W, settings))
        else:
            _add(row, 'correct_change', (np.nan,) * 3)
        rows.append(row)
    return pd.DataFrame(rows)


def expected_change_by_probability(results, edges=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
                                   first_step=0, moving_only=True, change='expected'):
    """Mean expected change r_t(c) = E[p_{t+1}(c)] - p_t(c) of an answer option, binned by its current
    probability p_t(c). Pools every real option of the histories from update first_step on (moving steps
    only when moving_only). A martingale is 0 in every bin. Positive at low and negative at high
    probabilities: expected beliefs move toward the middle; the reverse: toward 0 and 1.
    The last bin includes 1. One row per run and bin; intervals resample whole questions.

    change='own' bins instead the change of option c in its own branch, p^{(c)}_{t+1}(c) - p_t(c), the
    branch where c itself is appended. That is one term of the expected change, so it is no martingale test
    on its own: a martingale can lower every appended answer if the other branches make up for it.
    """
    if change not in ('expected', 'own'):
        raise ValueError(f"change must be 'expected' or 'own', not {change!r}")
    settings = results['settings']
    edges = np.asarray(sorted(edges), float)
    n_bins = len(edges) - 1
    rows = []
    for run in results['runs'].itertuples():
        a = results['arrays'][run.run]
        Q, R, T = a['D'].shape
        W = question_weights(Q, settings)
        use = np.broadcast_to(np.arange(T) >= first_step, (Q, R, T)) & (~a['frozen'] if moving_only else True)
        use = use[..., None] & a['valid'][:, None, None, :]                # (Q, R, T, C)
        x = a['current']
        y = a['residual'] if change == 'expected' else np.diagonal(a['branch'], axis1=-2, axis2=-1) - x
        b = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, n_bins - 1)
        for k in range(n_bins):
            inside = use & (b == k)
            count = inside.sum((1, 2, 3)).astype(float)
            row = dict(run=run.run, dataset=run.dataset, model=run.model, bin=k, lower=edges[k],
                       upper=edges[k + 1], observations=int(count.sum()), questions=int((count > 0).sum()),
                       mean_probability=float(x[inside].mean()) if inside.any() else np.nan)
            _add(row, 'change', ratio_estimate(np.where(inside, y, 0.0).sum((1, 2, 3)), count, W, settings))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 9. Labels, formatting and saving
# ---------------------------------------------------------------------------

def dataset_label(dataset, labels=None):
    return {**DATASET_LABELS, **(labels or {})}.get(dataset, dataset)


def model_label(model, labels=None):
    return {**MODEL_LABELS, **(labels or {})}.get(model, model)


def format_ci(estimate, low=np.nan, high=np.nan, digits=3, percent=False):
    """'0.109 [0.080, 0.142]'; percentages as '44% [30%, 58%]'; '–' when undefined."""
    if estimate is None or not np.isfinite(estimate):
        return '–'
    def no_negative_zero(text):          # '-0.000' -> '0.000'
        return text[1:] if text.startswith('-') and float(text.rstrip('%')) == 0 else text

    if percent:
        f = lambda v: no_negative_zero(f'{100 * v:.0f}%')  # noqa: E731
    else:
        f = lambda v: no_negative_zero(f'{v:.{digits}f}')  # noqa: E731
    if np.isfinite(low) and np.isfinite(high):
        return f'{f(estimate)} [{f(low)}, {f(high)}]'
    return f(estimate)


def save_table(frame, out_dir, name, caption=None, label=None, index=False, latex=True, fit_width=True,
               landscape=False):
    """Write <name>.csv and (optionally) <name>.tex. Returns the written paths.

    The LaTeX table uses booktabs; with fit_width it is scaled to the line width (needs graphicx).
    landscape=True writes a sidewaystable (needs the rotating package) for very wide tables.
    Grouped columns (a two-level column index) become grouped headers.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f'{name}.csv']
    frame.to_csv(paths[0], index=index)
    if latex:
        paths.append(out_dir / f'{name}.tex')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            text = frame.to_latex(index=index, escape=True, caption=caption,
                                  label=label or f'tab:{name}', na_rep='–',
                                  float_format=lambda v: f'{v:.3f}', multicolumn_format='c')
        if fit_width:
            text = (text.replace('\\begin{tabular}', '\\centering\n\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}', 1)
                        .replace('\\end{tabular}', '\\end{tabular}%\n}', 1))
        if landscape:
            text = (text.replace('\\begin{table}', '\\begin{sidewaystable}', 1)
                        .replace('\\end{table}', '\\end{sidewaystable}', 1))
        paths[1].write_text(text)
    return paths


def save_figure(fig, out_dir, name, formats=('pdf', 'png'), dpi=300):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in formats:
        path = out_dir / f'{name}.{extension}'
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        paths.append(path)
    return paths


# Colours: the validated reference palette of the dataviz guidance. Models take the first three
# slots (they also pass the all-pairs colour-blindness checks, needed for scatter plots); answer
# options take slots 4-8, so an option never shares a colour with a model.
SERIES = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948')
LABEL_COLORS = SERIES[3:]
TEXT, TEXT_SECONDARY, GRID, AXIS = '#0b0b0b', '#52514e', '#e7e6e1', '#b9b8b1'
REFERENCE, REFERENCE_FILL = '#8c8b85', '#dcdbd5'


def model_colors(models):
    """Fixed colour per model, by position in the analysed model order (never by rank)."""
    if len(models) > 3:
        warnings.warn('More than three models: colours 4+ are not colour-blind safe in scatter plots.')
    return {model: SERIES[i % len(SERIES)] for i, model in enumerate(models)}


def apply_style(font_size=8, serif=True):
    """Matplotlib settings for print: thin marks, recessive axes, embedded fonts."""
    import logging
    import matplotlib as mpl
    from matplotlib import font_manager
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
    # Use the LaTeX look when a Computer Modern font is installed, otherwise Times or DejaVu;
    # the maths font is chosen to match the text font.
    available = {font.name for font in font_manager.fontManager.ttflist}
    serif_font = next((f for f in ('CMU Serif', 'Latin Modern Roman', 'Times New Roman') if f in available),
                      'DejaVu Serif')
    maths = {'CMU Serif': 'cm', 'Latin Modern Roman': 'cm', 'Times New Roman': 'stix'}.get(serif_font, 'dejavuserif')
    mpl.rcParams.update({
        'font.family': 'serif' if serif else 'sans-serif',
        'font.serif': [serif_font, 'DejaVu Serif'],
        'mathtext.fontset': maths if serif else 'dejavusans',
        'font.size': font_size, 'axes.titlesize': font_size + 0.5, 'axes.labelsize': font_size,
        'xtick.labelsize': font_size - 0.5, 'ytick.labelsize': font_size - 0.5,
        'legend.fontsize': font_size - 0.5, 'legend.frameon': False,
        'text.color': TEXT, 'axes.labelcolor': TEXT, 'axes.edgecolor': AXIS,
        'xtick.color': TEXT_SECONDARY, 'ytick.color': TEXT_SECONDARY,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'grid.linestyle': '-',
        'axes.axisbelow': True, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
        'lines.linewidth': 1.4, 'lines.markersize': 4.5, 'errorbar.capsize': 0,
        'figure.dpi': 130, 'savefig.dpi': 300, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.formatter.use_mathtext': True,
    })
