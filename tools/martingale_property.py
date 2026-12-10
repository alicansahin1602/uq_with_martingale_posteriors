"""Martingale consistency check for LLM answer probabilities on MCQA datasets.

For each selected question and trajectory, the model's answer distribution p_t is
read, every possible next history (one per answer label) is scored, the expected
next-step distribution sum_y p_t[y] * p_{t+1}^{(y)} is compared with p_t, and one
label is sampled from p_t to continue the trajectory. A martingale satisfies

    E[p_{t+1} | history up to t] = p_t.

The model comes from the config's ``api_model`` section:
provider openai | deepseek (API) or huggingface (local model weights).

Example (from the project root):

    .venv/bin/python -m tools.martingale_property \\
        --config configs/arc_c_gpt4o_mini/arc_c_gpt4o_mini.yaml \\
        --prompt-config configs/prompts/counts_mean_probs.yaml \\
        --work-dir data/results_mp_sampling_extended_counts_mean_probs \\
        --n-samples 24 --K 15 --J 10 --seed 60

Results are written to <work-dir>/<config folder>/martingale_check/sampling/.
Set the API key required by the configured provider (OPENAI_API_KEY or
DEEPSEEK_API_KEY) in the environment or the project .env file.
"""

import argparse
import os
import os.path as osp
from datetime import datetime

import mmengine
import numpy as np
import torch
from dotenv import load_dotenv, find_dotenv
from torch.utils.data import ConcatDataset

from martingale_consistency_and_posteriors import (
    DATASETS,
    get_model_and_tokenizer,
    setup_logger,
    compute_martingale_metrics,
    run_martingale_sampling_check,
    save_martingale_sampling_results,
    _build_local_hf_martingale_sampling_provider,
    _build_openai_martingale_sampling_provider,
    _build_deepseek_martingale_sampling_provider,
)
from martingale_consistency_and_posteriors.utils.prompt_strategies import build_prompt_strategy


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Martingale consistency check for LLMs on MCQA datasets."
    )
    p.add_argument("--config", required=True,
                   help="Config file for the model and dataset to evaluate.")
    p.add_argument('--prompt-config', help='Optional YAML with a prompt_cfg block.')
    p.add_argument('--overwrite', action='store_true',
                   help='Allow replacing existing results in the output directory; this also '
                        'discards a saved checkpoint instead of resuming from it.')
    p.add_argument("--work-dir", "-w", required=True,
                   help="Root directory for outputs.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-id", type=int, default=0)

    # Martingale check hyper-parameters
    p.add_argument("--K", type=int, default=20,
                   help="Number of stored time points per trajectory, including p_0.")
    p.add_argument("--n-samples", type=int, default=None,
                   help="Number of questions to evaluate (None = full split).")
    p.add_argument("--J", type=int, default=1,
                   help="Number of independent trajectories per question, each restarted "
                        "fresh from the initial prompt.")
    p.add_argument("--split", default="test",
                   choices=["train", "val", "test", "all"],
                   help="Dataset split to evaluate on (default: test). 'all' concatenates "
                        "train+val+test; the split must exist in the config's data section.")
    p.add_argument("--prompt-rep", type=int, default=None,
                   help="Separate scoring calls per prompt; their label probabilities are "
                        "averaged to reduce scoring noise (overrides api_model.prompt_rep in "
                        "config; default 1 = one call).")

    # Config overrides
    p.add_argument("--cfg-options", "-o", nargs="+", action=mmengine.DictAction,
                   help="Override config values, e.g. api_model.prompt_rep=3.")

    # Quick test
    p.add_argument("--test-run", action="store_true",
                   help="Smoke test: 8 questions, K=3.")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Output path
# ---------------------------------------------------------------------------

def _build_work_dir(root: str, cfg_path: str) -> str:
    """Use the same flat output layout for every prompt strategy."""
    # 'configs/arc_c_gpt4o_mini/arc_c_gpt4o_mini.yaml'
    # -> '<root>/arc_c_gpt4o_mini/martingale_check/sampling'
    folder = osp.basename(osp.dirname(cfg_path))
    return osp.join(root, folder, "martingale_check", "sampling")


def build_sampling_provider(api_cfg, label_chars, raw_log_path, prompt_rep,
                            model=None, tokenizer=None, logger=None):
    """get_probs for api_model.provider (openai | deepseek | huggingface)."""
    provider = api_cfg.provider.lower()
    if provider == "openai":
        return _build_openai_martingale_sampling_provider(
            model_name=api_cfg.model_name,
            label_chars=label_chars,
            api=os.getenv("OPENAI_API_KEY"),
            raw_log_path=raw_log_path,
            prompt_rep=prompt_rep,
        )
    if provider == "deepseek":
        return _build_deepseek_martingale_sampling_provider(
            model_name=api_cfg.model_name,
            label_chars=label_chars,
            api=os.getenv("DEEPSEEK_API_KEY"),
            raw_log_path=raw_log_path,
            prompt_rep=prompt_rep,
        )
    if provider == "huggingface":
        if prompt_rep > 1 and logger is not None:
            logger.warning("Local next-token scoring is deterministic: repeated forward passes "
                           "normally agree exactly, so prompt_rep > 1 only adds compute.")
        return _build_local_hf_martingale_sampling_provider(
            model_name=api_cfg.model_name,
            model=model,
            tokenizer=tokenizer,
            label_chars=label_chars,
            raw_log_path=raw_log_path,
            prompt_rep=prompt_rep,
        )
    raise ValueError(
        "Only OpenAI, DeepSeek, and Hugging Face providers are supported, "
        f"not '{provider}'."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    timestamp = datetime.now().strftime("%m%d_%H%M_%S")

    # Load and optionally patch config
    cfg = mmengine.Config.fromfile(args.config)
    if args.prompt_config:
        prompt_file = mmengine.Config.fromfile(args.prompt_config)
        if set(prompt_file) != {'prompt_cfg'}:
            raise ValueError('--prompt-config must contain only a prompt_cfg block.')
        cfg.prompt_cfg = prompt_file.prompt_cfg
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    # Reject unsupported settings before dataset downloads, keys, or model loading.
    prompt_strategy = build_prompt_strategy(cfg.get('prompt_cfg'))
    cfg.prompt_cfg = prompt_strategy.config
    # Repeated scoring: CLI overrides the config; 1 keeps the single call per prompt.
    prompt_rep = (args.prompt_rep if args.prompt_rep is not None
                  else (cfg.get('api_model') or {}).get('prompt_rep', 1))
    if isinstance(prompt_rep, bool) or not isinstance(prompt_rep, int) or prompt_rep < 1:
        raise ValueError('--prompt-rep / api_model.prompt_rep must be a positive integer.')

    split_names = ["train", "val", "test"] if args.split == "all" else [args.split]
    if args.test_run:
        args.K = 3
        args.n_samples = 8
        for s in split_names:
            cfg.data[s]["subset_size"] = 8

    work_dir = _build_work_dir(args.work_dir, args.config)
    result_path = osp.join(work_dir, 'martingale_sampling_results.npz')
    if osp.exists(result_path) and not args.overwrite:
        raise FileExistsError('Results already exist. Choose another --work-dir or pass --overwrite.')
    # Runs save progress after every trajectory; running the same command again resumes.
    checkpoint_path = osp.join(work_dir, 'martingale_sampling_checkpoint.npz')
    if args.overwrite and osp.exists(checkpoint_path):
        os.remove(checkpoint_path)   # --overwrite starts fresh
    mmengine.mkdir_or_exist(work_dir)

    logger = setup_logger(
        name="martingale-check",
        filepath=osp.join(work_dir, f"{timestamp}.log"),
    )
    logger.info(f"Config:\n{'='*60}\n{cfg.pretty_text}\n{'='*60}")
    logger.info(
        f"K={args.K}  n_samples={args.n_samples}  "
        f"seed={args.seed}  split={args.split}  prompt_rep={prompt_rep}"
    )

    ## Load the API keys
    env_file = find_dotenv(usecwd=True)
    if env_file:
        load_dotenv(env_file)
    else:
        logger.warning("No .env file found; API keys must be set in the environment.")

    ## Load the dataset(s)
    splits = [DATASETS.build(cfg.data[s]) for s in split_names]
    dataset = ConcatDataset(splits) if len(splits) > 1 else splits[0]
    n_classes = splits[0].n_labels
    label_chars = splits[0].label_chars

    ## Open-source models run locally: load the model & tokenizer once
    api_cfg = cfg.api_model
    model = tokenizer = None
    batch_size = 1
    if api_cfg.provider.lower() == "huggingface":
        device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
        model, tokenizer = get_model_and_tokenizer(
            model_name_or_path=api_cfg.model_name,
            model_cfg=api_cfg.model_cfg,
            tokenizer_cfg=api_cfg.tokenizer_cfg,
            special_tokens=api_cfg.special_tokens,
            device=device,
        )
        ## Local forward passes can be batched (default 1)
        batch_size = api_cfg.get("batch_size") or 1
        logger.info(f"Local HuggingFace model: {api_cfg.model_name} on {device}")

    if prompt_rep > 1:
        logger.info(f"Each prompt is scored {prompt_rep} times; label probabilities are averaged "
                    f"(about {prompt_rep}x the scoring calls).")
    get_probs = build_sampling_provider(
        api_cfg, label_chars,
        raw_log_path=osp.join(work_dir, f"raw_direct_query_responses_{timestamp}.jsonl"),
        prompt_rep=prompt_rep, model=model, tokenizer=tokenizer, logger=logger,
    )

    ## Information logging
    logger.info(
        f"Dataset: {'+'.join(split_names)}  "
        f"size={len(dataset)}  n_classes={n_classes}"
    )
    logger.info(f"Running sampling check: K={args.K} iterations ...")

    result = run_martingale_sampling_check(
        get_probs=get_probs,
        n_classes=n_classes,
        dataset=dataset,
        K=args.K,
        n_samples=args.n_samples,
        batch_size=batch_size,
        rng=rng,
        logger=logger,
        label_chars=label_chars,
        J=args.J,
        seed=args.seed,
        prompt_strategy=prompt_strategy,
        checkpoint_path=checkpoint_path,
    )
    if args.prompt_config:
        # e.g. 'counts_mean_probs'; read by tools/martingale_analysis_lib.py
        result["metadata"]["prompt_name"] = osp.splitext(osp.basename(args.prompt_config))[0]

    # compute_martingale_metrics expects (N, K, C): summarize the first trajectory.
    metrics = compute_martingale_metrics(result["distributions"][:, 0, :, :], result["true_labels"])
    accuracy_text = (f"{metrics['accuracy_at_p0']:.4f}"
                     if np.isfinite(metrics['accuracy_at_p0'])
                     else 'N/A (no unique ground-truth answers)')

    # Log summary
    N, J_actual = result["distributions"].shape[:2]
    logger.info("=" * 60)
    logger.info("Martingale Property Check (SAMPLING) — Summary")
    logger.info(f"  Questions evaluated : {N}")
    logger.info(f"  Trajectories (J)    : {J_actual}")
    logger.info(f"  Accuracy at p0      : {accuracy_text}")
    logger.info(f"  Iterations (K)      : {args.K}")
    logger.info(f"  Mean TV drift       : {metrics['mean_tv']:.4f}  "
                f"(0 = perfect martingale, 1 = maximum drift)")
    logger.info(f"  Pass rate TV < 0.05 : {metrics['pass_rate_tv_005']:.4f}")
    logger.info(f"  Pass rate TV < 0.10 : {metrics['pass_rate_tv_010']:.4f}")
    logger.info(f"  Mean L1 drift       : {metrics['mean_l1']:.4f}")
    logger.info(
        f"  Drift profile (k=1..{args.K}): "
        + np.array2string(metrics["drift_profile"], precision=4, separator=", ")
    )
    logger.info("=" * 60)

    ## Saving the results
    save_martingale_sampling_results(work_dir=work_dir, result=result, logger=logger)
    if osp.exists(checkpoint_path):
        os.remove(checkpoint_path)   # the final results now hold everything


if __name__ == "__main__":
    main()
