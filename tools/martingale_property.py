"""WP1: Martingale property check for LLMs on Q&A benchmarks.

Tests whether a model is self-consistent in the martingale sense (Eq. 1 of the
proposal) by iteratively feeding its own sampled answers back as context and
measuring how much the output distribution drifts:

    E[p(y | y_{1:n}, Y_{n+1:n+k}) | y_{1:n}] = p(y | y_{1:n})

Supports Hugging Face and OpenAI-compatible API providers through a unified
provider interface.

Open-source (HuggingFace) — config unchanged from train.py
-----------------------------------------------------------
python tools/martingale_property.py \\
    --config configs/arc_c_qwen2_7b/lora_arc_c_qwen2_7b.yaml \\
    -w data/results_mp --K 20 --n-samples 200 --seed 42 \\
    --cfg-options model.use_peft=False

Closed-source (API) — add api_model section to config
------------------------------------------------------
The `model` section is still required to load the tokenizer for prompt
formatting; model weights are not loaded when `api_model` is present.

    # configs/arc_c_gpt4o/martingale_arc_c_gpt4o.yaml
    _base_: ['../_base_/arc_c.yaml', '../_base_/qwen2_7b.yaml',
             '../_base_/misc.yaml', '../_base_/non_edl_schedule.yaml']
    api_model:
        provider: openai          # openai | deepseek | huggingface
        model_name: gpt-4o
        use_logprobs: true        # OpenAI only; false falls back to sampling
        n_api_samples: 30         # API calls per prompt for sampling-based estimation

Set the API key required by the configured provider before running.
"""

import argparse
import os.path as osp
from datetime import datetime

import mmengine
import numpy as np
import torch
from torch.utils.data import ConcatDataset
from mmengine.runner.utils import set_random_seed
from martingale_consistency_and_posteriors import (
     DATASETS,
     get_model_and_tokenizer,
     setup_logger,
     _build_local_hf_provider,
     _build_local_hf_martingale_sampling_provider,
     _build_openai_provider,
     _build_deepseek_provider,
     run_martingale_check,
     compute_martingale_metrics,
     save_martingale_results,
     compute_emd_metrics,
     compute_martingale_posterior_metrics,
     _build_openai_martingale_sampling_provider,
     _build_deepseek_martingale_sampling_provider,
     run_martingale_sampling_check,
     save_martingale_sampling_results,
)
import os
from dotenv import load_dotenv, find_dotenv
from martingale_consistency_and_posteriors.utils.prompt_strategies import build_prompt_strategy


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Martingale property check for LLMs on Q&A benchmarks."
    )
    p.add_argument("--config", required=True,
                   help="Config file for the model to evaluate.")
    p.add_argument('--prompt-config', help='Optional YAML with a prompt_cfg block (sampling only).')
    p.add_argument('--overwrite', action='store_true',
                   help='Allow replacing existing results in the output directory; for sampling runs '
                        'this also discards a saved checkpoint instead of resuming from it.')
    p.add_argument("--work-dir", "-w", required=True,
                   help="Root directory for outputs.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-id", type=int, default=0)

    # Martingale check hyper-parameters
    p.add_argument("--K", type=int, default=20,
                   help="Number of iterative feedback steps (depth of the chain).")
    p.add_argument("--n-samples", type=int, default=None,
                   help="Number of questions to evaluate (None = full split).")
    p.add_argument("--n-api-samples", type=int, default=None,
                   help="API calls per prompt for probability estimation when use_logprobs=False "
                        "(overrides api_model.n_api_samples in config; default: 30).")
    p.add_argument("--split", default="test",
                   choices=["train", "val", "test", "all"],
                   help="Dataset split to evaluate on. 'all' concatenates train+val+test.")
    
    # Config overrides
    p.add_argument("--cfg-options", "-o", nargs="+", action=mmengine.DictAction,
                   help="Override config values, e.g. model.use_peft=False.")

    # Method mode
    p.add_argument("--mode", default="iterative", choices=["iterative", "sampling"],
                   help="'iterative': one call per step (existing); "
                        "'sampling': use sampling for probability estimation.")

    p.add_argument("--prompt-rep", type=int, default=None,
                   help="Sampling mode only: separate scoring calls per prompt; their label "
                        "probabilities are averaged to reduce scoring noise (overrides "
                        "api_model.prompt_rep in config; default 1 = one call, unchanged).")

    p.add_argument("--J", type=int, default=1,
                   help="Number of independent trajectories (full K-step runs) per question, "
                        "each restarted fresh from the initial prompt. J>1 estimates the "
                        "martingale posterior Law(θ_∞ | x_Q). Used with --mode iterative/sampling.")

    p.add_argument("--n-shots", type=int, default=4,
                   help="Number of similar training examples to retrieve as few-shot context D. "
                        "Only used with --mode retrieval.")

    # Quick test
    p.add_argument("--test-run", action="store_true",
                   help="Smoke test: 8 samples, K=3, batch_size=4.")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Output path
# ---------------------------------------------------------------------------

def _build_work_dir(root: str, cfg_path: str, method: str) -> str:
    """Use the same flat output layout for every prompt strategy."""
    # 'configs/arc_c_qwen2_7b/lora_arc_c_qwen2_7b.yaml'
    # -> '<root>/arc_c_qwen2_7b/martingale_check'
    folder = osp.basename(osp.dirname(cfg_path))
    return osp.join(root, folder, "martingale_check", method)


def load_local_model(api_cfg, device):
    """Load a local Hugging Face model and tokenizer (api_model.provider: huggingface)."""
    model, tokenizer = get_model_and_tokenizer(
        model_name_or_path=api_cfg.model_name,
        model_cfg=api_cfg.model_cfg,
        tokenizer_cfg=api_cfg.tokenizer_cfg,
        special_tokens=api_cfg.special_tokens,
        device=device,
    )
    model.eval()
    return model, tokenizer


def build_sampling_provider(api_cfg, label_chars, raw_log_path, prompt_rep,
                            model=None, tokenizer=None, logger=None):
    """Sampling-mode get_probs for api_model.provider (openai | deepseek | huggingface).

    Used by main() and by tools/history_probe.py, so both score prompts the same way.
    """
    provider = api_cfg.provider.lower()
    if provider == "openai":
        return _build_openai_martingale_sampling_provider(
            model_name=api_cfg.model_name,
            label_chars=label_chars,
            api=os.getenv("OPENAI_API_KEY"),
            raw_log_path=raw_log_path,
            prompt_rep=prompt_rep,
            reasoning_effort=api_cfg.get("reasoning_effort"),
            max_completion_tokens=api_cfg.get("max_completion_tokens", 1),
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
        "Sampling mode is only supported for OpenAI, DeepSeek, and "
        f"Hugging Face providers, not '{provider}'."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(
        f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    )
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
    if args.mode != 'sampling' and not prompt_strategy.is_legacy:
        raise ValueError('New prompt strategies require --mode sampling; iterative is unchanged.')
    cfg.prompt_cfg = prompt_strategy.config
    # Repeated scoring: CLI overrides the config; 1 keeps the original single call per prompt.
    prompt_rep = (args.prompt_rep if args.prompt_rep is not None
                  else (cfg.get('api_model') or {}).get('prompt_rep', 1))
    if isinstance(prompt_rep, bool) or not isinstance(prompt_rep, int) or prompt_rep < 1:
        raise ValueError('--prompt-rep / api_model.prompt_rep must be a positive integer.')
    if args.mode != 'sampling' and prompt_rep != 1:
        raise ValueError('--prompt-rep requires --mode sampling; iterative mode is unchanged.')

    if args.test_run:
        args.K = 3
        args.n_samples = 8
        for s in (["train", "val", "test"] if args.split == "all" else [args.split]):
            cfg.data[s]["subset_size"] = 8
        ## Reduce the batch_size for open source models
        if not cfg.get("api_model", None):
            cfg.train_cfg["per_device_eval_batch_size"] = 4

    method = args.mode  # 'iterative' | 'sampling'
    work_dir = _build_work_dir(args.work_dir, args.config, method)
    # Iterative results append separate seed entries; leave that existing behavior alone.
    result_path = osp.join(work_dir, 'martingale_sampling_results.npz')
    if method == 'sampling' and osp.exists(result_path) and not args.overwrite:
        raise FileExistsError('Results already exist. Choose another --work-dir or pass --overwrite.')
    # Sampling runs save progress after every trajectory; running the same command again resumes.
    checkpoint_path = osp.join(work_dir, 'martingale_sampling_checkpoint.npz')
    if method == 'sampling' and args.overwrite and osp.exists(checkpoint_path):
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

    # Build provider and dataset — dispatch on whether api_model is present
    api_cfg = cfg.get("api_model", None)
    batch_size = None

    #if api_cfg is not None:
    ## Load the api keys
    env_file = find_dotenv(usecwd=True)
    if env_file:
        load_dotenv(env_file)
    else:
        logger.warning("No .env file found; API keys must be set in the environment.")

    ## Load the dataset(s)
    _split_names = ["train", "val", "test"] if args.split == "all" else [args.split]
    splits = [
        DATASETS.build(cfg.data[s], default_args=dict(tokenizer=None))
        for s in _split_names
    ]
    dataset = ConcatDataset(splits) if len(splits) > 1 else splits[0]
    n_classes = splits[0].n_labels
    label_chars = splits[0].label_chars

    ## Get closed source provider and HPs
    provider = api_cfg.provider.lower()
    n_api_samples = args.n_api_samples or api_cfg.get("n_api_samples", 30)

    ## Open-source models run locally: load the model & tokenizer once for both modes
    model = tokenizer = None
    if provider == "huggingface":
        model, tokenizer = load_local_model(api_cfg, device)
        ## Local forward passes can be batched (default 1 keeps the old behaviour)
        batch_size = api_cfg.get("batch_size", None)
        logger.info(f"Local HuggingFace model: {api_cfg.model_name} on {device}")

    if args.mode == "sampling":
        if prompt_rep > 1:
            logger.info(f"Each prompt is scored {prompt_rep} times; label probabilities are averaged "
                        f"(about {prompt_rep}x the scoring calls).")
        get_probs = build_sampling_provider(
            api_cfg, label_chars,
            raw_log_path=osp.join(work_dir, f"raw_direct_query_responses_{timestamp}.jsonl"),
            prompt_rep=prompt_rep, model=model, tokenizer=tokenizer, logger=logger,
        )

    else:
        if provider == "openai":
            get_probs = _build_openai_provider(
                model_name=api_cfg.model_name,
                label_chars=label_chars,
                use_logprobs=api_cfg.get("use_logprobs", False),
                n_api_samples=n_api_samples,
                api=os.getenv("OPENAI_API_KEY"),
                raw_log_path=osp.join(work_dir, f"raw_direct_query_responses_{timestamp}.jsonl"),
                reasoning_effort=api_cfg.get("reasoning_effort"),
            )
        elif provider == "deepseek":
            get_probs = _build_deepseek_provider(
                model_name=api_cfg.model_name,
                label_chars=label_chars,
                use_logprobs=api_cfg.get("use_logprobs", False),
                n_api_samples=n_api_samples,
                api=os.getenv("DEEPSEEK_API_KEY"),
                raw_log_path=osp.join(work_dir, f"raw_direct_query_responses_{timestamp}.jsonl"),
            )
        elif provider == "huggingface":
            get_probs = _build_local_hf_provider(
                model_name=api_cfg.model_name,
                model=model,
                tokenizer=tokenizer,
                label_chars=label_chars,
                use_logprobs=api_cfg.get("use_logprobs", False),
                n_samples=n_api_samples,
                raw_log_path=osp.join(work_dir, f"raw_direct_query_responses_{timestamp}.jsonl"),
            )
        else:
            raise ValueError(f"Unknown api_model.provider '{provider}'.")
        logger.info(f"API provider: {provider} / {api_cfg.model_name}")
    # else:
    #     # Open-source path: load HuggingFace model + tokenizer
    #     batch_size = cfg.train_cfg.per_device_eval_batch_size
    #     tokenizer_run_cfg = dict(cfg.tokenizer_run_cfg)
    #     logger.info(f"Batch size: {batch_size}")
    #     logger.info(f"Tokenizer run config: {tokenizer_run_cfg}")

    #     # Warn if the config would attach an untrained PEFT adapter
    #     if cfg.model.get("use_peft") and cfg.model.get("peft_path") is None:
    #         print(
    #             "[martingale_property] WARNING: use_peft=True but peft_path is None. "
    #             "An untrained LoRA adapter will be attached. "
    #             "For zero-shot evaluation pass --cfg-options model.use_peft=False."
    #         )

    #     ## Loading the open source model
    #     model, tokenizer = get_model_and_tokenizer(**cfg.model, device=device)
    #     model.eval()

    #     ## Make the dataset(s) and concatenate if needed
    #     _split_names = ["train", "val", "test"] if args.split == "all" else [args.split]
    #     splits = [
    #         DATASETS.build(cfg.data[s], default_args=dict(tokenizer=tokenizer))
    #         for s in _split_names
    #     ]
    #     ## Get some HPs to use
    #     target_ids = splits[0].target_ids.to(device)
    #     dataset = ConcatDataset(splits) if len(splits) > 1 else splits[0]
    #     n_classes = target_ids.shape[0]
    #     label_chars = splits[0].label_chars

    #     ## Build the provider function for HuggingFace models
    #     get_probs = _build_hf_provider(model, tokenizer, target_ids, tokenizer_run_cfg, device)
    #     logger.info(f"HuggingFace provider: {cfg.model.model_name_or_path}")

    ## Information logging
    logger.info(
        f"Dataset: {'+'.join(_split_names)}  "
        f"size={len(dataset)}  n_classes={n_classes}"
    )
    logger.info(f"Running {args.mode} check: K={args.K} iterations ...")

    ## Run the related method check
    if args.mode == "sampling":
        result = run_martingale_sampling_check(
            get_probs=get_probs,
            n_classes=n_classes,
            dataset=dataset,
            K=args.K,
            n_samples=args.n_samples,
            batch_size=batch_size if batch_size else 1,
            rng=rng,
            logger=logger,
            label_chars=label_chars,
            J=args.J,
            seed=args.seed,
            prompt_strategy=prompt_strategy,
            checkpoint_path=checkpoint_path,
        )
        if args.prompt_config:
            # e.g. 'labels_sampling_aware_no_flip'; read by tools/update_rule.py and tools/prompt_ladder.py
            result["metadata"]["prompt_name"] = osp.splitext(osp.basename(args.prompt_config))[0]
    else:
        result = run_martingale_check(
            get_probs=get_probs,
            n_classes=n_classes,
            dataset=dataset,
            K=args.K,
            n_samples=args.n_samples,
            batch_size=batch_size if batch_size else 1,
            rng=rng,
            logger=logger,
            label_chars=label_chars,
            J=args.J,
        )


    # compute_martingale_metrics expects (N, K+1, C); iterative/sampling return (N, J, K+1, C).
    # For retrieval mode K=0, so drift metrics are not meaningful — only accuracy_at_p0 is used.
    dists_for_metrics = (
        result["distributions"][:, 0, :, :]   # (N, K+1, C)
        if result["distributions"].ndim == 4
        else result["distributions"]
    )
    metrics = compute_martingale_metrics(dists_for_metrics, result["true_labels"])
    accuracy_text = (f"{metrics['accuracy_at_p0']:.4f}"
                     if np.isfinite(metrics['accuracy_at_p0'])
                     else 'N/A (no unique ground-truth answers)')

    # Log summary
    N = result["distributions"].shape[0]
    J_actual = result["distributions"].shape[1] if result["distributions"].ndim == 4 else 1
    logger.info("=" * 60)
    logger.info(f"Martingale Property Check ({args.mode.upper()}) — Summary")
    logger.info(f"  Questions evaluated : {N}")
    logger.info(f"  Trajectories (J)    : {J_actual}")
    logger.info(f"  Accuracy at p0      : {accuracy_text}")
    if args.mode != "retrieval":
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

    ## Compute EMD and posterior metrics for iterative mode; posterior metrics for retrieval mode
    if args.mode == "iterative":
        emd_metrics = compute_emd_metrics(result["distributions"])
        metrics.update(emd_metrics)
        logger.info(f"  EMD                 : {emd_metrics['emd']:.4f}")
        logger.info(
            f"  EMD profile (k=1..{args.K}): "
            + np.array2string(emd_metrics["emd_profile"], precision=4, separator=", ")
        )
        if J_actual > 1:
            post_metrics = compute_martingale_posterior_metrics(result["distributions"])
            metrics.update({
                k: v for k, v in post_metrics.items()
                if np.isscalar(v) or isinstance(v, float)
            })
            logger.info(
                f"  Posterior entropy   : {post_metrics['mean_posterior_entropy']:.4f}"
            )
            logger.info(
                f"  Inter-traj variance : {post_metrics['mean_posterior_var']:.4f}"
            )

    logger.info("=" * 60)

    ## Saving the results
    if args.mode != "sampling":
        out_path = save_martingale_results(
            work_dir=work_dir,
            seed=args.seed,
            K=args.K,
            distributions=result["distributions"],
            true_labels=result["true_labels"],
            data_indices=result["data_indices"],
            input_texts=result["input_texts"],
            prompt_history=result["prompt_history"],
            metrics=metrics,
            logger=logger
        )
    else:
        out_path = save_martingale_sampling_results(
            work_dir=work_dir,
            result = result,
            logger=logger
        )
        if osp.exists(checkpoint_path):
            os.remove(checkpoint_path)   # the final results now hold everything

    print(f"\n[martingale_property] Completed.")
    print(f"  Output              : {out_path}")
    print(f"  Accuracy at p0      : {accuracy_text}")
    print(f"  Mean TV drift       : {metrics['mean_tv']:.4f}")
    print(f"  Pass rate (TV<0.05) : {metrics['pass_rate_tv_005']:.4f}")
    print(f"  Pass rate (TV<0.10) : {metrics['pass_rate_tv_010']:.4f}")


if __name__ == "__main__":
    main()
