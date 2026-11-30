"""
Unified rerank inference script supporting multiple inference backends.

Usage:
    # Via Hydra (recommended)
    python src/run_inference.py +experiment=rerank/reddit/reward_8b_base

    # Standalone
    python run_rerank_inference.py --config config.yaml --mode reasoning
"""

import argparse
import os
import yaml
from pathlib import Path
from dotenv import load_dotenv
from metrics.rerank_metrics import compute_metrics
from metrics.log_metrics import log_results
from inference.rerank.inference_utils import (
    run_reasoning_inference_mode,
    run_instruct_inference_mode,
    run_reward_inference_mode,
)
from data_preparation.rerank.data_prep_functions import build_sorting_eval_df
from transformers import AutoTokenizer


def run(cfg: dict) -> None:
    """Run rerank inference with a fully resolved config dict."""
    mode = cfg['mode']

    print(f"Model: {cfg['model_id']}")
    if cfg.get('lora_path'):
        print(f"LoRA Path: {cfg['lora_path']}")
    print("=" * 100)

    # Build evaluation dataset based on mode
    eval_df, input_df_log = build_sorting_eval_df(cfg, mode=mode)
    print(f"Built {len(eval_df)} rows for evaluation")

    # Run inference based on mode
    print(f"\nRunning {mode} inference...")

    if mode == 'reward':
        results_df = run_reward_inference_mode(eval_df, cfg)
    elif mode == 'instruct':
        results_df = run_instruct_inference_mode(eval_df, cfg)
    elif mode == 'reasoning':
        results_df = run_reasoning_inference_mode(eval_df, cfg)
    else:
        raise ValueError(f"Invalid mode: {mode}")

    # Determine number of unique texts
    all_indices = set(results_df['idx_a'].tolist() + results_df['idx_b'].tolist())
    n_texts = max(all_indices) + 1
    
    # Validate indices are contiguous 0-based
    expected_indices = set(range(n_texts))
    if all_indices != expected_indices:
        missing = expected_indices - all_indices
        extra = all_indices - expected_indices
        raise ValueError(f"Indices are not contiguous 0-based. Missing: {missing}, Extra: {extra}")
    
    # Compute metrics
    ranking_metrics, summary_df = compute_metrics(
        results_df=results_df,
        n_texts=n_texts,
        use_margin=cfg.get('use_margin')
    )
    
    # Log results
    if cfg.get('metrics_output_dir'):
        dataset_name = Path(cfg['input_path']).name
        model_name = cfg['model_id'].split('/')[-1]
        run_name = cfg.get('mlflow_run_name') or model_name
        output_dir = str(Path(cfg['metrics_output_dir']) / dataset_name / run_name)
        
        run_config = {
            "model_id": cfg['model_id'],
            "mode": mode,
            "inference_type": mode,
            "n_texts": n_texts,
            "n_comparisons": len(results_df),
            "use_margin": cfg.get('use_margin')
        }

        if cfg.get('lora_path'):
            run_config["lora_path"] = cfg['lora_path']

        tokenizer = AutoTokenizer.from_pretrained(cfg['model_id'])
        eval_df_log = eval_df.copy()
        eval_df_log['messages'] = [tokenizer.apply_chat_template(messages, tokenize=False) for messages in eval_df['messages'].tolist()]

        log_results(
            output_dir=output_dir,
            metrics=ranking_metrics,
            tables=[("summary_df", summary_df), ("results_df", results_df), ('eval_input_df', eval_df_log), ('input_df', input_df_log)],
            use_mlflow=not cfg.get('disable_logging', False),
            mlflow_experiment=cfg.get('mlflow_experiment'),
            mlflow_run_name=run_name,
            run_config=run_config,
        )
    
    print("=" * 100)


def main():
    """Standalone CLI entrypoint."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run rerank inference")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--mode", type=str, required=True,
                        choices=['reasoning', 'instruct', 'reward'])
    parser.add_argument("--model", type=str, help="Model ID override")
    parser.add_argument("--lora_path", type=str, help="Path to LoRA adapter")
    parser.add_argument("--mlflow_run_name", type=str, help="MLflow run name override")
    parser.add_argument("--split", type=str, help="Dataset split override")
    parser.add_argument("--dataset_path", type=str, help="Dataset path override")
    parser.add_argument("--disable-logging", action="store_true", help="Disable MLflow logging")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    cfg['mode'] = args.mode
    for key, value in {'split': args.split, 'input_path': args.dataset_path,
                       'model_id': args.model, 'lora_path': args.lora_path,
                       'mlflow_run_name': args.mlflow_run_name}.items():
        if value is not None:
            cfg[key] = value
    if args.disable_logging or os.environ.get('DISABLE_LOGGING', '').lower() in ('1', 'true', 'yes'):
        cfg['disable_logging'] = True

    run(cfg)


if __name__ == "__main__":
    main()
