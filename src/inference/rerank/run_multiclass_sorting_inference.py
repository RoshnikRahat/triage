"""
Run multiclass sorting inference.

Each text is scored independently using a sequence classifier, then sorted by
relevance scores and evaluated using NDCG metrics.

Usage:
    # Via Hydra (recommended)
    python src/run_inference.py +experiment=multiclass/reddit/multiclass_qwen3_32b_base

    # Standalone
    python run_multiclass_sorting_inference.py --config config.yaml
"""

import argparse
import os
import re
import pandas as pd
import numpy as np
import yaml
from inference.inference_functions import run_vllm_inference
from metrics.rerank_metrics import compute_ranking_metrics_with_ranx, compute_expected_ranking_metrics_with_ranx
from metrics.log_metrics import log_results
from data_preparation.rerank.data_prep_functions import build_multiclass_sort_eval_df
from data_preparation.data_generation.data_gen_utils import LEVEL_TO_RELEVANCE





def parse_level(pred):
    """Extract integer level 1-6 from a model prediction string. Returns None if absent."""
    if pred is None:
        return None
    text = str(pred).strip()
    match = re.search(r'\b([1-6])\b', text)
    return int(match.group(1)) if match else None


def get_vllm_kwargs(cfg):
    """Extract vLLM engine and sampling parameters from config."""
    engine_kwargs = {
        'tensor_parallel_size': cfg.get('tensor_parallel_size', 1),
        'max_model_len': cfg.get('max_model_len', 4096),
        'trust_remote_code': False,
        'gpu_memory_utilization': cfg.get('gpu_memory_utilization', 0.9),
        'max_num_seqs': cfg.get('max_num_seqs', 50),
    }
    sampling_params = {
        'temperature': cfg.get('temperature', 0.6),
        'top_p': cfg.get('top_p', 0.95),
        'max_tokens': cfg.get('max_tokens', 10),
    }
    return engine_kwargs, sampling_params


def run(cfg: dict) -> None:
    """Run multiclass sorting inference with a fully resolved config dict."""
    print("=" * 100)
    print("MULTICLASS SORTING INFERENCE")
    print(f"Model: {cfg['model_id']}")
    if cfg.get('lora_path'):
        print(f"LoRA Path: {cfg['lora_path']}")
    print("=" * 100)
    
    # Build evaluation dataset
    eval_df, input_df = build_multiclass_sort_eval_df(cfg)
    print(f"Built {len(eval_df)} rows for evaluation")
    
    # Validate columns
    for col in ('prompt', 'text_idx', 'label'):
        assert col in eval_df.columns, f"Dataset must have '{col}' column"
    
    # Extract prompts (list of message lists in chat format)
    all_prompts = eval_df['prompt'].tolist()
    
    engine_kwargs, sampling_params = get_vllm_kwargs(cfg)
    enable_thinking = cfg.get('enable_thinking', False)
    
    # Run inference using general vLLM inference function
    print(f"\nRunning vLLM inference...")
    predictions, raw_outputs, _ = run_vllm_inference(
        prompts=all_prompts,
        model_id=cfg['model_id'],
        engine_kwargs=engine_kwargs,
        sampling_params=sampling_params,
        enable_thinking=enable_thinking,
        lora_path=cfg.get('lora_path'),
        normalize_outputs=False,  # Keep raw text for integer extraction
    )
    
    print(f"Completed inference for {len(predictions)} prompts")

    parsed_labels = [parse_level(pred) for pred in predictions]

    # Map predicted labels (1-6) to relevance scores using the same scale as qrels
    relevance_scores = [LEVEL_TO_RELEVANCE.get(label) for label in parsed_labels]
    
    print(f"Sample raw outputs: {raw_outputs[:5]}")
    print(f"Sample parsed labels: {parsed_labels[:5]}")
    print(f"Sample relevance scores: {relevance_scores[:5]}")
    
    # Create results dataframe
    results_df = eval_df.copy()
    results_df['parsed_label'] = parsed_labels
    results_df['predicted_score'] = relevance_scores
    results_df['pred_output'] = predictions
    results_df['raw_output'] = raw_outputs
    results_df['prompt'] = [str(x) for x in results_df['prompt'].tolist()]

    # Get arrays for metrics computation
    n_texts = len(eval_df)
    text_indices = eval_df['text_idx'].values
    true_labels = eval_df['label'].values
    predicted_scores = np.array(relevance_scores)
    
    # Verify text_idx matches array indices
    assert np.array_equal(text_indices, np.arange(n_texts)), \
        "text_idx must be sequential from 0 to n_texts-1"
    
    # Compute ranking metrics using ranx
    print("\n" + "=" * 100)
    print("COMPUTING RANKING METRICS")
    print("=" * 100)
    
    ranking_metrics_raw = compute_ranking_metrics_with_ranx(
        true_labels=true_labels,
        predicted_scores=predicted_scores
    )
    
    # Compute expected ranking metrics (shuffling within discrete score groups)
    expected_metrics, all_shuffled_scores = compute_expected_ranking_metrics_with_ranx(
        true_labels=true_labels,
        predicted_scores=predicted_scores,
        n_shuffles=cfg.get('n_shuffles', 300),
        seed=cfg.get('seed', 42)
    )

    # Create summary dataframe sorted by predicted scores
    summary_df = pd.DataFrame({
        'text_idx': text_indices,
        'text': eval_df['text'].values,
        'true_label': true_labels,
        'predicted_score': predicted_scores,
        'pred_shuffle_1': all_shuffled_scores[0],
        'pred_shuffle_2': all_shuffled_scores[1],
        'pred_shuffle_3': all_shuffled_scores[2],
    })
    
    summary_df = summary_df.sort_values('predicted_score', ascending=False).reset_index(drop=True)
    summary_df['predicted_rank'] = range(1, n_texts + 1)
    
    # Combine metrics for logging
    ranking_metrics = {}
    for k, v in ranking_metrics_raw.items():
        if 'delta' in k:
            ranking_metrics[f"base_{k}"] = v
    # Add expected metrics (exclude std values for cleaner logging)
    for k, v in expected_metrics.items():
        ranking_metrics[f"{k}"] = v
    
    # Log results
    if cfg.get('metrics_output_dir'):
        from pathlib import Path
        dataset_name = Path(cfg['input_path']).name
        model_name = cfg['model_id'].split('/')[-1]
        run_name = cfg.get('mlflow_run_name') or model_name
        output_dir = str(Path(cfg['metrics_output_dir']) / dataset_name / run_name)
        
        run_config = {
            "model_id": cfg['model_id'],
            "enable_thinking": cfg.get('enable_thinking', False),
            "inference_type": "multiclass_sort",
            "n_texts": n_texts,
        }
        if cfg.get('lora_path'):
            run_config["lora_path"] = cfg['lora_path']

        log_results(
            output_dir=output_dir,
            metrics=ranking_metrics,
            tables=[
                ("summary_df", summary_df),
                ("results_df", results_df),
                ("input_df", input_df)
            ],
            use_mlflow=not cfg.get('disable_logging', False),
            mlflow_experiment=cfg.get('mlflow_experiment'),
            mlflow_run_name=run_name,
            run_config=run_config,
        )
    
    print("\n" + "=" * 100)
    print("INFERENCE COMPLETE!")
    print("=" * 100)


def main():
    """Standalone CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Run multiclass sorting inference")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--split", type=str, help="Dataset split override")
    parser.add_argument("--dataset_path", type=str, help="Dataset path override")
    parser.add_argument("--model", type=str, help="Model ID override")
    parser.add_argument("--lora_path", type=str, help="Path to LoRA adapter")
    parser.add_argument("--mlflow_run_name", type=str, help="MLflow run name override")
    parser.add_argument("--disable-logging", action="store_true", help="Disable MLflow logging")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    for arg_name, config_key in {'split': 'split', 'dataset_path': 'input_path',
                                  'model': 'model_id', 'lora_path': 'lora_path',
                                  'mlflow_run_name': 'mlflow_run_name'}.items():
        value = getattr(args, arg_name)
        if value:
            cfg[config_key] = value
    if args.disable_logging or os.environ.get('DISABLE_LOGGING', '').lower() in ('1', 'true', 'yes'):
        cfg['disable_logging'] = True

    run(cfg)


if __name__ == "__main__":
    main()