"""
Unified pairwise classification script supporting multiple inference backends.

Can be called directly via CLI or imported and called via run(cfg).

Usage:
    # Via Hydra (recommended)
    python src/run_inference.py +experiment=pairwise/reddit/reward_8b_base

    # Standalone
    python run_pairwise_cls.py --config config.yaml --mode openai
"""

import argparse
import os
import pandas as pd
import yaml
from pathlib import Path
from dotenv import load_dotenv
from transformers import AutoTokenizer

from metrics.pairwise_cls_metrics import compute_metrics
from metrics.log_metrics import log_results
from data_preparation.pairwise_cls.prompt_utils import prepare_pairwise_data
from inference.pairwise_cls.inference_utils import (
    run_openai_inference,
    run_transformers_logprobs_inference,
    run_vllm_reasoning_inference,
    run_reward_inference,
)


MODE_LABELS = {
    'openai': 'OPENAI',
    'transformers_logprobs': 'TRANSFORMERS (LOGPROBS)',
    'vllm_reasoning': 'vLLM (REASONING)',
    'reward': 'REWARD MODEL',
}


def run(cfg: dict) -> None:
    """Run pairwise classification inference with a fully resolved config dict."""
    mode = cfg['mode']

    print('=' * 100)
    print(f"PAIRWISE CLASSIFICATION WITH {MODE_LABELS[mode]}")
    print('=' * 100)
    print(f"Model: {cfg['model_id']}")
    if cfg.get('lora_path'):
        print(f"LoRA Path: {cfg['lora_path']}")
    print(f"Input: {cfg['input_path']}")
    print(f"Template: {cfg['template_path']}")

    # Prepare pairwise data
    df = prepare_pairwise_data(
        input_path=cfg['input_path'],
        template_path=cfg['template_path'],
        system_prompt_path=cfg.get('system_prompt_path'),
        split=cfg.get('split'),
        debug=cfg.get('debug', False),
        reward_format=(mode == 'reward'),
    )
    ### For Logging ###
    input_dataset = df.copy()
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_id'])
    input_dataset['messages'] = input_dataset['messages'].apply(
        lambda msgs: tokenizer.apply_chat_template(msgs, tokenize=False)
    )
    ###################

    messages_list = df['messages'].tolist()
    
    # Run inference based on mode
    print("\n" + "=" * 100)
    print("RUNNING INFERENCE")
    print("=" * 100)
    
    raw_outputs = None  # Only populated for vllm modes
    responses = None
    
    if mode == 'openai':
        probs, formatted_prompts, responses = run_openai_inference(messages_list, cfg)
    elif mode == 'transformers_logprobs':
        probs, formatted_prompts, responses = run_transformers_logprobs_inference(messages_list, cfg)
    elif mode == 'vllm_reasoning':
        probs, formatted_prompts, responses, raw_outputs = run_vllm_reasoning_inference(messages_list, cfg)
    elif mode == 'reward':
        probs, formatted_prompts = run_reward_inference(messages_list, cfg)
    else:
        raise ValueError(f"Invalid mode: {mode}")
    print(f"Completed inference for {len(probs)} prompts")
    

    ### For Logging ###
    infernece_results_df = pd.DataFrame({
        'probs': probs,
        'formatted_prompts': formatted_prompts,
    })

    # Create results dataframe
    print("\nCreating results dataframe...")
    
    results_dict = {
        'probs': probs, 
        'correct_answer': df['correct_answer'].tolist(),
        'sample_id': df['sample_id'].tolist(),
        'order': df['order'].tolist(),
        'chosen': df['chosen'].tolist(),
        'rejected': df['rejected'].tolist(),
        'difficulty': df['difficulty'].tolist(),
        'formatted_prompt': formatted_prompts,
    }
    
    # Add model predictions for text-based modes
    if responses is not None:
        results_dict['model_prediction'] = responses
    # Relevant for a thinking model 
    if raw_outputs is not None:
        results_dict['raw_output'] = raw_outputs
    
    results_df = pd.DataFrame(results_dict)
    
    # Compute metrics
    print("\nComputing metrics...") 
    metrics, sample_df = compute_metrics(results_df, include_per_difficulty=True, reward=(mode == 'reward'))
    print(f"Metrics: {metrics}")
    
    # Determine run name and output directory
    run_name = cfg.get('mlflow_run_name')
    
    # Log results
    if cfg.get('output_dir'):

        input_dataset_name = Path(cfg['input_path']).name
        output_dir = str(Path(cfg['output_dir']) / input_dataset_name / run_name)
        
        run_config = {
            "input_path": cfg['input_path'],
            "model_id": cfg['model_id'],
            "mode": mode,
            "template_path": cfg['template_path'],
        }

        if cfg.get('lora_path'):
            run_config["lora_path"] = cfg['lora_path']

        log_results(
            output_dir=output_dir,
            metrics=metrics,
            tables=[("results_per_prompt", results_df), ("results_per_sample", sample_df), ('input_dataset_log', input_dataset), ('inference_results_log', infernece_results_df)],
            use_mlflow=not cfg.get('disable_logging', False),
            mlflow_experiment=cfg.get('mlflow_experiment', 'triage-pairwise-cls'),
            mlflow_run_name=run_name,
            run_config=run_config,
        )
    
    print("\nDone!")


def main():
    """Standalone CLI entrypoint."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run pairwise classification inference")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--mode", type=str, required=True,
                        choices=['openai', 'transformers_logprobs', 'vllm_reasoning', 'reward'])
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
    for key, value in {'model_id': args.model, 'lora_path': args.lora_path,
                       'mlflow_run_name': args.mlflow_run_name, 'split': args.split,
                       'input_path': args.dataset_path}.items():
        if value is not None:
            cfg[key] = value
    if args.disable_logging or os.environ.get('DISABLE_LOGGING', '').lower() in ('1', 'true', 'yes'):
        cfg['disable_logging'] = True

    run(cfg)


if __name__ == "__main__":
    main()

