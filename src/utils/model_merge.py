#!/usr/bin/env python3
"""
Merge a LoRA adapter into a base HuggingFace model and save the merged weights.

Example usage:
    # Merge a causal LM model
    python scripts/model_merge.py \
        --base-model Qwen/Qwen3-4B-Instruct-2507 \
        --lora-adapter persist-lab/qwen3-4b-sft-lora \
        --output-dir ./Qwen3-4B-Instruct-2507-lora-sft-reasoning \
        --model-type causal-lm \
        --push-to-hub \
        --hub-repo persist-lab/qwen3-4b-sft-cot-lora-reasoning
    
    # Merge a reward/classification model
    python scripts/model_merge.py \
        --base-model Qwen/Qwen3-4B-Instruct-2507 \
        --lora-adapter persist-lab/qwen3-4b-reward-lora \
        --output-dir ./Qwen3-4B-reward-merged \
        --model-type seq-classification
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from peft import PeftModel
from huggingface_hub import create_repo


def main(base_model: str, lora_adapter: str, output_dir: str, model_type: str, device_map: str = "auto", push_to_hub: bool = False, hub_repo: str = None, private: bool = True):

    if push_to_hub:
        create_repo(hub_repo, private=private, exist_ok=True)
    """
    Merge a LoRA adapter into a base model and save the result.
    
    Args:
        base_model: Path or HuggingFace Hub ID of the base model
        lora_adapter: Path or HuggingFace Hub ID of the LoRA adapter
        output_dir: Directory to save the merged model
        model_type: Type of model to load ("causal-lm" or "seq-classification")
        device_map: Device mapping strategy (default: "auto", use "cpu" for CPU-only)
    """
    # Determine the appropriate AutoModel class
    if model_type == "causal-lm":
        AutoModelClass = AutoModelForCausalLM
    elif model_type == "seq-classification":
        AutoModelClass = AutoModelForSequenceClassification
    else:
        raise ValueError(f"Invalid model_type: {model_type}. Must be 'causal-lm' or 'seq-classification'")
    
    # Load base tokenizer & model
    print(f"Loading base model: {base_model} (type: {model_type})")
    tok = AutoTokenizer.from_pretrained(lora_adapter, use_fast=True)
    model = AutoModelClass.from_pretrained(
        base_model,
        torch_dtype="auto",
        device_map=device_map,
    )

    # Attach LoRA and merge into base weights
    print(f"Loading LoRA adapter: {lora_adapter}")
    model = PeftModel.from_pretrained(model, lora_adapter, device_map=device_map)
    
    print("Merging LoRA weights into base model...")
    with torch.inference_mode():
        model = model.merge_and_unload()

    # Save merged model (safetensors by default)
    print(f"Saving merged model to: {output_dir}")
    model.save_pretrained(output_dir, safe_serialization=True)
    tok.save_pretrained(output_dir)
    print(f"✅ Done. Merged model written to: {output_dir}")

    if push_to_hub:
        print(f"⬆️  Pushing to Hub (private={private}): {hub_repo}")
        model.push_to_hub(hub_repo, safe_serialization=True)
        tok.push_to_hub(hub_repo)
        print("✅ Push complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge a LoRA adapter into a base HuggingFace model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Path or HuggingFace Hub ID of the base model (e.g., meta-llama/Llama-3.1-8B)"
    )
    
    parser.add_argument(
        "--lora-adapter",
        type=str,
        required=True,
        help="Path or HuggingFace Hub ID of the LoRA adapter (e.g., yourname/llama3-lora)"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save the merged model (e.g., ./merged-model)"
    )
    
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=["causal-lm", "seq-classification"],
        help='Type of model to load: "causal-lm" for language models or "seq-classification" for reward/classifier models'
    )
    
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help='Device mapping strategy (default: "auto"). Use "cpu" for CPU-only mode'
    )

    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push to Hub (default: False)"
    )
    
    parser.add_argument(
        "--hub-repo",
        type=str,
        default=None,
        help="Hub repository (default: None)"
    )
    
    parser.add_argument(
        "--private",
        action="store_true",
        default=True,
        help="Make the Hub repository private (default: True)"
    )
    
    args = parser.parse_args()
    
    main(
        base_model=args.base_model,
        lora_adapter=args.lora_adapter,
        output_dir=args.output_dir,
        model_type=args.model_type,
        device_map=args.device_map,
        push_to_hub=args.push_to_hub,
        hub_repo=args.hub_repo,
        private=args.private
    )



