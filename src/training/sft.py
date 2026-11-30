import argparse
from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
import datasets
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback
from sklearn.metrics import f1_score, accuracy_score, classification_report
from dotenv import load_dotenv
from datetime import datetime
import torch 
from pprint import pprint
from accelerate import Accelerator
from dotenv import load_dotenv
load_dotenv()
accelerator = Accelerator()

from trl import (
    DatasetMixtureConfig,
    ModelConfig,
    ScriptArguments,
    SFTConfig,
    SFTTrainer,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

from sft_utils import build_yes_no_metrics
from utils.utils import load_hf_dataset


@dataclass
class DebugArguments:
    subset_debug: bool = field(default=False, metadata={"help": "Enable debug mode with 100 samples per split"})
    early_stopping_patience: int = field(default=0, metadata={"help": "Early stopping patience (0 = disabled)"})

def _print_token_length_distribution(dataset, tokenizer, max_length):
    """Tokenize every example and print length stats so we can spot truncation."""
    lengths = []
    for ex in dataset:
        messages = ex["prompt"] + ex["completion"]
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        tok_len = len(tokenizer.encode(text, add_special_tokens=False))
        lengths.append(tok_len)

    lengths = np.array(lengths)
    n_truncated = int((lengths > max_length).sum())
    pct_truncated = 100.0 * n_truncated / len(lengths)

    print("=" * 60)
    print("TOKEN LENGTH DISTRIBUTION (pre-truncation)")
    print(f"  n_examples   : {len(lengths)}")
    print(f"  max_length   : {max_length}")
    print(f"  min          : {lengths.min()}")
    print(f"  max          : {lengths.max()}")
    print(f"  mean         : {lengths.mean():.1f}")
    print(f"  median       : {np.median(lengths):.1f}")
    print(f"  p90          : {np.percentile(lengths, 90):.0f}")
    print(f"  p95          : {np.percentile(lengths, 95):.0f}")
    print(f"  p99          : {np.percentile(lengths, 99):.0f}")
    print(f"  truncated    : {n_truncated}/{len(lengths)} ({pct_truncated:.1f}%)")
    print("=" * 60)

    if n_truncated > 0:
        raise ValueError(
            f"{n_truncated}/{len(lengths)} examples ({pct_truncated:.1f}%) exceed "
            f"max_length={max_length}. Increase max_length or filter the dataset."
        )


def main(script_args, training_args, model_args, dataset_args, debug_args):
    ### INIT MLFLOW ###
    load_dotenv()
    ################
    # Model init kwargs & Tokenizer
    ################
    model_kwargs = dict(
        trust_remote_code=False,
        attn_implementation=model_args.attn_implementation,
        dtype=model_args.dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )

    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        print("Using quantization config")
        print(quantization_config)
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    # Create model
    model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, **model_kwargs)

    # Create tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=False, use_fast=True
    )

    dataset = load_hf_dataset(script_args.dataset_name, split=None)
    print(dataset)


    # Initialize the SFT trainer
    print('_____ PEFT CONFIG _____')
    peft_config = get_peft_config(model_args)
    print(peft_config)
    print()
    print('\n\n')

    callbacks = []
    if debug_args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=debug_args.early_stopping_patience))
        print(f"Early stopping enabled with patience={debug_args.early_stopping_patience}")

    metric_kwargs = {}
    if training_args.eval_strategy != "no":
        preprocess_fn, compute_fn = build_yes_no_metrics(tokenizer)
        metric_kwargs["compute_metrics"] = compute_fn
        metric_kwargs["preprocess_logits_for_metrics"] = preprocess_fn

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split] if isinstance(dataset, datasets.DatasetDict) else dataset,
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks if callbacks else None,
        **metric_kwargs,
    )

    # Print token length distribution before training so we can see truncation
    if accelerator.is_main_process:
        train_ds = dataset[script_args.dataset_train_split] if isinstance(dataset, datasets.DatasetDict) else dataset
        _print_token_length_distribution(train_ds, tokenizer, training_args.max_length)

    accelerator.wait_for_everyone()

    # Print token length distribution before training so we can see truncation
    if accelerator.is_main_process:
        train_ds = dataset[script_args.dataset_train_split] if isinstance(dataset, datasets.DatasetDict) else dataset
        _print_token_length_distribution(train_ds, tokenizer, training_args.max_length)

    accelerator.wait_for_everyone()

    # Grab one training batch from the trainer's dataloader
    train_loader = trainer.get_train_dataloader()
    batch = next(iter(train_loader))

    if accelerator.is_main_process:
        # Decode what the model sees (includes special tokens, packing, truncation effects)
        print("=== BATCH[0] AS-FED (decoded with specials) ===\n",
            tokenizer.decode(batch["input_ids"][0], skip_special_tokens=False))

    accelerator.wait_for_everyone()

    # Train the model
    trainer.train()
    trainer.save_model(training_args.output_dir)
    trainer.tokenizer.save_pretrained(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub()


def make_parser(subparsers: Optional[argparse._SubParsersAction] = None):
    dataclass_types = (ScriptArguments, SFTConfig, ModelConfig, DatasetMixtureConfig, DebugArguments)
    if subparsers is not None:
        parser = subparsers.add_parser("sft", help="Run the SFT training script", dataclass_types=dataclass_types)
    else:
        parser = TrlParser(dataclass_types)
    return parser


if __name__ == "__main__":
    parser = make_parser()
    # When using the trl cli, this script may be run with additional arguments, corresponding accelerate arguments.
    # To ensure that their parsing does not interfere with the script arguments, parse the arguments with
    # `return_remaining_strings=True`, then ignore the remaining strings.
    script_args, training_args, model_args, dataset_args, debug_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args, dataset_args, debug_args)




'''
python src/run_training.py --multirun \
    training=sft_pairwise \
    model=base/qwen3_06b \
    training_dataset=sft/reddit/reddit
'''