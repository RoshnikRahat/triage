import os
from dataclasses import dataclass, field

import torch
from accelerate import logging
from transformers import AutoModelForSequenceClassification, AutoTokenizer, HfArgumentParser
from dotenv import load_dotenv
load_dotenv()

from trl import (
    ModelConfig,
    RewardConfig,
    RewardTrainer,
    ScriptArguments,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

from utils.utils import load_hf_dataset

@dataclass
class DebugArguments:
    subset_debug: bool = field(default=False, metadata={"help": "Enable debug mode with 100 samples per split"})

if __name__ == "__main__":
    parser = HfArgumentParser((ScriptArguments, RewardConfig, ModelConfig, DebugArguments))
    script_args, training_args, model_args, debug_args = parser.parse_args_into_dataclasses()
    training_args.gradient_checkpointing_kwargs = dict(use_reentrant=False)

    ################
    # Model & Tokenizer
    ################
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    assert model_args.attn_implementation == "flash_attention_2", "Only flash attention 2 is supported for reward training"
    
    model_kwargs = dict(
        revision=model_args.model_revision,
        use_cache=False if training_args.gradient_checkpointing else True,
        dtype=torch.bfloat16,
        attn_implementation=model_args.attn_implementation,
    )
    
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    
    model = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path, num_labels=1, trust_remote_code=False, 
        **model_kwargs
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=False,
    )

    if model_args.use_peft and model_args.lora_task_type != "SEQ_CLS":
        raise ValueError(
            "You are using a `task_type` that is different than `SEQ_CLS` for PEFT. This will lead to silent bugs"
            " Make sure to pass --lora_task_type SEQ_CLS when using this script with PEFT.",
        )

    ##############
    # Load dataset
    ##############
    dataset = load_hf_dataset(script_args.dataset_name, split=None).select_columns(['chosen', 'rejected'])
    
    # Debug mode: subset to 100 samples per split
    if debug_args.subset_debug:
        print("Debug mode enabled: subsetting datasets to 100 samples each")
        for split in dataset.keys():
            if len(dataset[split]) > 100:
                dataset[split] = dataset[split].select(range(100))
    
    ##########
    # Training
    ##########
    trainer = RewardTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        peft_config=get_peft_config(model_args),
    )


    trainer.train()

    ############################
    # Save model and push to Hub
    ############################

    trainer.save_model(training_args.output_dir)

    if training_args.eval_strategy != "no":
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Save and push to hub
    if training_args.push_to_hub:
        trainer.push_to_hub()