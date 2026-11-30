"""Hydra entrypoint for all training tasks.

Replaces the shell scripts in src/training/training_scripts/.
Composes config from Hydra groups and calls the existing training scripts
via subprocess — no changes needed to sft.py or reward_trainer.py.

Usage:
    # Single-GPU training (default)
    python src/run_training.py training=reward model=base/reward_qwen3_4b \
        training_dataset=reward/reddit/large

    # Sweep models
    python src/run_training.py --multirun \
        training=sft_pairwise \
        model=base/qwen3_4b,base/qwen3_8b \
        training_dataset=sft/reddit/reddit
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

# These TRL args use store_true/store_false semantics (bare flag = True).
BARE_FLAG_ARGS = {"use_peft", "gradient_checkpointing"}


def _flatten_args(d: dict) -> list[str]:
    """Convert a dict of CLI args to a flat list, handling bools and bare flags."""
    args: list[str] = []
    for key, value in d.items():
        if value is None:
            continue
        if isinstance(value, bool):
            if key in BARE_FLAG_ARGS:
                if value:
                    args.append(f"--{key}")
                continue
            args.extend([f"--{key}", str(value)])
        else:
            args.extend([f"--{key}", str(value)])
    return args


def build_cli_args(cfg: DictConfig) -> list[str]:
    """Flatten the Hydra config into CLI args for the TRL training script."""
    training = OmegaConf.to_container(cfg.training, resolve=True)
    model = OmegaConf.to_container(cfg.model, resolve=True)
    training_dataset = OmegaConf.to_container(cfg.training_dataset, resolve=True)
    trl_args = training.get("trl_args", {})

    model_name = model["friendly_name"]
    version_tag = training_dataset["version_tag"]
    train_split = training_dataset["train_split"]
    trainer_type = training["trainer_type"]
    num_epochs = trl_args.get("num_train_epochs", 3)
    learning_rate = trl_args.get("learning_rate", "1e-5")

    hub_id = f"persist-lab/{model_name}-{trainer_type}-{version_tag}-{train_split}-{num_epochs}_Epochs"
    run_name = f"{trainer_type.upper()}_{model_name}-{version_tag}-{train_split}-{num_epochs}_Epochs-{learning_rate}_LR"
    output_dir = f"../models/{model_name}-{trainer_type}-{version_tag}-{train_split}"

    args = [
        "--model_name_or_path", model["model_id"],
        "--per_device_train_batch_size", str(training["per_device_train_batch_size"]),
        "--dataset_name", training_dataset["dataset_name"],
        "--dataset_train_split", train_split,
        "--lora_r", str(training["lora_r"]),
        "--lora_alpha", str(training["lora_alpha"]),
        "--output_dir", output_dir,
        "--hub_model_id", hub_id,
        "--run_name", run_name,
    ]
    args += _flatten_args(trl_args)
    args += _flatten_args(training_dataset.get("eval_args", {}))

    return args, hub_id


@hydra.main(version_base=None, config_path="../conf", config_name="train_config")
def main(cfg: DictConfig) -> None:
    training = cfg.training
    model = cfg.model

    mlflow_experiment = training.get("mlflow_experiment")
    if mlflow_experiment:
        os.environ["MLFLOW_EXPERIMENT_NAME"] = mlflow_experiment

    # Point MLflow at the project-root store so training metrics appear
    # alongside inference metrics in the same UI.
    os.environ.setdefault("MLFLOW_TRACKING_URI", (PROJECT_ROOT / "mlruns").as_uri())

    cli_args, hub_id = build_cli_args(cfg)

    os.environ["MLFLOW_TAGS"] = json.dumps({
        "mlflow.note.content": f"HF: https://huggingface.co/{hub_id}"
    })

    # Script path: src/training/sft.py -> training/sft.py (run from src/)
    script_rel = training.script_path.removeprefix("src/")

    # Build launch command: accelerate for multi-GPU, plain python for single-GPU
    accelerate_config = cfg.distributed.get("accelerate_config")
    if accelerate_config:
        accel_path = str(PROJECT_ROOT / accelerate_config)
        cmd = ["accelerate", "launch", "--config_file", accel_path, script_rel] + cli_args
    else:
        cmd = [sys.executable, script_rel] + cli_args

    print("=" * 80)
    print("Training Configuration:")
    print(f"  Trainer:     {training.trainer_type}")
    print(f"  Distributed: {accelerate_config or 'single-GPU'}")
    print(f"  Model:       {model.friendly_name} ({model.model_id})")
    print(f"  Dataset:     {cfg.training_dataset.dataset_name}")
    print(f"  Hub ID:      {hub_id}")
    print(f"  Command:     {' '.join(cmd)}")
    print("=" * 80)

    result = subprocess.run(cmd, cwd=str(SRC_DIR))
    if result.returncode != 0:
        raise RuntimeError(f"Training failed with exit code {result.returncode}")


if __name__ == "__main__":
    main()
