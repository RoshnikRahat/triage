"""Hydra entrypoint for all inference tasks.

Composes config from Hydra groups and calls the inference scripts directly —
no subprocess or temp files needed.

Usage:
    # Single run
    python src/run_inference.py mode=pairwise/instruct model=base/qwen3_4b

    # Sweep modes
    python src/run_inference.py --multirun mode=pairwise/instruct,rerank/instruct model=base/qwen3_4b

    # Override dataset
    python src/run_inference.py mode=pairwise/instruct model=base/qwen3_4b dataset=pairwise/pmr_reddit_test
"""

import os
import sys
from pathlib import Path

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent

# Point MLflow at the project-root store so inference metrics appear
# alongside training/preprocessing metrics in the same UI.
os.environ.setdefault("MLFLOW_TRACKING_URI", (PROJECT_ROOT / "mlruns").as_uri())

# Add src/ to path so inference script imports resolve
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def build_cfg_dict(cfg: DictConfig) -> dict:
    """Merge Hydra groups into a flat config dict matching what inference scripts expect."""
    # Task and dataset are composed via the mode config's defaults list
    task = cfg.mode.task
    dataset = cfg.mode.dataset

    # Start with mode config (template_path, output_dir, vllm params, etc.)
    merged = OmegaConf.to_container(cfg.mode, resolve=True)
    merged.pop('task', None)
    merged.pop('dataset', None)

    # Add mode name explicitly
    merged['mode'] = merged.pop('mode_name')

    # Add model fields
    merged['model_id'] = cfg.model.model_id
    merged['lora_path'] = cfg.model.get('lora_path')

    # Add dataset fields
    merged['input_path'] = dataset.dataset_path
    merged['split'] = dataset.dataset_split

    # Build MLflow run name
    task_name = task.task_name
    dataset_tag = dataset.dataset_tag
    dataset_split = dataset.dataset_split
    friendly_name = cfg.model.friendly_name
    suffix = f"_rerank_{dataset_split}" if task_name in ("rerank", "rerank_multiclass") else f"_{dataset_split}"
    merged['mlflow_run_name'] = f"{dataset_tag}_{friendly_name}_{merged['mode']}{suffix}"

    # Handle disable_logging override
    if cfg.get("disable_logging", False):
        merged['disable_logging'] = True

    return merged


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    load_dotenv()
    task_name = cfg.mode.task.task_name
    merged = build_cfg_dict(cfg)

    print("=" * 80)
    print(f"  Task:    {task_name}")
    print(f"  Mode:    {merged['mode']}")
    print(f"  Model:   {merged['model_id']}")
    if merged.get('lora_path'):
        print(f"  LoRA:    {merged['lora_path']}")
    print(f"  Dataset: {merged['input_path']} [{merged['split']}]")
    print(f"  MLflow:  {merged['mlflow_run_name']}")
    print("=" * 80)

    if task_name == "pairwise_cls":
        from inference.pairwise_cls.run_pairwise_cls import run
    elif task_name == "rerank":
        from inference.rerank.run_rerank_inference import run
    elif task_name == "rerank_multiclass":
        from inference.rerank.run_multiclass_sorting_inference import run
    else:
        raise ValueError(f"Unknown task: {task_name}")

    run(merged)


if __name__ == "__main__":
    main()
