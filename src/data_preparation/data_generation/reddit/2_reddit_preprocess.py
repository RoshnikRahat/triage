"""
Preprocessing pipeline for Reddit medical triage data.

Loads a HuggingFace dataset and applies a sequence of LLM-based filters:
  1. Age filter — keeps only posts from adults (18+)
  2. Acute detection — keeps only posts about acute, unmanaged conditions
  3. Triage-readiness filter — removes UNCLEAR, MIXED SIGNAL, and SUPPORTIVE CARE
  4. Triage level assignment — classifies remaining posts into levels 1–6

### EXAMPLE USAGE ###

  # Save locally:
  python -m src.data_preparation.data_generation.reddit_preprocess \
      --dataset "org/reddit-medical-raw" \
      --split train \
      --message_col post_body \
      --response_col top_comment \
      --model_config conf/model/generation/llama_8b.yaml \
      --output_dir data/processed/reddit_triage

  # Push to Hub:
  python -m src.data_preparation.data_generation.reddit_preprocess \
      --dataset "persist-lab/raw_reddit_data_single_comment_v3_all" \
      --split all_data \
      --message_col text \
      --response_col comment \
      --model_config conf/model/generation/qwen3-32B-think.yaml \
      --push_to_hub "persist-lab/reddit-filtered-all-single-qwen3"
"""

import argparse
import os
from pathlib import Path

import mlflow
import pandas as pd

from utils.utils import load_hf_dataset, load_model_config, load_template
from inference.inference_functions import load_vllm_model, run_vllm_inference
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[4]
os.environ.setdefault("MLFLOW_TRACKING_URI", (PROJECT_ROOT / "mlruns").as_uri())

PROMPT_DIR = Path(__file__).resolve().parents[4] / "prompts" / "data_prep" / "reddit"

VALID_TRIAGE_LEVELS = {f"LEVEL {i}" for i in range(1, 7)}

COARSE_TO_LEVEL = {
    "EMERGENCY": "LEVEL 1",
    "SAME_DAY": "LEVEL 2",
    "SELF_CARE": "LEVEL 5",
    "NO_ACTION": "LEVEL 6",
}
VALID_COARSE = set(COARSE_TO_LEVEL) | {"APPOINTMENT"}
APPOINTMENT_TIMING_TO_LEVEL = {"URGENT": "LEVEL 3", "ROUTINE": "LEVEL 4"}


def log_inference_table(stage_name, formatted_prompts, raw_outputs, parsed_outputs):
    """Log a stage's inputs/outputs as an MLflow table artifact."""
    df = pd.DataFrame({
        "prompt": formatted_prompts,
        "raw_output": raw_outputs,
        "parsed_output": parsed_outputs,
    })
    mlflow.log_table(df, artifact_file=f"{stage_name}.json")


def build_prompts(template, dataset, template_kwargs_fn):
    """Render a Jinja2 template for each row and wrap as chat message lists."""
    return [
        [{"role": "user", "content": template.render(**template_kwargs_fn(row))}]
        for row in dataset
    ]

def filter_by_predictions(dataset, predictions, keep_fn):
    """Return a filtered dataset keeping only rows where keep_fn(prediction) is True."""
    keep_indices = [i for i, pred in enumerate(predictions) if keep_fn(pred)]
    return dataset.select(keep_indices), [predictions[i] for i in keep_indices]

def push_intermediate(ds, hub_root, suffix):
    """Push an intermediate dataset to {hub_root}-{suffix} on the Hub."""
    repo_id = f"{hub_root}-{suffix}"
    print(f"Pushing intermediate dataset to Hub: {repo_id}")
    ds.push_to_hub(repo_id, private=True)


STANDARD_COLUMNS = {
    "message": "patient_message",
    "response": "provider_response",
}


def standardize_columns(ds, col_mapping):
    """Rename input columns to standard output names, dropping originals that differ."""
    for src, dst in col_mapping.items():
        if src != dst:
            ds = ds.rename_column(src, dst)
    return ds


def run_pipeline(args):
    # Wrapper detects local vs hub and loads the dataset accordingly.
    ds = load_hf_dataset(args.dataset, split=args.split)
    if args.debug:
        ds = ds.select(range(min(args.debug, len(ds))))
        print(f"DEBUG MODE: truncated to {len(ds)} samples")
    print(f"Loaded {len(ds)} samples")

    age_template = load_template(str(PROMPT_DIR / "age_filter.txt"))
    acute_template = load_template(str(PROMPT_DIR / "detect_acute.txt"))
    triage_filter_template = load_template(str(PROMPT_DIR / "triage_readiness_filter.txt"))
    triage_coarse_template = load_template(str(PROMPT_DIR / "triage_level_coarse.txt"))
    appointment_timing_template = load_template(str(PROMPT_DIR / "triage_level_appointment_timing.txt"))

    inference_kwargs = load_model_config(args.model_config)
    llm, tokenizer = load_vllm_model(
        inference_kwargs["model_id"],
        engine_kwargs=inference_kwargs.get("engine_kwargs"),
    )
    inference_kwargs["llm"] = llm
    inference_kwargs["tokenizer"] = tokenizer

    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({
            "dataset": args.dataset,
            "split": args.split,
            "model_config": args.model_config,
            "model_id": inference_kwargs["model_id"],
            "initial_samples": len(ds),
        })

        # ── Stage 1: Age filter ──────────────────────────────────────
        print("\n" + "=" * 80)
        print("Stage 1: Age Filter")
        print(f"Samples entering stage: {len(ds)}")
        print("=" * 80)

        prompts = build_prompts(
            age_template, ds,
            lambda row: {"reddit_post": row[args.message_col]},
        )
        predictions, raw_outputs, formatted_prompts = run_vllm_inference(
            prompts, **inference_kwargs,
        )
        log_inference_table("stage1_age_filter", formatted_prompts, raw_outputs, predictions)
        predictions = [p.strip().upper() for p in predictions]
        ds, _ = filter_by_predictions(ds, predictions, lambda p: p == "YES")
        mlflow.log_metric("samples_after_age_filter", len(ds))
        print(f"Samples after age filter: {len(ds)}")

        if len(ds) == 0:
            print("No samples remain after age filter. Exiting.")
            return ds

        if args.push_to_hub:
            push_intermediate(ds, args.push_to_hub, "age-filtered")

        # ── Stage 2: Acute detection ─────────────────────────────────
        print("\n" + "=" * 80)
        print("Stage 2: Acute Detection")
        print(f"Samples entering stage: {len(ds)}")
        print("=" * 80)

        prompts = build_prompts(
            acute_template, ds,
            lambda row: {"reddit_post": row[args.message_col]},
        )
        predictions, raw_outputs, formatted_prompts = run_vllm_inference(
            prompts, **inference_kwargs,
        )
        log_inference_table("stage2_acute_detection", formatted_prompts, raw_outputs, predictions)
        predictions = [p.strip().upper() for p in predictions]
        ds, _ = filter_by_predictions(ds, predictions, lambda p: p == "YES")
        mlflow.log_metric("samples_after_acute_filter", len(ds))
        print(f"Samples after acute filter: {len(ds)}")

        if len(ds) == 0:
            print("No samples remain after acute filter. Exiting.")
            return ds

        if args.push_to_hub:
            push_intermediate(ds, args.push_to_hub, "acute-filtered")

        # ── Stage 3: Triage-readiness filter ────────────────────────
        print("\n" + "=" * 80)
        print("Stage 3: Triage-Readiness Filter")
        print(f"Samples entering stage: {len(ds)}")
        print("=" * 80)

        prompts = build_prompts(
            triage_filter_template, ds,
            lambda row: {"comment": row[args.response_col]},
        )
        predictions, raw_outputs, formatted_prompts = run_vllm_inference(
            prompts, **inference_kwargs,
        )
        log_inference_table("stage3_triage_filter", formatted_prompts, raw_outputs, predictions)
        predictions = [p.strip().upper() for p in predictions]
        ds, _ = filter_by_predictions(ds, predictions, lambda p: p == "TRIAGE-READY")
        mlflow.log_metric("samples_after_triage_filter", len(ds))
        print(f"Samples after triage-readiness filter: {len(ds)}")

        if len(ds) == 0:
            print("No samples remain after triage-readiness filter. Exiting.")
            return ds

        if args.push_to_hub:
            push_intermediate(ds, args.push_to_hub, "triage-filtered")

        # ── Stage 4: Triage level assignment (two-stage) ─────────────
        # Stage 4A: coarse routing → EMERGENCY / SAME_DAY / APPOINTMENT / SELF_CARE / NO_ACTION
        # Stage 4B: on APPOINTMENT rows only, binary URGENT / ROUTINE → LEVEL 3 / LEVEL 4
        print("\n" + "=" * 80)
        print("Stage 4A: Coarse Care-Type Routing")
        print(f"Samples entering stage: {len(ds)}")
        print("=" * 80)

        coarse_prompts = build_prompts(
            triage_coarse_template, ds,
            lambda row: {"comment": row[args.response_col]},
        )
        coarse_preds, coarse_raw, coarse_fmt = run_vllm_inference(
            coarse_prompts, **inference_kwargs,
        )
        log_inference_table("stage4a_coarse_routing", coarse_fmt, coarse_raw, coarse_preds)
        coarse_preds = [p.strip().upper() for p in coarse_preds]

        ds, coarse_labels = filter_by_predictions(
            ds, coarse_preds, lambda p: p in VALID_COARSE,
        )
        print(f"Samples with valid coarse label: {len(ds)}")

        # Partition: appointment rows need stage 4B, the rest resolve directly.
        appt_indices = [i for i, lbl in enumerate(coarse_labels) if lbl == "APPOINTMENT"]
        print(f"Appointment rows → stage 4B: {len(appt_indices)}")
        print(f"Direct-map rows: {len(coarse_labels) - len(appt_indices)}")

        triage_labels = [
            None if lbl == "APPOINTMENT" else COARSE_TO_LEVEL[lbl]
            for lbl in coarse_labels
        ]

        if appt_indices:
            print("\n" + "=" * 80)
            print("Stage 4B: Appointment Timing (URGENT / ROUTINE)")
            print(f"Samples entering stage: {len(appt_indices)}")
            print("=" * 80)

            appt_ds = ds.select(appt_indices)
            timing_prompts = build_prompts(
                appointment_timing_template, appt_ds,
                lambda row: {"comment": row[args.response_col]},
            )
            timing_preds, timing_raw, timing_fmt = run_vllm_inference(
                timing_prompts, **inference_kwargs,
            )
            log_inference_table("stage4b_appointment_timing", timing_fmt, timing_raw, timing_preds)
            timing_preds = [p.strip().upper() for p in timing_preds]

            for local_i, ds_i in enumerate(appt_indices):
                lvl = APPOINTMENT_TIMING_TO_LEVEL.get(timing_preds[local_i])
                triage_labels[ds_i] = lvl  # None if model produced an invalid timing label

        # Drop rows where stage 4B failed to produce a valid label.
        ds, triage_labels = filter_by_predictions(
            ds, triage_labels, lambda p: p in VALID_TRIAGE_LEVELS,
        )
        ds = ds.add_column("triage_level", triage_labels)
        mlflow.log_metric("samples_after_triage_labeling", len(ds))
        print(f"Samples after two-stage triage labeling: {len(ds)}")

        if len(ds) == 0:
            print("No samples remain after triage labeling. Exiting.")
            return ds

        # ── Standardize columns and save / push results ────────────────
        ds = standardize_columns(ds, {
            args.message_col: STANDARD_COLUMNS["message"],
            args.response_col: STANDARD_COLUMNS["response"],
        })

        if args.push_to_hub:
            print(f"Pushing final dataset to Hub: {args.push_to_hub}")
            ds.push_to_hub(args.push_to_hub, private=True)

        if args.output_dir:
            output_path = Path(args.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            ds.save_to_disk(str(output_path))
            print(f"Saved filtered dataset to {output_path}")

        print(f"\nPipeline complete. Final dataset size: {len(ds)}")
        mlflow.log_metric("final_samples", len(ds))
        return ds


def main():
    parser = argparse.ArgumentParser(description="Reddit medical triage preprocessing pipeline")
    parser.add_argument("--dataset", required=True, help="HuggingFace dataset ID")
    parser.add_argument("--split", default="train", help="Dataset split to use")
    parser.add_argument("--message_col", required=True, help="Column name for the reddit post / message")
    parser.add_argument("--response_col", required=True, help="Column name for the provider response / comment")
    parser.add_argument("--model_config", required=True, help="Path to model YAML config (model_id, engine_kwargs, sampling_params)")
    parser.add_argument("--push_to_hub", default=None, help="HuggingFace repo ID to push the filtered dataset to")
    parser.add_argument("--output_dir", default=None, help="Local directory to save the filtered dataset")
    parser.add_argument("--debug", type=int, default=None, help="If set, only process the first N samples")
    parser.add_argument("--experiment_name", default="reddit_preprocess", help="MLflow experiment name")
    parser.add_argument("--run_name", default=None, help="MLflow run name (auto-generated if omitted)")
    args = parser.parse_args()

    if not args.push_to_hub and not args.output_dir:
        parser.error("At least one of --push_to_hub or --output_dir is required")

    run_pipeline(args)


if __name__ == "__main__":
    main()
