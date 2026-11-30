"""
LLM-based triplet generation for medical triage ranking.

Loads a HuggingFace DatasetDict (with train/dev/test splits), generates
stratified 3-tuples of documents per split, uses vLLM to rank them by
medical urgency, and saves the resulting triplet DatasetDict
(anchor / more_urgent / less_urgent) to disk, Hub, and MLflow.

### Flow ###

- Assert input is a DatasetDict with train, dev, test keys.
- For each split:
  - Sample triplets based on their inferred urgency level.
  - Build a prompt for the LLM to rank the triplets.
  - Prompt the LLM two times: once in the original order and once swapped.
  - Keep triplets where LLM is consistent across both orders.
- Aggregate all splits and push as a DatasetDict.

### EXAMPLE USAGE ###

  python -m src.data_preparation.data_generation.2_triplet_gen \
      --dataset "persist-lab/reddit-filtered-splits" \
      --model_config conf/model/generation/qwen3-14b-nothink.yaml \
      --max_triplets 5000 \
      --max_usage 5 \
      --push_to_hub "persist-lab/reddit-triplets-split-llm-ranked-5k"

"""

import argparse
import json
import os
import re
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv
load_dotenv()

import os
import datasets
import mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MLFLOW_TRACKING_URI", (PROJECT_ROOT / "mlruns").as_uri())
import pandas as pd

from utils.utils import load_hf_dataset, load_model_config, load_template, load_system_prompt
from inference.inference_functions import load_vllm_model, run_vllm_inference

PROMPT_DIR = Path(__file__).resolve().parents[3] / "prompts" / "data_prep"
SYSTEM_PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "system_prompt.txt"

REQUIRED_SPLITS = {"train", "dev", "test"}


def generate_triplet_indices(
    levels: List[int],
    max_triplets: int,
    max_usage: int,
    seed: int = 42,
) -> List[Tuple[int, int, int]]:
    """Generate stratified triplets of dataset indices.

    All 3 documents in a triplet are always from *different* levels.  If fewer
    than 3 distinct levels have available documents, sampling stops early rather
    than relaxing the constraint.

    Args:
        levels: Integer level for every row in the dataset.
        max_triplets: Maximum number of triplets to produce.
        max_usage: Maximum times a single document index can be selected.
        seed: Random seed.

    Returns:
        List of (idx_a, idx_b, idx_c) tuples.
    """
    rng = random.Random(seed)

    # level_map: {level_int -> [row indices in the dataset with that level]}
    level_map: dict[int, list[int]] = defaultdict(list)
    for idx, lvl in enumerate(levels):
        level_map[lvl].append(idx)

    # Every way to pick 3 distinct levels, e.g. (1,2,4), (1,3,5), ...
    # Shuffled to prevent bias toward low-numbered level combos getting more triplets.
    level_combos = list(combinations(sorted(level_map.keys()), 3))
    rng.shuffle(level_combos)

    usage_counter: dict[int, int] = defaultdict(int)  # caps per-doc reuse to maintain diversity
    seen: set[frozenset[int]] = set()                  # frozenset so {a,b,c} == {c,b,a} — order-agnostic dedup
    triplets: list[Tuple[int, int, int]] = []

    # Outer loop: keep making passes over all level combos until we hit the
    # target or run out of available documents.
    while len(triplets) < max_triplets:
        made_progress = False  # track whether this full pass produced anything

        # Inner loop: try one sample from each level combo per pass.
        # This spreads triplets evenly across level combinations.
        for l1, l2, l3 in level_combos:
            if len(triplets) >= max_triplets:
                break

            # Rebuild pools each time — docs that hit max_usage are excluded
            pool_1 = [i for i in level_map[l1] if usage_counter[i] < max_usage]
            pool_2 = [i for i in level_map[l2] if usage_counter[i] < max_usage]
            pool_3 = [i for i in level_map[l3] if usage_counter[i] < max_usage]

            # If any level is exhausted for this combo, skip it
            if not pool_1 or not pool_2 or not pool_3:
                continue

            # Pick one doc from each of the 3 levels
            a, b, c = rng.choice(pool_1), rng.choice(pool_2), rng.choice(pool_3)

            # Skip if we've already seen this exact set of 3 docs
            key = frozenset((a, b, c))
            if key in seen:
                continue

            seen.add(key)
            for i in (a, b, c):
                usage_counter[i] += 1
            triplets.append((a, b, c))
            made_progress = True

        # If a full pass over all combos produced nothing, every pool is
        # exhausted — stop early rather than looping forever.
        if not made_progress:
            break

    return triplets


def _render_one_prompt(template, dataset, doc_indices, text_col, comment_col, system_prompt):
    """Render a single ranking prompt for 3 document indices."""
    i, j, k = doc_indices
    content = template.render(
        text_1=dataset[i][text_col], comment_1=dataset[i][comment_col],
        text_2=dataset[j][text_col], comment_2=dataset[j][comment_col],
        text_3=dataset[k][text_col], comment_3=dataset[k][comment_col],
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def build_ranking_prompts(template, dataset, triplets, text_col, comment_col, system_prompt):
    """Build separate forward and reverse prompt lists for each triplet.

    Each triplet is ranked twice — once in original order, once with docs 1 and 3 swapped.
    Only triplets where both passes produce the same ranking are kept (consistency filter).
    """
    forward_prompts = []
    backward_prompts = []
    for idx_a, idx_b, idx_c in triplets:
        forward_prompts.append(_render_one_prompt(template, dataset, (idx_a, idx_b, idx_c), text_col, comment_col, system_prompt))
        backward_prompts.append(_render_one_prompt(template, dataset, (idx_c, idx_b, idx_a), text_col, comment_col, system_prompt))
    return forward_prompts, backward_prompts


# Handles markdown-wrapped JSON (```json ... ```) common in LLM outputs.
JSON_BLOCK_PATTERN = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_ranking(text: str) -> list[int] | None:
    """Parse JSON ranking output into [rank1, rank2, rank3]. Returns None on failure."""
    # Try to extract from markdown code block first, fall back to raw text.
    json_match = JSON_BLOCK_PATTERN.search(text)
    json_str = json_match.group(1) if json_match else text
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        return None
    try:
        vals = [int(data["rank1"]), int(data["rank2"]), int(data["rank3"])]
    except (KeyError, TypeError, ValueError):
        return None
    if sorted(vals) != [1, 2, 3]:  # must be a valid permutation of ranks 1, 2, 3
        return None
    return vals


def build_triplet_dataframe(dataset, triplets, rankings, level_col, id_col, text_col, comment_col, ehr_col=None, ehr_summary_col=None):
    """Build one triplet DataFrame from one ranking pass.

    Maps each (presentation, LLM-ranking) pair into a row that names which
    document is the more_urgent / anchor / less_urgent member of the triplet,
    then attaches each role's ground-truth level so a downstream consistency
    filter (`ranking_matches_levels`) can check the LLM against the labels.

    The function is called once per ranking pass (forward and backward), and
    the two outputs are joined downstream — only triplets where both passes
    assign the same documents to the same roles survive.

    Concrete example:
        Suppose `triplets[7] = (5, 17, 23)` — the 8th triplet shown to the LLM
        contained dataset rows 5, 17, and 23 (in that order). Their ground-truth
        levels read off the dataset are `dataset[5][level_col]=3`,
        `dataset[17][level_col]=1`, `dataset[23][level_col]=5` (lower = more
        urgent), so the "true" ranking would be 17 < 5 < 23.

        The LLM returns `rankings[7] = [2, 1, 3]`, meaning:
          - position 2 in the prompt is most urgent  -> presentation[1] = 17
          - position 1 in the prompt is middle       -> presentation[0] = 5
          - position 3 in the prompt is least urgent -> presentation[2] = 23

        After `[presentation[r-1] for r in ranking]` we get
        `(most, mid, least) = (17, 5, 23)`. The output row records:
          more_urgent_id    = id_of(17),  more_urgent_level = 1
          anchor_id         = id_of(5),   anchor_level      = 3
          less_urgent_id    = id_of(23),  less_urgent_level = 5

        Finally `ranking_matches_levels` checks `1 < 3 < 5` -> True, meaning
        the LLM's urgency ordering agrees with the preprocessing-assigned
        levels and this triplet is eligible to become training data.

        If the LLM had instead returned `[1, 2, 3]` (claiming row 5 was the
        most urgent), `ranking_matches_levels` would compare `3 < 1 < 5` ->
        False, and 3_build_training_data.py would discard the row.

    Args:
        dataset: HF Dataset with the source documents.
        triplets: List of (idx_a, idx_b, idx_c) index tuples into the dataset.
            Each tuple is the order in which docs were shown to the LLM.
        rankings: List of parsed LLM rankings — each is [rank1, rank2, rank3]
            (1-indexed positions in the *presentation* order, NOT dataset
            indices) or None if parsing failed. rank1 = most urgent.
        level_col: Column name for the ground-truth triage level int.
        id_col: Column name for unique document ID in the dataset.
        text_col: Column name for patient message text.
        comment_col: Column name for provider response text.
        ehr_col: Optional column name for EHR data. When set, stores *_ehr
            columns in the output so downstream scripts can build EHR+message
            variants.
        ehr_summary_col: Optional column name for LLM-summarized EHR. When set,
            stores *_ehr_summary pass-through columns so downstream scripts can
            build summary-EHR+message variants.
    
    Summary: Basically, we create a triplet based on the LLM ranking of the responses. We then at the end filter for the triplets that are consistent with the ground truth levels.
    """
    if len(rankings) != len(triplets):
        raise ValueError(
            f"Expected one ranking per triplet, got {len(rankings)} rankings "
            f"for {len(triplets)} triplets"
        )

    rows = []
    for sample_id, (presentation, ranking) in enumerate(zip(triplets, rankings)):
        # Skip triplets where JSON parsing of the LLM output failed upstream.
        # Dropping (rather than retrying) is fine because the dual-pass
        # consistency filter will already discard any triplet whose ranking
        # we couldn't trust on either pass.
        if ranking is None:
            continue

        # `ranking` is 1-indexed positions into `presentation`, e.g. [2, 1, 3]
        # means "the doc shown second is most urgent". Subtract 1 to get
        # 0-indexed positions, then look up the actual dataset indices.
        # Result: `most`/`mid`/`least` are dataset row indices.
        most, mid, least = [presentation[r - 1] for r in ranking]
        row = {
            "sample_id": sample_id,
            "more_urgent_id": dataset[most][id_col],
            "anchor_id": dataset[mid][id_col],
            "less_urgent_id": dataset[least][id_col],
            "anchor": dataset[mid][text_col],
            "more_urgent": dataset[most][text_col],
            "less_urgent": dataset[least][text_col],
            "anchor_response": dataset[mid][comment_col],
            "more_urgent_response": dataset[most][comment_col],
            "less_urgent_response": dataset[least][comment_col],
            "anchor_level": dataset[mid][level_col],
            "more_urgent_level": dataset[most][level_col],
            "less_urgent_level": dataset[least][level_col],
        }
        # Carry EHR data through so 3_build_training_data.py can build EHR+message variants.
        # EHR is not used for ranking — only message text drives the LLM ranking prompts.
        if ehr_col:
            row["anchor_ehr"] = dataset[mid][ehr_col]
            row["more_urgent_ehr"] = dataset[most][ehr_col]
            row["less_urgent_ehr"] = dataset[least][ehr_col]
        if ehr_summary_col:
            row["anchor_ehr_summary"] = dataset[mid][ehr_summary_col]
            row["more_urgent_ehr_summary"] = dataset[most][ehr_summary_col]
            row["less_urgent_ehr_summary"] = dataset[least][ehr_summary_col]
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Validates LLM ranking against ground-truth triage levels (lower level = more urgent).
    # Used as a quality filter in 3_build_training_data.py — only matching triplets become training data.
    df["ranking_matches_levels"] = (
        (df["more_urgent_level"] < df["anchor_level"])
        & (df["anchor_level"] < df["less_urgent_level"])
    )
    return df


def log_inference_table(formatted_prompts, raw_outputs, parsed_rankings, artifact_file):
    """Log LLM inputs/outputs as an MLflow table artifact."""
    df = pd.DataFrame({
        "prompt": formatted_prompts,
        "raw_output": raw_outputs,
        "parsed_ranking": [str(r) for r in parsed_rankings],
    })
    mlflow.log_table(df, artifact_file=artifact_file)


def process_split(split_name, ds, args, inference_kwargs, template, system_prompt):
    """Run the triplet-generation pipeline on a single split.

    Returns a pd.DataFrame of consistency-filtered triplets (may be empty).
    All MLflow metrics are prefixed with the split name.
    """
    prefix = f"{split_name}/"
    print(f"\n{'='*60}")
    print(f"Processing split: {split_name} ({len(ds)} samples)")
    print(f"{'='*60}")

    # Auto-generate sequential IDs if the dataset doesn't already have an ID column.
    if args.id_col not in ds.column_names:
        ds = ds.add_column(args.id_col, list(range(len(ds))))

    if args.debug:
        ds = ds.select(range(min(args.debug, len(ds))))
        print(f"DEBUG MODE: truncated to {len(ds)} samples")

    levels = ds[args.level_col]
    level_counts = defaultdict(int)
    for lvl in levels:
        level_counts[lvl] += 1
    print(f"Level distribution: {dict(sorted(level_counts.items()))}")

    print(f"Generating up to {args.max_triplets} triplets (max_usage={args.max_usage}) ...")
    triplets = generate_triplet_indices(levels, args.max_triplets, args.max_usage, seed=args.seed)

    if len(triplets) == 0:
        raise ValueError(f"No triplets for split {split_name}")

    # Build two sets of prompts: forward (original order) and backward (docs 1 & 3 swapped).
    # This dual-pass approach tests whether the LLM's ranking is robust to presentation order.
    forward_prompts, backward_prompts = build_ranking_prompts(
        template, ds, triplets, args.text_col, args.comment_col, system_prompt
    )
    # Swap indices to match backward prompt order so build_triplet_dataframe maps correctly.
    backward_triplets = [(idx_c, idx_b, idx_a) for idx_a, idx_b, idx_c in triplets]

    print(f"Running vLLM inference on {len(forward_prompts)} forward prompts ...")
    forward_predictions, forward_raw_outputs, forward_formatted_prompts = run_vllm_inference(
        forward_prompts, normalize_outputs=False, **inference_kwargs,
    )
    print(f"Running vLLM inference on {len(backward_prompts)} backward prompts ...")
    backward_predictions, backward_raw_outputs, backward_formatted_prompts = run_vllm_inference(
        backward_prompts, normalize_outputs=False, **inference_kwargs,
    )

    # Parse LLM JSON outputs into [rank1, rank2, rank3]. Unparseable outputs → None.
    forward_rankings = [parse_ranking(pred) for pred in forward_predictions]
    backward_rankings = [parse_ranking(pred) for pred in backward_predictions]

    log_inference_table(
        forward_formatted_prompts, forward_raw_outputs, forward_rankings,
        f"triplet_ranking_outputs_{split_name}_forward.json",
    )
    log_inference_table(
        backward_formatted_prompts, backward_raw_outputs, backward_rankings,
        f"triplet_ranking_outputs_{split_name}_backward.json",
    )

    # Build DataFrames mapping each triplet's LLM ranking to (more_urgent, anchor, less_urgent).
    # Forward uses original index order, backward uses swapped order — both are needed for
    # the consistency check below.
    ehr_col = getattr(args, "ehr_col", None)
    ehr_summary_col = getattr(args, "ehr_summary_col", None)
    forward_df = build_triplet_dataframe(
        ds, triplets, forward_rankings, args.level_col, args.id_col, args.text_col, args.comment_col, ehr_col=ehr_col, ehr_summary_col=ehr_summary_col
    )
    backward_df = build_triplet_dataframe(
        ds, backward_triplets, backward_rankings, args.level_col, args.id_col, args.text_col, args.comment_col, ehr_col=ehr_col, ehr_summary_col=ehr_summary_col
    )

    # Consistency filter: keep only triplets where forward and backward passes assigned
    # the same documents to more_urgent / anchor / less_urgent roles. If the LLM flips
    # its ranking when document order changes, that triplet is unreliable.
    merged = forward_df.merge(
        backward_df[["sample_id", "more_urgent_id", "anchor_id", "less_urgent_id"]],
        on="sample_id",
        suffixes=("_forward", "_backward"),
    )
    match_mask = (
        (merged["more_urgent_id_forward"] == merged["more_urgent_id_backward"])
        & (merged["anchor_id_forward"] == merged["anchor_id_backward"])
        & (merged["less_urgent_id_forward"] == merged["less_urgent_id_backward"])
    )
    consistent_count = int(match_mask.sum())
    both_parsed = len(merged)
    inconsistent_count = both_parsed - consistent_count
    either_failed = len(triplets) - both_parsed
    print(f"Consistency: {consistent_count} consistent, {inconsistent_count} inconsistent, {either_failed} unparseable (of {len(triplets)} total)")

    # Keep only forward-pass data for consistent triplets (forward is the canonical version).
    df = forward_df[forward_df["sample_id"].isin(merged.loc[match_mask, "sample_id"])].copy()
    df = df.drop(columns="sample_id").reset_index(drop=True)
    print(f"Final triplets for {split_name}: {len(df)}")

    return df


def run_pipeline(args):
    if args.push_to_hub:
        assert "HF_TOKEN" in os.environ, (
            "HF_TOKEN environment variable must be set to push to Hub"
        )

    ds_dict = load_hf_dataset(args.dataset, split=None)
    assert isinstance(ds_dict, datasets.DatasetDict), (
        f"Expected a DatasetDict but got {type(ds_dict).__name__}. "
        f"The --dataset must point to a multi-split dataset with {REQUIRED_SPLITS} keys."
    )
    missing = REQUIRED_SPLITS - set(ds_dict.keys())
    assert not missing, (
        f"DatasetDict is missing required splits: {missing}. "
        f"Available splits: {set(ds_dict.keys())}"
    )

    for split_name in REQUIRED_SPLITS:
        print(f"  {split_name}: {len(ds_dict[split_name])} samples")

    inference_kwargs = load_model_config(args.model_config)
    llm, tokenizer = load_vllm_model(
        inference_kwargs["model_id"],
        engine_kwargs=inference_kwargs.get("engine_kwargs"),
    )
    inference_kwargs["llm"] = llm
    inference_kwargs["tokenizer"] = tokenizer

    template = load_template(str(PROMPT_DIR / "triplet_ranking.txt"))
    system_prompt = load_system_prompt(str(SYSTEM_PROMPT_PATH))

    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({
            "dataset": args.dataset,
            "model_config": args.model_config,
            "model_id": inference_kwargs["model_id"],
            "max_triplets": args.max_triplets,
            "max_usage": args.max_usage,
            "seed": args.seed,
        })

        split_dfs: dict[str, pd.DataFrame] = {}
        for split_name in ("train", "dev", "test"):
            df = process_split(
                split_name, ds_dict[split_name], args,
                inference_kwargs, template, system_prompt,
            )
            # Final-stage filter: drop triplets where the LLM's (consistent)
            # ranking disagrees with the preprocessing-assigned levels. After
            # this, every saved triplet is training-eligible, so the matching
            # filter in 3_build_training_data.py is a defensive no-op for
            # freshly-built datasets.
            n_before_match = len(df)
            df = df[df["ranking_matches_levels"]].reset_index(drop=True)
            print(
                f"Level-match filter ({split_name}): "
                f"kept {len(df)}/{n_before_match} where "
                f"more_urgent_level < anchor_level < less_urgent_level"
            )

            # Sanity check: walk every kept triplet and assert the strict level
            # ordering more_urgent_level < anchor_level < less_urgent_level holds.
            # Catches any pipeline drift where the role labels and the level
            # values would disagree on a row that gets used downstream.
            for i, row in df.iterrows():
                mu, anc, lu = row["more_urgent_level"], row["anchor_level"], row["less_urgent_level"]
                assert mu < anc < lu, (
                    f"Level-ordering sanity check failed in {split_name} row {i}: "
                    f"more_urgent_level={mu}, anchor_level={anc}, less_urgent_level={lu} "
                    f"(expected more_urgent < anchor < less_urgent)"
                )
            split_dfs[split_name] = df

        total = sum(len(df) for df in split_dfs.values())
        mlflow.log_metric("total_final_triplets", total)
        print(f"\n{'='*60}")
        print(f"All splits complete. Total triplets: {total}")
        for name, df in split_dfs.items():
            print(f"  {name}: {len(df)}")

        if args.output_path:
            dd = datasets.DatasetDict({
                name: datasets.Dataset.from_pandas(df)
                for name, df in split_dfs.items()
            })
            output_dir = Path(args.output_path)
            output_dir.mkdir(parents=True, exist_ok=True)
            dd.save_to_disk(str(output_dir))
            print(f"Saved triplet DatasetDict to {output_dir}")

        if args.push_to_hub:
            dd = datasets.DatasetDict({
                name: datasets.Dataset.from_pandas(df)
                for name, df in split_dfs.items()
            })
            print(f"Pushing triplet DatasetDict to Hub: {args.push_to_hub}")
            dd.push_to_hub(args.push_to_hub, private=True, token=os.environ["HF_TOKEN"])

        print("Done.")


def main():
    parser = argparse.ArgumentParser(description="LLM-based triplet generation for medical triage ranking")
    parser.add_argument("--dataset", required=True, help="HuggingFace DatasetDict ID (must have train/dev/test splits)")
    parser.add_argument("--id_col", default="id", help="Column name for unique document ID")
    parser.add_argument("--text_col", default="patient_message", help="Column name for patient text")
    parser.add_argument("--comment_col", default="provider_response", help="Column name for provider response")
    parser.add_argument("--level_col", default="triage_level_int", help="Column name for integer triage level")
    parser.add_argument("--ehr_col", default=None, help="Column name for EHR data. When set, carries EHR through to triplet output")
    parser.add_argument("--ehr_summary_col", default=None, help="Column name for LLM-summarized EHR. When set, carries *_ehr_summary pass-through columns into the triplet output")
    parser.add_argument("--model_config", required=True, help="Path to model YAML config")
    parser.add_argument("--max_triplets", type=int, default=1000, help="Max triplets to rank per split")
    parser.add_argument("--max_usage", type=int, default=5, help="Max times a document can be selected")
    parser.add_argument("--push_to_hub", default=None, help="HuggingFace repo ID to push triplet DatasetDict")
    parser.add_argument("--output_path", default=None, help="Local directory to save per-split parquet files")
    parser.add_argument("--debug", type=int, default=None, help="If set, only process the first N samples per split")
    parser.add_argument("--experiment_name", default="triplet_gen", help="MLflow experiment name")
    parser.add_argument("--run_name", default=None, help="MLflow run name (auto-generated if omitted)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for triplet sampling")
    args = parser.parse_args()

    if not args.push_to_hub and not args.output_path:
        parser.error("At least one of --push_to_hub or --output_path is required")

    run_pipeline(args)


if __name__ == "__main__":
    main()
