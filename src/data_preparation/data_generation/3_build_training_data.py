"""
Build RM, SFT, and test datasets from pre-curated LLM-ranked triplets.

Takes the output of 2_triplet_gen.py (a DatasetDict with train/dev/test splits
containing anchor / more_urgent / less_urgent columns) and produces:
  - Reward-model DatasetDict (train/dev) in ChatML chosen/rejected format
  - SFT DatasetDict (train/dev) in ChatML prompt/completion format
  - Test dataset of plain-text chosen/rejected pairs for evaluation

Only triplets where ranking_matches_levels is True are used.

### EXAMPLE USAGE ###

  # Hub -> Hub
  python -m src.data_preparation.data_generation.3_build_training_data \
      --triplet_dataset "persist-lab/reddit-triplets-split-llm-ranked-5k" \
      --push_reward "persist-lab/reddit-llm-triplets-reward" \
      --push_sft "persist-lab/reddit-llm-triplets-sft" \
      --push_test "persist-lab/reddit-llm-triplets-test"

  # Local -> Local
  python -m src.data_preparation.data_generation.3_build_training_data \
      --triplet_dataset ./data/triplets \
      --output_reward ./data/reward \
      --output_sft ./data/sft \
      --output_test ./data/test

"""

import argparse
import os
import random
from pathlib import Path

import datasets
from dotenv import load_dotenv
load_dotenv()

from utils.utils import load_hf_dataset
from data_preparation.data_generation.data_gen_utils import (
    build_samples, build_test_pairs, build_filtered_pairs, difficulty, format_ehr_message,
)

REQUIRED_SPLITS = {"train", "dev", "test"}


def main():
    parser = argparse.ArgumentParser(description="Build RM / SFT training data from pre-curated triplets")
    parser.add_argument("--triplet_dataset", required=True, help="HuggingFace DatasetDict ID or local path (must have train/dev splits)")
    parser.add_argument("--push_reward", default=None, help="HuggingFace repo ID to push reward DatasetDict")
    parser.add_argument("--push_sft", default=None, help="HuggingFace repo ID to push SFT DatasetDict")
    parser.add_argument("--output_reward", default=None, help="Local directory to save reward DatasetDict")
    parser.add_argument("--output_sft", default=None, help="Local directory to save SFT DatasetDict")
    parser.add_argument("--push_test", default=None, help="HuggingFace repo ID to push test pairs dataset")
    parser.add_argument("--output_test", default=None, help="Local directory to save test pairs dataset")
    parser.add_argument("--push_filtered_pairs", default=None, help="HuggingFace repo ID to push flat audit dataset of all pairs that survived filtering (train/dev/test)")
    parser.add_argument("--output_filtered_pairs", default=None, help="Local directory to save flat audit dataset of all filtered pairs")
    parser.add_argument("--output_reward_ehr", default=None, help="Local directory to save EHR+message reward DatasetDict")
    parser.add_argument("--output_sft_ehr", default=None, help="Local directory to save EHR+message SFT DatasetDict")
    parser.add_argument("--output_test_ehr", default=None, help="Local directory to save EHR+message test pairs dataset")
    parser.add_argument("--output_reward_ehr_summary", default=None, help="Local directory to save EHR-summary+message reward DatasetDict")
    parser.add_argument("--output_sft_ehr_summary", default=None, help="Local directory to save EHR-summary+message SFT DatasetDict")
    parser.add_argument("--output_test_ehr_summary", default=None, help="Local directory to save EHR-summary+message test pairs dataset")
    parser.add_argument("--push_reward_summary", default=None, help="HuggingFace repo ID to push EHR-summary reward DatasetDict")
    parser.add_argument("--push_sft_summary", default=None, help="HuggingFace repo ID to push EHR-summary SFT DatasetDict")
    parser.add_argument("--push_test_summary", default=None, help="HuggingFace repo ID to push EHR-summary test pairs dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    has_reward_dest = args.push_reward or args.output_reward
    has_sft_dest = args.push_sft or args.output_sft
    has_test_dest = args.push_test or args.output_test
    has_ehr_dest = args.output_reward_ehr or args.output_sft_ehr or args.output_test_ehr
    has_ehr_summary_dest = (
        args.output_reward_ehr_summary or args.output_sft_ehr_summary or args.output_test_ehr_summary
        or args.push_reward_summary or args.push_sft_summary or args.push_test_summary
    )
    has_filtered_pairs_dest = args.push_filtered_pairs or args.output_filtered_pairs
    if not has_reward_dest and not has_sft_dest and not has_test_dest and not has_ehr_dest and not has_ehr_summary_dest and not has_filtered_pairs_dest:
        parser.error("At least one output destination is required (--push_reward, --output_reward, --push_sft, --output_sft, --push_test, --output_test, --output_*_ehr, --output_*_ehr_summary, --push_*_summary, or --*_filtered_pairs)")

    pushing = (
        args.push_reward or args.push_sft or args.push_test
        or args.push_reward_summary or args.push_sft_summary or args.push_test_summary
        or args.push_filtered_pairs
    )
    if pushing:
        assert "HF_TOKEN" in os.environ, "HF_TOKEN environment variable must be set to push to Hub"

    random.seed(args.seed)

    ds_dict = load_hf_dataset(args.triplet_dataset, split=None)
    assert isinstance(ds_dict, datasets.DatasetDict), (
        f"Expected a DatasetDict but got {type(ds_dict).__name__}. "
        f"The --triplet_dataset must point to a multi-split dataset with {REQUIRED_SPLITS} keys."
    )
    missing = REQUIRED_SPLITS - set(ds_dict.keys())
    assert not missing, (
        f"DatasetDict is missing required splits: {missing}. "
        f"Available splits: {set(ds_dict.keys())}"
    )

    reward_splits = {}
    sft_splits = {}

    for split_name in ("train", "dev"):
        triplet_ds = ds_dict[split_name]
        n_before = len(triplet_ds)
        # Only use triplets where LLM ranking aligns with ground-truth triage levels.
        # This quality gate (set in 2_triplet_gen.py) ensures training signal is correct.
        triplet_ds = triplet_ds.filter(lambda row: row["ranking_matches_levels"])
        print(f"\n[{split_name}] Kept {len(triplet_ds)}/{n_before} triplets where ranking matches levels")
        reward_ds, sft_ds = build_samples(triplet_ds)
        print(f"[{split_name}] Built {len(reward_ds)} reward samples and {len(sft_ds)} SFT samples")
        reward_splits[split_name] = reward_ds
        sft_splits[split_name] = sft_ds

    # --- Test set: plain chosen/rejected text pairs ---
    test_triplets = ds_dict["test"]
    n_before = len(test_triplets)
    test_triplets = test_triplets.filter(lambda row: row["ranking_matches_levels"])
    print(f"\n[test] Kept {len(test_triplets)}/{n_before} triplets where ranking matches levels")
    test_ds = build_test_pairs(test_triplets)
    print(f"[test] Built {len(test_ds)} chosen/rejected pairs")

    reward_dd = datasets.DatasetDict(reward_splits)
    sft_dd = datasets.DatasetDict(sft_splits)

    if args.output_reward:
        out = Path(args.output_reward)
        out.mkdir(parents=True, exist_ok=True)
        reward_dd.save_to_disk(str(out))
        print(f"\nSaved reward DatasetDict to {out}")

    if args.push_reward:
        print(f"\nPushing reward DatasetDict to {args.push_reward}")
        reward_dd.push_to_hub(args.push_reward, private=True, token=os.environ["HF_TOKEN"])

    if args.output_sft:
        out = Path(args.output_sft)
        out.mkdir(parents=True, exist_ok=True)
        sft_dd.save_to_disk(str(out))
        print(f"\nSaved SFT DatasetDict to {out}")

    if args.push_sft:
        print(f"\nPushing SFT DatasetDict to {args.push_sft}")
        sft_dd.push_to_hub(args.push_sft, private=True, token=os.environ["HF_TOKEN"])

    if args.output_test:
        out = Path(args.output_test)
        out.mkdir(parents=True, exist_ok=True)
        test_ds.save_to_disk(str(out))
        print(f"\nSaved test pairs to {out}")

    if args.push_test:
        print(f"\nPushing test pairs to {args.push_test}")
        test_ds.push_to_hub(args.push_test, private=True, token=os.environ["HF_TOKEN"])

    # --- Filtered-pairs audit dataset (plain message/response/level; not used by training) ---
    if has_filtered_pairs_dest:
        print("\n--- Building filtered-pairs audit dataset ---")
        filtered_pairs_splits = {}
        for split_name in ("train", "dev", "test"):
            triplet_ds = ds_dict[split_name].filter(lambda row: row["ranking_matches_levels"])
            filtered_pairs_splits[split_name] = build_filtered_pairs(triplet_ds)
            print(f"[{split_name}] Built {len(filtered_pairs_splits[split_name])} filtered pair rows")
        filtered_pairs_dd = datasets.DatasetDict(filtered_pairs_splits)

        if args.output_filtered_pairs:
            out = Path(args.output_filtered_pairs)
            out.mkdir(parents=True, exist_ok=True)
            filtered_pairs_dd.save_to_disk(str(out))
            print(f"\nSaved filtered-pairs DatasetDict to {out}")

        if args.push_filtered_pairs:
            print(f"\nPushing filtered-pairs DatasetDict to {args.push_filtered_pairs}")
            filtered_pairs_dd.push_to_hub(args.push_filtered_pairs, private=True, token=os.environ["HF_TOKEN"])

    # --- EHR+message variants ---
    # Same build logic as above, but with EHR+message formatted text. Produces parallel
    # datasets for EHR-aware training, enabling direct comparison with message-only baseline.
    if has_ehr_dest:
        has_ehr_cols = "anchor_ehr" in ds_dict["train"].column_names
        assert has_ehr_cols, (
            "EHR output destinations specified but triplet dataset has no 'anchor_ehr' column. "
            "Re-run 2_triplet_gen.py with --ehr_col to carry EHR data through."
        )

        print("\n--- Building EHR+message variants ---")
        reward_ehr_splits = {}
        sft_ehr_splits = {}

        for split_name in ("train", "dev"):
            triplet_ds = ds_dict[split_name]
            triplet_ds = triplet_ds.filter(lambda row: row["ranking_matches_levels"])
            reward_ds, sft_ds = build_samples(triplet_ds, use_ehr=True)
            print(f"[{split_name}] Built {len(reward_ds)} EHR reward samples and {len(sft_ds)} EHR SFT samples")
            reward_ehr_splits[split_name] = reward_ds
            sft_ehr_splits[split_name] = sft_ds

        test_triplets_ehr = ds_dict["test"]
        test_triplets_ehr = test_triplets_ehr.filter(lambda row: row["ranking_matches_levels"])
        test_ehr_ds = build_test_pairs(test_triplets_ehr, use_ehr=True)
        print(f"[test] Built {len(test_ehr_ds)} EHR chosen/rejected pairs")

        reward_ehr_dd = datasets.DatasetDict(reward_ehr_splits)
        sft_ehr_dd = datasets.DatasetDict(sft_ehr_splits)

        if args.output_reward_ehr:
            out = Path(args.output_reward_ehr)
            out.mkdir(parents=True, exist_ok=True)
            reward_ehr_dd.save_to_disk(str(out))
            print(f"\nSaved EHR reward DatasetDict to {out}")

        if args.output_sft_ehr:
            out = Path(args.output_sft_ehr)
            out.mkdir(parents=True, exist_ok=True)
            sft_ehr_dd.save_to_disk(str(out))
            print(f"\nSaved EHR SFT DatasetDict to {out}")

        if args.output_test_ehr:
            out = Path(args.output_test_ehr)
            out.mkdir(parents=True, exist_ok=True)
            test_ehr_ds.save_to_disk(str(out))
            print(f"\nSaved EHR test pairs to {out}")

    # --- EHR-summary+message variants ---
    # Same build logic as the EHR block above, but using the LLM-generated
    # natural-language summary (anchor_ehr_summary, etc.) instead of raw EHR.
    # Requires the triplet dataset to have been augmented by summarize_triplet_ehr.py.
    if has_ehr_summary_dest:
        has_summary_cols = "anchor_ehr_summary" in ds_dict["train"].column_names
        assert has_summary_cols, (
            "EHR-summary output destinations specified but triplet dataset has no "
            "'anchor_ehr_summary' column. Run summarize_triplet_ehr.py first to "
            "augment the triplet dataset with EHR summaries."
        )

        print("\n--- Building EHR-summary+message variants ---")
        reward_summary_splits = {}
        sft_summary_splits = {}

        for split_name in ("train", "dev"):
            triplet_ds = ds_dict[split_name]
            triplet_ds = triplet_ds.filter(lambda row: row["ranking_matches_levels"])
            reward_ds, sft_ds = build_samples(triplet_ds, use_ehr=True, ehr_col_suffix="ehr_summary")
            print(f"[{split_name}] Built {len(reward_ds)} EHR-summary reward samples and {len(sft_ds)} EHR-summary SFT samples")
            reward_summary_splits[split_name] = reward_ds
            sft_summary_splits[split_name] = sft_ds

        test_triplets_summary = ds_dict["test"]
        test_triplets_summary = test_triplets_summary.filter(lambda row: row["ranking_matches_levels"])
        test_summary_ds = build_test_pairs(test_triplets_summary, use_ehr=True, ehr_col_suffix="ehr_summary")
        print(f"[test] Built {len(test_summary_ds)} EHR-summary chosen/rejected pairs")

        reward_summary_dd = datasets.DatasetDict(reward_summary_splits)
        sft_summary_dd = datasets.DatasetDict(sft_summary_splits)

        if args.output_reward_ehr_summary:
            out = Path(args.output_reward_ehr_summary)
            out.mkdir(parents=True, exist_ok=True)
            reward_summary_dd.save_to_disk(str(out))
            print(f"\nSaved EHR-summary reward DatasetDict to {out}")

        if args.push_reward_summary:
            print(f"\nPushing EHR-summary reward DatasetDict to {args.push_reward_summary}")
            reward_summary_dd.push_to_hub(args.push_reward_summary, private=True, token=os.environ["HF_TOKEN"])

        if args.output_sft_ehr_summary:
            out = Path(args.output_sft_ehr_summary)
            out.mkdir(parents=True, exist_ok=True)
            sft_summary_dd.save_to_disk(str(out))
            print(f"\nSaved EHR-summary SFT DatasetDict to {out}")

        if args.push_sft_summary:
            print(f"\nPushing EHR-summary SFT DatasetDict to {args.push_sft_summary}")
            sft_summary_dd.push_to_hub(args.push_sft_summary, private=True, token=os.environ["HF_TOKEN"])

        if args.output_test_ehr_summary:
            out = Path(args.output_test_ehr_summary)
            out.mkdir(parents=True, exist_ok=True)
            test_summary_ds.save_to_disk(str(out))
            print(f"\nSaved EHR-summary test pairs to {out}")

        if args.push_test_summary:
            print(f"\nPushing EHR-summary test pairs to {args.push_test_summary}")
            test_summary_ds.push_to_hub(args.push_test_summary, private=True, token=os.environ["HF_TOKEN"])

    print("Done.")


if __name__ == "__main__":
    main()
