"""Build & push the Reddit multi-class SFT dataset from already-pushed splits.

Use when `1_create_splits.py` has already produced & pushed the train/dev/test
splits but the multi-class variant was never pushed (the original pipeline
only saved it locally). Mirrors the build that `1_create_splits.py` does for
fresh runs — same `build_multiclass_sft` body, same Hub push idiom.

For Synth, the equivalent push happens inline inside
`src/data_preparation/data_generation/synth/prep_synth_data.py` since that
pipeline is cheap to re-run.

### EXAMPLE USAGE ###

  python -m src.data_preparation.data_generation.push_multiclass_sft \
      --splits_dataset persist-lab/reddit-filtered-splits \
      --push_to_hub persist-lab/reddit-multiclass-sft
"""

import argparse
import os

import datasets
from datasets import DatasetDict
from dotenv import load_dotenv

from data_preparation.data_generation.multiclass_sft_utils import build_multiclass_sft


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--splits_dataset", default="persist-lab/reddit-filtered-splits",
        help="Hub or local DatasetDict with train/dev/test splits",
    )
    parser.add_argument(
        "--message_col", default="patient_message",
        help="Column holding the patient message text",
    )
    parser.add_argument(
        "--push_to_hub", default="persist-lab/reddit-multiclass-sft",
        help="Target Hub repo for the multi-class DatasetDict",
    )
    args = parser.parse_args()
    assert "HF_TOKEN" in os.environ, "HF_TOKEN environment variable must be set to push to Hub"

    print(f"Loading splits from {args.splits_dataset!r}")
    dd = datasets.load_dataset(args.splits_dataset)
    for split in ("train", "dev", "test"):
        assert split in dd, f"Expected split {split!r} in {args.splits_dataset!r}, got {list(dd.keys())}"
        assert args.message_col in dd[split].column_names, (
            f"Split {split!r} missing message column {args.message_col!r}; "
            f"got {dd[split].column_names}"
        )

    mc_splits = {}
    for split_name, split_ds in dd.items():
        mc_splits[split_name] = build_multiclass_sft(split_ds, args.message_col)
        print(f"  {split_name}: {len(mc_splits[split_name])} samples")

    print(f"Pushing to {args.push_to_hub} ...")
    DatasetDict(mc_splits).push_to_hub(args.push_to_hub, private=True, token=os.environ["HF_TOKEN"])
    print("Done.")


if __name__ == "__main__":
    main()
