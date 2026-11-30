"""
Create train / dev / test splits from a HuggingFace dataset (Hub or local)
and save to disk and/or push to the Hub.

### EXAMPLE USAGE ###

  # Load from Hub, push back to Hub
  python -m src.data_preparation.data_generation.1_create_splits \
      --source_dataset "persist-lab/reddit-filtered-all-single" \
      --source_split all_data \
      --push_to_hub "persist-lab/reddit-filtered-splits"

  # Load from local disk, save splits locally
  python -m src.data_preparation.data_generation.1_create_splits \
      --source_dataset ./data/raw/reddit-filtered \
      --output_path ./data/processed/reddit-splits

"""

import argparse
import os
import re
from collections import Counter
from pathlib import Path

import datasets
import dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split as sk_train_test_split

from data_preparation.data_generation.data_gen_utils import build_test_inbox
from data_preparation.data_generation.multiclass_sft_utils import build_multiclass_sft
from utils.utils import load_hf_dataset

dotenv.load_dotenv()


def parse_level(level_str: str) -> int:
    """Extract integer from a level string like 'Level 3' or 'LEVEL 3'.

    Anchored to the literal token "level" so unrelated digits in the string
    (e.g. patient age) cannot be picked up as the label.
    """
    match = re.search(r"level\s+(\d+)", str(level_str), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot parse level from: {level_str!r}")
    level = int(match.group(1))
    if not 1 <= level <= 6:
        raise ValueError(f"Parsed level {level} out of range 1..6 from: {level_str!r}")
    return level


def check_no_exact_overlap(train_texts, dev_texts, test_texts):
    """Assert that no text appears in more than one split."""
    train_set, dev_set, test_set = set(train_texts), set(dev_texts), set(test_texts)
    train_dev = train_set & dev_set
    train_test = train_set & test_set
    dev_test = dev_set & test_set
    assert not train_dev, f"train/dev overlap: {len(train_dev)} shared texts"
    assert not train_test, f"train/test overlap: {len(train_test)} shared texts"
    assert not dev_test, f"dev/test overlap: {len(dev_test)} shared texts"
    print("  [PASS] No exact-match overlap between splits")


def check_no_patient_overlap(train_pids, dev_pids, test_pids):
    """Assert that no patient_id appears in more than one split."""
    train_set, dev_set, test_set = set(train_pids), set(dev_pids), set(test_pids)
    train_dev = train_set & dev_set
    train_test = train_set & test_set
    dev_test = dev_set & test_set
    assert not train_dev, f"train/dev patient overlap: {len(train_dev)} shared patients"
    assert not train_test, f"train/test patient overlap: {len(train_test)} shared patients"
    assert not dev_test, f"dev/test patient overlap: {len(dev_test)} shared patients"
    print("  [PASS] No patient_id overlap between splits")


def split_by_patient(ds, patient_id_col, level_col, test_size, seed):
    """Patient-grouped train/dev/test split, stratified by each patient's majority level.

    When patients have several messages sharing one EHR, a message-level split would
    leak patient identity (and EHR) across splits. Group by patient_id, compute each
    patient's modal triage level, then stratify the patient-level split on that level.
    `test_size` is the dev+test fraction (matches the message-level path); dev/test is
    a 50/50 split of that holdout.
    """
    from collections import defaultdict

    pid_to_levels = defaultdict(list)
    for pid, lvl in zip(ds[patient_id_col], ds[level_col]):
        pid_to_levels[pid].append(lvl)
    patient_ids = sorted(pid_to_levels.keys())
    majority_level = [Counter(pid_to_levels[pid]).most_common(1)[0][0] for pid in patient_ids]

    train_pids, dev_test_pids, _, dev_test_levels = sk_train_test_split(
        patient_ids, majority_level, test_size=test_size, random_state=seed, stratify=majority_level,
    )

    dev_pids, test_pids = sk_train_test_split(
        dev_test_pids, test_size=0.5, random_state=seed, stratify=dev_test_levels,
    )

    train_set, dev_set, test_set = set(train_pids), set(dev_pids), set(test_pids)
    train_idx, dev_idx, test_idx = [], [], []
    for i, pid in enumerate(ds[patient_id_col]):
        if pid in train_set:
            train_idx.append(i)
        elif pid in dev_set:
            dev_idx.append(i)
        elif pid in test_set:
            test_idx.append(i)
        else:
            raise RuntimeError(f"patient_id {pid!r} at row {i} not assigned to any split")

    return ds.select(train_idx), ds.select(dev_idx), ds.select(test_idx)


def deduplicate_by_sbert(texts, sbert_model="all-MiniLM-L6-v2", threshold=0.9, batch_size=256):
    """Return indices to keep after greedy removal of near-duplicates.

    For every pair with cosine similarity >= threshold, the later row is dropped.
    Threshold of 0.9 means ~90% semantic similarity — catches paraphrases while
    keeping legitimately similar but distinct patient messages.
    """
    import numpy as np

    model = SentenceTransformer(sbert_model)
    print("  Encoding texts for dedup ...")
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True)

    print("  Computing pairwise similarities ...")
    sim_matrix = cosine_similarity(embeddings)
    np.fill_diagonal(sim_matrix, 0.0)

    # Greedy dedup: walk the upper triangle — deterministic and order-dependent.
    # Earlier rows always win ties, so dataset ordering affects which duplicates survive.
    removed = set()
    n = len(texts)
    for i in range(n):
        if i in removed:          # already marked as a duplicate of an earlier row
            continue
        for j in range(i + 1, n):
            if j in removed:      # already marked by a previous i
                continue
            if sim_matrix[i, j] >= threshold:
                removed.add(j)    # drop j, keep i

    keep = sorted(set(range(n)) - removed)
    print(f"  Removed {len(removed)} near-duplicates (threshold={threshold}), keeping {len(keep)}/{n}")
    return keep


def check_max_cross_split_similarity(train_texts, dev_texts, test_texts, sbert_model="all-MiniLM-L6-v2", threshold=0.9, batch_size=256):
    """Assert that the max cosine similarity between any cross-split text pair < threshold.

    This is a data leakage check — unlike dedup (which removes duplicates within the full
    dataset), this verifies no near-duplicate slipped across train/dev/test boundaries.
    """
    model = SentenceTransformer(sbert_model)
    print("  Encoding splits ...")
    emb_train = model.encode(train_texts, batch_size=batch_size, show_progress_bar=True)
    emb_dev = model.encode(dev_texts, batch_size=batch_size, show_progress_bar=True)
    emb_test = model.encode(test_texts, batch_size=batch_size, show_progress_bar=True)

    pairs = [
        ("train/dev", emb_train, emb_dev),
        ("train/test", emb_train, emb_test),
        ("dev/test", emb_dev, emb_test),
    ]
    for name, emb_a, emb_b in pairs:
        max_sim = float(cosine_similarity(emb_a, emb_b).max())
        print(f"  {name} max cosine similarity: {max_sim:.4f}")
        assert max_sim < threshold, (
            f"{name} max similarity {max_sim:.4f} >= {threshold} — possible near-duplicate leak"
        )
    print(f"  [PASS] All cross-split max similarities < {threshold}")


def main():
    parser = argparse.ArgumentParser(description="Split a HuggingFace dataset into train/dev/test and save/push")
    parser.add_argument("--source_dataset", required=True, help="HuggingFace dataset ID or local path")
    parser.add_argument("--source_split", default="train", help="Split to load (only used for Hub datasets)")
    parser.add_argument("--message_col", default="patient_message", help="Column name for the patient message text")
    parser.add_argument("--push_to_hub", default=None, help="HuggingFace repo ID to push the split dataset")
    parser.add_argument("--output_path", default=None, help="Local directory to save the split DatasetDict")
    parser.add_argument("--test_size", type=float, default=0.2, help="Fraction held out for dev+test combined")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    parser.add_argument("--sbert_model", default="all-MiniLM-L6-v2", help="SentenceTransformer model name or path for dedup/similarity checks")
    parser.add_argument("--multiclass_output", default="data/processed/multiclass", help="Local directory to save the multi-class SFT dataset")
    parser.add_argument("--multiclass_hub_id", default=None, help="HuggingFace repo ID to push the message-only multi-class SFT dataset")
    parser.add_argument("--multiclass_ehr_output", default="data/processed/multiclass-ehr", help="Local directory to save the EHR+message multi-class SFT dataset")
    parser.add_argument("--multiclass_ehr_hub_id", default=None, help="HuggingFace repo ID to push the EHR+message multi-class SFT dataset")
    parser.add_argument("--multiclass_ehr_summary_output", default="data/processed/multiclass-ehr-summary", help="Local directory to save the EHR-summary+message multi-class SFT dataset")
    parser.add_argument("--multiclass_ehr_summary_hub_id", default=None, help="HuggingFace repo ID to push the EHR-summary+message multi-class SFT dataset")
    parser.add_argument("--ehr_col", default=None, help="Column name for EHR data. When set, also builds EHR+message multiclass variant")
    parser.add_argument("--ehr_summary_col", default=None, help="Column name for LLM-summarized EHR. When set, also builds EHR-summary+message multiclass variant")
    parser.add_argument("--inbox_output", default=None, help="Local directory to save the message-only rerank test-inbox (30 messages, 5 per level)")
    parser.add_argument("--inbox_hub_id", default=None, help="HuggingFace repo ID to push the message-only rerank test-inbox")
    parser.add_argument("--inbox_ehr_output", default=None, help="Local directory to save the EHR+message rerank test-inbox. Requires --ehr_col")
    parser.add_argument("--inbox_ehr_hub_id", default=None, help="HuggingFace repo ID to push the EHR+message rerank test-inbox. Requires --ehr_col")
    parser.add_argument("--inbox_seed", type=int, default=42, help="Random seed for per-level sampling of the rerank test-inbox")
    parser.add_argument("--inbox_id_col", default=None, help="Optional column from the source dataset to carry into the inbox's `id` field")
    parser.add_argument("--inbox_response_col", default=None, help="Optional column holding the expert response/comment that produced the triage label; carried into the inbox's `response` field for auditing")
    parser.add_argument("--patient_id_col", default=None, help="Optional column identifying the patient. When set, splits are patient-disjoint (stratified by each patient's majority triage level) instead of message-level. Use when patients have multiple messages to prevent EHR/patient leakage across splits.")
    args = parser.parse_args()

    if not args.push_to_hub and not args.output_path:
        parser.error("At least one of --push_to_hub or --output_path is required")

    if (args.push_to_hub or args.inbox_hub_id or args.inbox_ehr_hub_id
            or args.multiclass_hub_id or args.multiclass_ehr_hub_id or args.multiclass_ehr_summary_hub_id):
        assert "HF_TOKEN" in os.environ, "HF_TOKEN environment variable must be set to push to Hub"

    ds = load_hf_dataset(args.source_dataset, split=args.source_split)
    print(f"Loaded {len(ds)} examples from {args.source_dataset}")

    print("\nStep 1: Removing near-duplicate texts (SBERT) ...")
    keep_indices = deduplicate_by_sbert(ds[args.message_col], sbert_model=args.sbert_model, threshold=0.9)
    ds = ds.select(keep_indices)

    ds = ds.map(lambda row: {"triage_level_int": parse_level(row["triage_level"])})
    print(f"Triage level distribution: {sorted(Counter(ds['triage_level_int']).items())}")

    if args.patient_id_col:
        if args.patient_id_col not in ds.column_names:
            raise ValueError(f"--patient_id_col {args.patient_id_col!r} not in dataset columns: {ds.column_names}")
        n_patients = len(set(ds[args.patient_id_col]))
        print(f"Patient-grouped split on column {args.patient_id_col!r} ({n_patients} unique patients)")
        train_ds, dev_ds, test_ds = split_by_patient(
            ds,
            patient_id_col=args.patient_id_col,
            level_col="triage_level_int",
            test_size=args.test_size,
            seed=args.seed,
        )
        
    else:
        # Temporarily cast to ClassLabel so HF's train_test_split can stratify by it.
        # This ensures each split has a similar triage level distribution.
        level_names = sorted(set(ds["triage_level_int"]))
        ds = ds.cast_column("triage_level_int", datasets.ClassLabel(names=[str(l) for l in level_names]))

        stratify_col = "triage_level_int"
        split_ds = ds.train_test_split(test_size=args.test_size, seed=args.seed, stratify_by_column=stratify_col)
        train_ds = split_ds["train"]
        dev_test_ds = split_ds["test"]

        dev_test_split = dev_test_ds.train_test_split(test_size=0.5, seed=args.seed, stratify_by_column=stratify_col)
        dev_ds = dev_test_split["train"]
        test_ds = dev_test_split["test"]

        # Cast back from ClassLabel to plain int — ClassLabel was only needed for stratification.
        int_type = datasets.Value("int32")
        train_ds = train_ds.cast_column("triage_level_int", int_type)
        dev_ds = dev_ds.cast_column("triage_level_int", int_type)
        test_ds = test_ds.cast_column("triage_level_int", int_type)

    print(f"Split sizes — train: {len(train_ds)}, dev: {len(dev_ds)}, test: {len(test_ds)}")
    if args.patient_id_col:
        print(
            f"Patient counts — train: {len(set(train_ds[args.patient_id_col]))}, "
            f"dev: {len(set(dev_ds[args.patient_id_col]))}, "
            f"test: {len(set(test_ds[args.patient_id_col]))}"
        )

    train_texts = train_ds[args.message_col]
    dev_texts = dev_ds[args.message_col]
    test_texts = test_ds[args.message_col]

    print("\nRunning overlap checks ...")
    check_no_exact_overlap(train_texts, dev_texts, test_texts)
    if args.patient_id_col:
        check_no_patient_overlap(
            train_ds[args.patient_id_col], dev_ds[args.patient_id_col], test_ds[args.patient_id_col]
        )
    check_max_cross_split_similarity(train_texts, dev_texts, test_texts, sbert_model=args.sbert_model, threshold=0.9)

    dd = datasets.DatasetDict({
        "train": train_ds,
        "dev": dev_ds,
        "test": test_ds,
    })

    print("\nLabel distribution per split:")
    for name, split in dd.items():
        dist = sorted(Counter(split["triage_level_int"]).items())
        print(f"  {name}: {dict(dist)}")

    if args.output_path:
        out = Path(args.output_path)
        out.mkdir(parents=True, exist_ok=True)
        dd.save_to_disk(str(out))
        print(f"\nSaved to disk: {out}")

    if args.push_to_hub:
        print(f"\nPushing to {args.push_to_hub} ...")
        dd.push_to_hub(args.push_to_hub, private=True, token=os.environ["HF_TOKEN"])

    # Build multiclass SFT datasets — direct triage level classification (Level 1-6),
    # separate from the pairwise SFT/reward datasets built downstream in 3_build_training_data.py.
    # When --ehr_col is set, builds both message-only and EHR+message variants for ablation.
    if args.multiclass_output:
        print("\nBuilding multi-class SFT dataset (message-only) ...")
        mc_splits = {}
        for split_name, split_ds in dd.items():
            mc_splits[split_name] = build_multiclass_sft(split_ds, args.message_col)
            print(f"  {split_name}: {len(mc_splits[split_name])} samples")
        mc_dd = datasets.DatasetDict(mc_splits)
        mc_out = Path(args.multiclass_output)
        mc_out.mkdir(parents=True, exist_ok=True)
        mc_dd.save_to_disk(str(mc_out))
        print(f"Saved multi-class SFT dataset to {mc_out}")
        if args.multiclass_hub_id:
            mc_dd.push_to_hub(args.multiclass_hub_id, private=True, token=os.environ["HF_TOKEN"])
            print(f"Pushed multi-class SFT dataset to {args.multiclass_hub_id}")

        if args.ehr_col:
            print("\nBuilding multi-class SFT dataset (EHR+message) ...")
            mc_ehr_splits = {}
            for split_name, split_ds in dd.items():
                mc_ehr_splits[split_name] = build_multiclass_sft(split_ds, args.message_col, ehr_col=args.ehr_col)
                print(f"  {split_name}: {len(mc_ehr_splits[split_name])} samples")
            mc_ehr_dd = datasets.DatasetDict(mc_ehr_splits)
            mc_ehr_out = Path(args.multiclass_ehr_output)
            mc_ehr_out.mkdir(parents=True, exist_ok=True)
            mc_ehr_dd.save_to_disk(str(mc_ehr_out))
            print(f"Saved multi-class SFT (EHR+message) dataset to {mc_ehr_out}")
            if args.multiclass_ehr_hub_id:
                mc_ehr_dd.push_to_hub(args.multiclass_ehr_hub_id, private=True, token=os.environ["HF_TOKEN"])
                print(f"Pushed multi-class SFT (EHR+message) dataset to {args.multiclass_ehr_hub_id}")

        if args.ehr_summary_col:
            print("\nBuilding multi-class SFT dataset (EHR-summary+message) ...")
            mc_summary_splits = {}
            for split_name, split_ds in dd.items():
                mc_summary_splits[split_name] = build_multiclass_sft(split_ds, args.message_col, ehr_col=args.ehr_summary_col)
                print(f"  {split_name}: {len(mc_summary_splits[split_name])} samples")
            mc_summary_dd = datasets.DatasetDict(mc_summary_splits)
            mc_summary_out = Path(args.multiclass_ehr_summary_output)
            mc_summary_out.mkdir(parents=True, exist_ok=True)
            mc_summary_dd.save_to_disk(str(mc_summary_out))
            print(f"Saved multi-class SFT (EHR-summary+message) dataset to {mc_summary_out}")
            if args.multiclass_ehr_summary_hub_id:
                mc_summary_dd.push_to_hub(args.multiclass_ehr_summary_hub_id, private=True, token=os.environ["HF_TOKEN"])
                print(f"Pushed multi-class SFT (EHR-summary+message) dataset to {args.multiclass_ehr_summary_hub_id}")

    # Build rerank test-inboxes (30 messages, 5 per level 1-6) from the test split.
    # Consumed by src/inference/rerank/run_rerank_inference.py via load_sorting_input_data,
    # which requires `text` and `label` columns. `label = 7 - level` so Level 1 is the
    # most relevant (highest-urgency) and Level 6 the least.
    inbox_jobs = []
    if args.inbox_output or args.inbox_hub_id:
        inbox_jobs.append(("message-only", None, args.inbox_output, args.inbox_hub_id))
    if args.inbox_ehr_output or args.inbox_ehr_hub_id:
        if not args.ehr_col:
            parser.error("--inbox_ehr_output / --inbox_ehr_hub_id require --ehr_col")
        inbox_jobs.append(("ehr", args.ehr_col, args.inbox_ehr_output, args.inbox_ehr_hub_id))

    for variant, ehr_col, local_out, hub_id in inbox_jobs:
        print(f"\nBuilding rerank test-inbox ({variant}) ...")
        inbox_ds = build_test_inbox(
            test_ds,
            message_col=args.message_col,
            ehr_col=ehr_col,
            id_col=args.inbox_id_col,
            level_col="triage_level_int",
            response_col=args.inbox_response_col,
            per_level=5,
            seed=args.inbox_seed,
        )
        print(f"  Inbox size: {len(inbox_ds)} | level distribution: {sorted(Counter(inbox_ds['level']).items())}")
        inbox_dd = datasets.DatasetDict({"test_inbox": inbox_ds})
        if local_out:
            out = Path(local_out)
            out.mkdir(parents=True, exist_ok=True)
            inbox_dd.save_to_disk(str(out))
            print(f"  Saved inbox ({variant}) to {out}")
        if hub_id:
            inbox_dd.push_to_hub(hub_id, private=True, token=os.environ["HF_TOKEN"])
            print(f"  Pushed inbox ({variant}) to {hub_id}")

    print("Done.")


if __name__ == "__main__":
    main()
