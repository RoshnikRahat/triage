"""Build RM/SFT training data + test pairs from synth pairwise-annotated inboxes.

Pipeline:
  1. Rank each inbox by win rate (source is nC2 pairwise comparisons of ~30 unique
     patients per inbox; rank_inbox_by_win_rate collapses the pairs back into the
     30 unique patients with their win-rate-derived urgency level).
  2. Build triplets + test pairs.
  3. Emit RM / SFT / test-pair outputs (raw EHR by default, message-only with --no_ehr).

### EXAMPLE USAGE ###

  python -m src.data_preparation.data_generation.synth.prep_synth_data \
      --push_reward "persist-lab/synth-reward-train" \
      --push_sft "persist-lab/synth-sft-train" \
      --push_test "persist-lab/synth-test-pairs" \
      --push_multiclass_ehr "persist-lab/synth-multiclass" \
      --k 1 --max_usage 30

"""

import random
from collections import Counter
from itertools import combinations
from pathlib import Path
from datasets import Dataset, DatasetDict
import datasets

from data_preparation.data_generation.data_gen_utils import (
    build_samples, build_test_inbox_from_ranked, difficulty, format_ehr_message,
)
from data_preparation.data_generation.multiclass_sft_utils import build_multiclass_sft


def build_input_text(x, ehr_col, message_col):
    return f"# Patient Context: {x[ehr_col]}\n# Message: {x[message_col]}"


def rank_inbox_by_win_rate(inbox: Dataset) -> Dataset:
    """Compute per-text win rates from pairwise comparisons and return sorted Dataset.

    Collapses the nC2 pairwise-comparison source into one row per unique
    patient (typically 30 per inbox), ordered by win rate with urgency levels
    1-6 assigned in 5-patient bands.
    """
    wins = {}
    appearances = {}

    for row in inbox:
        text1 = row["TEXT-1"]
        text2 = row["TEXT-2"]

        for key, idx in [(text1, "1"), (text2, "2")]:
            if key not in appearances:
                appearances[key] = {"msg": row[f"MSG #{idx}"], "ehr": row[f"EHR #{idx}"]}
                wins[key] = 0

        if row["Label"] == "Patient #1":
            wins[text1] += 1
        elif row["Label"] == "Patient #2":
            wins[text2] += 1
        else:
            raise ValueError(f"Invalid label: {row['Label']}")

    assert len(appearances) == 30, f"Expected 30 unique texts, got {len(appearances)}"

    records = []
    for i, (text, meta) in enumerate(
        sorted(appearances.items(), key=lambda x: wins[x[0]], reverse=True)
    ):
        records.append({
            "message": meta["msg"],
            "ehr": meta["ehr"],
            "text": text,
            "win_rate": wins[text],
            "rank": i,
            "level": i // 5 + 1,
        })

    return Dataset.from_list(records)


def stratified_train_dev_split(ranked_inbox: Dataset, train_per_level: int = 4, seed: int = 42):
    """Split ranked inbox into train/dev with stratification by level.

    Ensures disjoint messages and all 6 levels represented in both splits.
    """
    rng = random.Random(seed)
    train_items, dev_items = [], []

    for level in range(1, 7):
        level_items = [ranked_inbox[i] for i in range(len(ranked_inbox))
                       if ranked_inbox[i]["level"] == level]
        rng.shuffle(level_items)
        train_items.extend(level_items[:train_per_level])
        dev_items.extend(level_items[train_per_level:])

    train_items.sort(key=lambda x: x["rank"])
    dev_items.sort(key=lambda x: x["rank"])
    return Dataset.from_list(train_items), Dataset.from_list(dev_items)


def build_triplets(
    items: Dataset,
    k: int = 1,
    max_usage: int = 30,
    seed: int = 42,
) -> Dataset:
    """Build triplets from items with pre-assigned ranks and levels.

    k-distance is based on original rank (position in full 30-message ranking),
    so semantic urgency distance is preserved even in subsets.
    """
    n = len(items)
    ranks = [items[i]["rank"] for i in range(n)]

    candidates = []
    for i, j, m in combinations(range(n), 3):
        assert i < j < m, f"combinations should yield ascending indices, got ({i}, {j}, {m})"
        assert ranks[i] < ranks[j] < ranks[m], (
            f"items must be pre-sorted by rank ascending; got ranks "
            f"({ranks[i]}, {ranks[j]}, {ranks[m]}) at positions ({i}, {j}, {m})"
        )
        if (ranks[j] - ranks[i]) >= k and (ranks[m] - ranks[j]) >= k:
            candidates.append((i, j, m))

    rng = random.Random(seed)
    rng.shuffle(candidates)

    usage = Counter()
    selected = []
    for tri in candidates:
        if all(usage[idx] < max_usage for idx in tri):
            selected.append(tri)
            for idx in tri:
                usage[idx] += 1

    records = []
    for i, j, m in selected:
        most, mid, least = items[i], items[j], items[m]
        records.append({
            "more_urgent": most["message"],
            "more_urgent_ehr": most["ehr"],
            "more_urgent_level": most["level"],
            "more_urgent_rank": most["rank"],
            "anchor": mid["message"],
            "anchor_ehr": mid["ehr"],
            "anchor_level": mid["level"],
            "anchor_rank": mid["rank"],
            "less_urgent": least["message"],
            "less_urgent_ehr": least["ehr"],
            "less_urgent_level": least["level"],
            "less_urgent_rank": least["rank"],
            "ranking_matches_levels": True,
        })

    rng.shuffle(records)
    print(f"Generated {len(selected)} triplets from {len(candidates)} valid candidates "
          f"(k={k}, max_usage={max_usage}, n_items={n})")
    if usage:
        vals = sorted(usage.values())
        print(f"Per-sample usage: min={vals[0]}, max={vals[-1]}, median={vals[len(vals)//2]}")
    return Dataset.from_list(records)


def _build_samples_with_rank_levels(triplets: Dataset, use_ehr: bool):
    """Synth-local wrapper around the shared `build_samples`.

    The shared util asserts strict `more_urgent_level < anchor_level <
    less_urgent_level`, which is correct for Reddit where level is the
    only urgency signal. In synth, level is a coarse 5-patient bucket over
    the human-annotated rank — adjacent ranks within a bucket share a level
    and trip the strict assertion. Rank itself, however, is the
    ground-truth ordering and IS strictly increasing within every triplet
    (combinations(range(n), 3) over a rank-sorted list).

    Swap the level fields for ranks in a temporary copy so the assertion
    passes without touching the shared util. `build_samples` only reads
    these fields for the assertion — the emitted RM/SFT samples don't carry
    level info — so the swap is safe.
    """
    swapped = triplets.map(lambda r: {
        **r,
        "more_urgent_level": r["more_urgent_rank"],
        "anchor_level": r["anchor_rank"],
        "less_urgent_level": r["less_urgent_rank"],
    })
    return build_samples(swapped, use_ehr=use_ehr, ehr_col_suffix="ehr")


def _synth_difficulty(level_a: int, level_b: int) -> str:
    """Difficulty bucketing tolerant of level ties.

    Synth's bucketed level is 5-patients-wide, so two distinct patients can
    share a level. The shared `difficulty()` raises on ties; here we map a
    tie to "hard" since same-bucket = closest distinguishable urgency.
    """
    if level_a == level_b:
        return "hard"
    return difficulty(level_a, level_b)


def build_filtered_pairs_synth(triplet_ds: Dataset) -> Dataset:
    """Flat audit dataset of every distinct pair that landed in the synth SFT/reward outputs.

    Each triplet expands into 3 downstream pairs:
      (more_urgent vs anchor), (anchor vs less_urgent), (more_urgent vs less_urgent).
    A given (a, b) patient pair appears in every triplet containing both a and
    b regardless of the third member, so naive expansion duplicates pairs.
    Track seen pairs by message text in-loop and skip the add — the audit then
    shows each unique pair once.
    """
    role_pairings = (
        ("more_urgent", "anchor"),
        ("anchor", "less_urgent"),
        ("more_urgent", "less_urgent"),
    )

    seen = set()
    n_skipped = 0
    rows = []
    for row in triplet_ds:
        for mu_role, lu_role in role_pairings:
            mu_msg = row[mu_role]
            lu_msg = row[lu_role]
            key = (mu_msg, lu_msg)
            if key in seen:
                n_skipped += 1
                continue
            seen.add(key)
            mu_lvl = row[f"{mu_role}_level"]
            lu_lvl = row[f"{lu_role}_level"]
            rows.append({
                "more_urgent_message": mu_msg,
                "more_urgent_ehr": row[f"{mu_role}_ehr"],
                "more_urgent_level": mu_lvl,
                "less_urgent_message": lu_msg,
                "less_urgent_ehr": row[f"{lu_role}_ehr"],
                "less_urgent_level": lu_lvl,
                "difficulty": _synth_difficulty(mu_lvl, lu_lvl),
            })
    if n_skipped:
        print(f"build_filtered_pairs_synth: skipped {n_skipped} duplicate pairs "
              f"(kept {len(rows)})")
    return Dataset.from_list(rows)


def build_test_pairs_from_pairwise(inbox: Dataset, ranked_inbox: Dataset, use_ehr: bool = True) -> Dataset:
    """Build chosen/rejected test pairs from ground-truth pairwise labels.

    Levels (derived from win-rate ranking) are used to assign difficulty.
    """
    text_to_meta = {ranked_inbox[i]["text"]: {"level": ranked_inbox[i]["level"],
                                               "rank": ranked_inbox[i]["rank"],
                                               "message": ranked_inbox[i]["message"],
                                               "ehr": ranked_inbox[i]["ehr"]}
                    for i in range(len(ranked_inbox))}
    pairs = []
    for row in inbox:
        text1 = row["TEXT-1"]
        text2 = row["TEXT-2"]
        if row["Label"] == "Patient #1":
            chosen_key, rejected_key = text1, text2
        elif row["Label"] == "Patient #2":
            chosen_key, rejected_key = text2, text1
        else:
            raise ValueError(f"Invalid label: {row['Label']}")

        chosen_meta = text_to_meta[chosen_key]
        rejected_meta = text_to_meta[rejected_key]

        if use_ehr:
            chosen = format_ehr_message(chosen_meta["ehr"], chosen_meta["message"])
            rejected = format_ehr_message(rejected_meta["ehr"], rejected_meta["message"])
        else:
            chosen = chosen_meta["message"]
            rejected = rejected_meta["message"]

        pairs.append({
            "chosen": chosen,
            "rejected": rejected,
            "chosen_level": chosen_meta["level"],
            "rejected_level": rejected_meta["level"],
            "difficulty": _synth_difficulty(chosen_meta["level"], rejected_meta["level"]),
            "chosen_id": str(chosen_meta["rank"]),
            "rejected_id": str(rejected_meta["rank"]),
        })

    print(f"Built {len(pairs)} test pairs from ground-truth pairwise labels")
    return Dataset.from_list(pairs)


def build_training_dataset(
    ranked_train: Dataset,
    ranked_test: Dataset,
    test_inbox: Dataset,
    k: int = 1,
    max_usage: int = 30,
    train_per_level: int = 4,
    seed: int = 42,
    use_ehr: bool = True,
):
    """Build RM/SFT train/dev + test pairs from pre-ranked inboxes.

    - ``ranked_train`` (the training inbox, ranked by win rate) → stratified
      split → triplets → ``build_samples`` → RM + SFT (train/dev, disjoint
      messages).
    - ``ranked_test`` (the test inbox, ranked by win rate) + ``test_inbox``
      (raw nC2 pairwise rows with labels) → ``build_test_pairs_from_pairwise``
      → test pairs.

    Returns:
        (reward_dd, sft_dd, test_pairs, filtered_pairs_dd). ``filtered_pairs_dd``
        is a flat audit view of every (more_urgent, less_urgent) pair derived
        from the training triplets.
    """
    random.seed(seed)

    train_items, dev_items = stratified_train_dev_split(ranked_train, train_per_level, seed)
    print(f"Split train inbox: {len(train_items)} train, {len(dev_items)} dev")

    reward_splits = {}
    sft_splits = {}
    filtered_pairs_splits = {}

    for split_name, items in [("train", train_items), ("dev", dev_items)]:
        print(f"\n--- {split_name} ---")
        triplets = build_triplets(items, k=k, max_usage=max_usage, seed=seed)

        reward_ds, sft_ds = _build_samples_with_rank_levels(triplets, use_ehr=use_ehr)
        print(f"[{split_name}] Built {len(reward_ds)} reward samples and {len(sft_ds)} SFT samples")
        reward_splits[split_name] = reward_ds
        sft_splits[split_name] = sft_ds

        filtered_pairs_splits[split_name] = build_filtered_pairs_synth(triplets)
        print(f"[{split_name}] Built {len(filtered_pairs_splits[split_name])} filtered pair rows")

    print("\n--- Test (ground-truth pairs from test inbox) ---")
    test_pairs = build_test_pairs_from_pairwise(test_inbox, ranked_test, use_ehr=use_ehr)

    return DatasetDict(reward_splits), DatasetDict(sft_splits), test_pairs, DatasetDict(filtered_pairs_splits)


if __name__ == "__main__":
    import argparse
    import os
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser(description="Build RM/SFT training data + test pairs from synth pairwise-annotated inboxes")
    parser.add_argument("--dataset", default="PortalPal-AI/PMP-Synth-AllPairs-Annotated", help="HuggingFace dataset ID")
    parser.add_argument("--push_reward", required=True, help="HuggingFace repo ID to push reward DatasetDict")
    parser.add_argument("--push_sft", required=True, help="HuggingFace repo ID to push SFT DatasetDict")
    parser.add_argument("--push_test", required=True, help="HuggingFace repo ID to push test pairs dataset")
    parser.add_argument("--push_ranked", default="persist-lab/synth-ranked-inboxes", help="HuggingFace repo ID for the ranked-inbox intermediate (train / test splits). Empty string to skip; also gates the filtered-pairs audit push.")
    parser.add_argument("--push_multiclass_ehr", default="persist-lab/synth-multiclass", help="HuggingFace repo ID for the EHR+message multi-class SFT DatasetDict (train/dev from the train inbox, test from the test inbox). Empty string to skip.")
    parser.add_argument("--push_multiclass_message_only", default="persist-lab/synth-multiclass-message-only", help="HuggingFace repo ID for the message-only multi-class SFT DatasetDict. Empty string to skip.")
    parser.add_argument("--push_inbox_ehr", default="persist-lab/synth-test-inbox-ehr", help="HuggingFace repo ID for the raw-EHR rerank test-inbox (30 rows, 5 per level, built from the test inbox). Skipped when --no_ehr or when empty.")
    parser.add_argument("--inbox_ehr_output", default="data/synth_test_inbox_ehr_v1", help="Local directory to save the raw-EHR rerank test-inbox. Skipped when --no_ehr or when empty.")
    parser.add_argument("--k", type=int, default=1, help="Minimum rank distance between triplet members")
    parser.add_argument("--max_usage", type=int, default=30, help="Max triplets any single sample can appear in")
    parser.add_argument("--train_per_level", type=int, default=4, help="Messages per urgency level in train split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no_ehr", action="store_true", help="Use message-only text (no EHR).")
    args = parser.parse_args()

    assert "HF_TOKEN" in os.environ, "HF_TOKEN environment variable must be set to push to Hub"

    ds = datasets.load_dataset(args.dataset)
    ds = ds.map(lambda x: {'TEXT-1': build_input_text(x, 'EHR #1', 'MSG #1'), 'TEXT-2': build_input_text(x, 'EHR #2', 'MSG #2')})

    # INBOX_B is the source of training data; INBOX_A is held out for evaluation.
    train_inbox = ds["INBOX_B"]
    test_inbox = ds["INBOX_A"]

    # ── Phase 1: Rank both inboxes by win rate ─────────────────────────────
    print("\n=== Phase 1: Ranking inboxes by win rate ===")
    ranked_train = rank_inbox_by_win_rate(train_inbox)
    ranked_test = rank_inbox_by_win_rate(test_inbox)
    print(f"train: {len(ranked_train)} unique patients | test: {len(ranked_test)} unique patients")

    # ── Phase 2: Multi-class SFT (uses raw `level` from ranking — no LLM needed) ──
    if args.push_multiclass_ehr or args.push_multiclass_message_only:
        print("\n=== Phase 2: Building multi-class SFT datasets ===")
        mc_train, mc_dev = stratified_train_dev_split(ranked_train, args.train_per_level, args.seed)
        for ehr_col, repo in [
            ("ehr", args.push_multiclass_ehr),
            (None, args.push_multiclass_message_only),
        ]:
            if not repo:
                continue
            variant = "EHR+message" if ehr_col else "message-only"
            mc_dd = DatasetDict({
                "train": build_multiclass_sft(mc_train,    message_col="message", ehr_col=ehr_col, level_col="level"),
                "dev":   build_multiclass_sft(mc_dev,      message_col="message", ehr_col=ehr_col, level_col="level"),
                "test":  build_multiclass_sft(ranked_test, message_col="message", ehr_col=ehr_col, level_col="level"),
            })
            for split_name, split_ds in mc_dd.items():
                print(f"  [{variant}] {split_name}: {len(split_ds)} samples")
            mc_dd.push_to_hub(repo, private=True, token=os.environ["HF_TOKEN"])
            print(f"  Pushed multi-class ({variant}) to {repo}")

    if args.push_ranked:
        ranked_dds = DatasetDict({"train": ranked_train, "test": ranked_test})
        ranked_dds.push_to_hub(args.push_ranked, private=True)
        print(f"Pushed ranked inboxes to {args.push_ranked}")

    # ── Phase 3: Build training + testing datasets ─────────────────────────
    print("\n=== Phase 3: Building training + testing datasets ===")
    reward_dd, sft_dd, test_pairs, filtered_pairs_dd = build_training_dataset(
        ranked_train=ranked_train,
        ranked_test=ranked_test,
        test_inbox=test_inbox,
        k=args.k, max_usage=args.max_usage, train_per_level=args.train_per_level,
        seed=args.seed, use_ehr=not args.no_ehr,
    )

    for name, data, repo in [
        ("reward", reward_dd, args.push_reward),
        ("SFT", sft_dd, args.push_sft),
        ("test pairs", test_pairs, args.push_test),
    ]:
        data.push_to_hub(repo, private=True)
        print(f"Pushed {name} to {repo}")

    # Filtered-pairs audit dataset — flat view of every (more_urgent, less_urgent)
    # pair derived from the training triplets. Tied to --push_ranked: if you're
    # publishing the ranked-inbox intermediate, also publish the pair-level audit.
    if args.push_ranked:
        filtered_pairs_repo = f"{args.push_ranked}-filtered-pairs"
        filtered_pairs_dd.push_to_hub(filtered_pairs_repo, private=True)
        print(f"Pushed filtered pairs to {filtered_pairs_repo}")

    # Rerank test-inbox (30-row raw-EHR variant built from the test inbox).
    # Consumed by src/inference/rerank/run_rerank_inference.py via load_sorting_input_data.
    if not args.no_ehr and (args.push_inbox_ehr or args.inbox_ehr_output):
        inbox_ehr = build_test_inbox_from_ranked(ranked_test, ehr_col_key="ehr")
        print(f"\nBuilt rerank test-inbox: {len(inbox_ehr)} rows | "
              f"level distribution: {sorted(Counter(inbox_ehr['level']).items())}")
        inbox_dd = DatasetDict({"test_inbox": inbox_ehr})
        if args.inbox_ehr_output:
            out = Path(args.inbox_ehr_output)
            out.mkdir(parents=True, exist_ok=True)
            inbox_dd.save_to_disk(str(out))
            print(f"Saved rerank test-inbox to {out}")
        if args.push_inbox_ehr:
            inbox_dd.push_to_hub(args.push_inbox_ehr, private=True)
            print(f"Pushed rerank test-inbox to {args.push_inbox_ehr}")
