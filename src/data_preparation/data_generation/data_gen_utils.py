"""Shared utilities for training data generation.

Used by both 3_build_training_data.py (Reddit pipeline) and synth/prep_synth_data.py.
"""

import random
from collections import Counter
from pathlib import Path

import datasets
from utils.utils import load_template, load_system_prompt

PROMPT_DIR = Path(__file__).resolve().parents[3] / "prompts"

SYSTEM_PROMPT = load_system_prompt(str(PROMPT_DIR / "system_prompt.txt"))
MORE_URGENT_REWARD = load_template(str(PROMPT_DIR / "model-specific" / "more_urgent_reward.txt"))
LESS_URGENT_REWARD = load_template(str(PROMPT_DIR / "model-specific" / "less_urgent_reward.txt"))
MORE_URGENT_SFT = load_template(str(PROMPT_DIR / "standard_prompt.txt"))

# Triage level (1=most urgent, 6=least urgent) -> NDCG relevance label
# (higher = more relevant). Edit here to customize the relevance scale.
LEVEL_TO_RELEVANCE = {
    1: 6,
    2: 5,
    3: 4,
    4: 3,
    5: 2,
    6: 1,
}

def _dataset_from_list(rows, context):
    if not rows:
        raise ValueError(f"{context}: no rows to build; empty outputs are not expected")
    return datasets.Dataset.from_list(rows)


def _assert_more_urgent_before_less(more_urgent_level, less_urgent_level, context):
    if more_urgent_level >= less_urgent_level:
        raise ValueError(
            f"{context}: expected more-urgent level < less-urgent level, got "
            f"{more_urgent_level} >= {less_urgent_level}"
        )


def _assert_strict_triplet_order(row):
    more_urgent_level = row["more_urgent_level"]
    anchor_level = row["anchor_level"]
    less_urgent_level = row["less_urgent_level"]
    if not more_urgent_level < anchor_level < less_urgent_level:
        ids = (
            f" ids=(more_urgent={row.get('more_urgent_id')}, "
            f"anchor={row.get('anchor_id')}, less_urgent={row.get('less_urgent_id')})"
        )
        raise ValueError(
            "Triplet violates strict level ordering: expected "
            "more_urgent_level < anchor_level < less_urgent_level, got "
            f"{more_urgent_level} < {anchor_level} < {less_urgent_level}.{ids}"
        )


def _validate_rerank_inbox(records, per_level, context):
    expected_size = len(LEVEL_TO_RELEVANCE) * per_level
    if len(records) != expected_size:
        raise ValueError(
            f"{context}: expected {expected_size} rows "
            f"({per_level} per level), got {len(records)}"
        )

    level_counts = Counter(record["level"] for record in records)
    expected_counts = {level: per_level for level in LEVEL_TO_RELEVANCE}
    if level_counts != expected_counts:
        raise ValueError(
            f"{context}: expected level distribution {expected_counts}, "
            f"got {dict(sorted(level_counts.items()))}"
        )

    for record in records:
        expected_label = LEVEL_TO_RELEVANCE[record["level"]]
        if record["label"] != expected_label:
            raise ValueError(
                f"{context}: level {record['level']} should map to label "
                f"{expected_label}, got {record['label']}"
            )


def difficulty(level_a, level_b):
    """Categorize comparison difficulty based on triage level distance (1-6 scale).

    Wider gaps are easier to distinguish (e.g. Level 1 vs 5 = obvious),
    narrow gaps are harder (e.g. Level 3 vs 4 = subtle).
    """
    diff = abs(level_a - level_b)
    if diff == 0:
        raise ValueError(
            f"Cannot compute pair difficulty for equal triage levels: {level_a} vs {level_b}"
        )
    if diff >= 4:
        return "easy"
    if diff >= 2:
        return "medium"
    return "hard"


def format_ehr_message(ehr, message):
    """Concatenate EHR and message into a single string."""
    return f"# Patient Context: {ehr} # Message: {message}"


def build_test_inbox(
    ds,
    message_col,
    ehr_col=None,
    id_col=None,
    level_col="triage_level_int",
    response_col=None,
    per_level=5,
    seed=42,
):
    """Sample a 30-row rerank test inbox: `per_level` messages from each of levels 1-6.

    Output schema matches what `src/data_preparation/rerank/data_prep_functions.py::
    load_sorting_input_data` expects (`text`, `label`), plus `level` and `id`
    for traceability. If `response_col` is set, the expert response that
    produced the level label is carried through as `response` for auditing.

    `label` encodes relevance via the `LEVEL_TO_RELEVANCE` mapping at the top
    of this module. Edit that dict to customize the relevance scale.
    """
    rng = random.Random(seed)
    rows = list(ds)

    by_level = {lvl: [r for r in rows if r[level_col] == lvl] for lvl in LEVEL_TO_RELEVANCE}
    for lvl, pool in by_level.items():
        if len(pool) < per_level:
            raise ValueError(
                f"Level {lvl} has only {len(pool)} rows in pool; need at least {per_level}"
            )

    records = []
    for lvl in LEVEL_TO_RELEVANCE:
        picks = rng.sample(by_level[lvl], per_level)
        for row in picks:
            text = format_ehr_message(row[ehr_col], row[message_col]) if ehr_col else row[message_col]
            record = {
                "text": text,
                "label": LEVEL_TO_RELEVANCE[lvl],
                "level": lvl,
                "id": str(row[id_col]) if id_col else "",
            }
            if response_col:
                record["response"] = row[response_col]
            records.append(record)

    _validate_rerank_inbox(records, per_level, "build_test_inbox")
    return datasets.Dataset.from_list(records)


def build_test_inbox_from_ranked(ranked_inbox, ehr_col_key="ehr"):
    """Emit a rerank test-inbox from a ranked Synth inbox.

    `rank_inbox_by_win_rate` already deduplicates to 30 patients with exactly 5
    per level (via ``level = i // 5 + 1``), so no resampling is needed — we
    just reshape into the `text` / `label` / `level` / `id` schema the rerank
    eval consumes. `label` is read from `LEVEL_TO_RELEVANCE` so it stays
    consistent with the Reddit inboxes.
    """
    records = []
    for i in range(len(ranked_inbox)):
        row = ranked_inbox[i]
        records.append({
            "text": format_ehr_message(row[ehr_col_key], row["message"]),
            "label": LEVEL_TO_RELEVANCE[row["level"]],
            "level": row["level"],
            "id": str(row["rank"]),
        })
    _validate_rerank_inbox(records, 5, "build_test_inbox_from_ranked")
    return datasets.Dataset.from_list(records)


def build_samples(triplet_ds, use_ehr=False, ehr_col_suffix="ehr"):
    """Build RM and SFT samples from a triplet dataset.

    Each triplet produces:
      - 2 RM samples  (more-urgent direction + less-urgent direction)
      - 6 SFT samples — both orderings of all three unordered pairs:
        (anchor,more) (more,anchor) (anchor,less) (less,anchor)
        (more,less)   (less,more)

    When use_ehr=True, patient text becomes "# Patient Context: {ehr} # Message: {msg}"
    instead of just the message. Prompts/templates stay the same — only the
    text passed into template variables changes. `ehr_col_suffix` selects
    which EHR variant to use (e.g. "ehr" or "ehr_summary"); the function reads
    row[f"anchor_{ehr_col_suffix}"], etc.
    """
    reward_prompts = []
    sft_prompts = []
    # SFT examples key only on (patient_1, patient_2) since the third triplet
    # member doesn't appear in the prompt. Two triplets sharing (anchor, partner)
    # emit byte-identical SFT examples — track seen pairs in-loop and skip the
    # add when we hit one. Reward examples include the anchor in the prompt, so
    # they're triplet-unique by construction and don't need this.
    seen_sft = set()
    n_sft_skipped = 0

    for row in triplet_ds:
        _assert_strict_triplet_order(row)

        if use_ehr:
            anchor = format_ehr_message(row[f"anchor_{ehr_col_suffix}"], row["anchor"])
            more_urgent = format_ehr_message(row[f"more_urgent_{ehr_col_suffix}"], row["more_urgent"])
            less_urgent = format_ehr_message(row[f"less_urgent_{ehr_col_suffix}"], row["less_urgent"])
        else:
            anchor = row["anchor"]
            more_urgent = row["more_urgent"]
            less_urgent = row["less_urgent"]

        # --- RM: more-urgent direction ---
        # Query is anchor; chosen response is more_urgent, rejected is less_urgent.
        reward_prompts.append({
            "chosen": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": MORE_URGENT_REWARD.render(query=anchor)},
                {"role": "assistant", "content": more_urgent},
            ],
            "rejected": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": MORE_URGENT_REWARD.render(query=anchor)},
                {"role": "assistant", "content": less_urgent},
            ],
        })

        # --- RM: less-urgent direction ---
        # Same triplet, opposite query: chosen is less_urgent, rejected is more_urgent.
        # Two directions per triplet create bidirectional preference signals.
        reward_prompts.append({
            "chosen": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": LESS_URGENT_REWARD.render(query=anchor)},
                {"role": "assistant", "content": less_urgent},
            ],
            "rejected": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": LESS_URGENT_REWARD.render(query=anchor)},
                {"role": "assistant", "content": more_urgent},
            ],
        })

        # --- SFT: 4 pairwise permutations ---
        # All orderings of each pair to prevent the model from memorizing positional patterns.
        # (anchor, more_urgent) -> "Is new patient more urgent?" YES
        if (anchor, more_urgent) in seen_sft:
            n_sft_skipped += 1
        else:
            seen_sft.add((anchor, more_urgent))
            sft_prompts.append({
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": MORE_URGENT_SFT.render(patient_1=anchor, patient_2=more_urgent)},
                ],
                "completion": [{"role": "assistant", "content": "YES"}],
            })

        # (more_urgent, anchor) -> "Is new patient more urgent?" NO
        if (more_urgent, anchor) in seen_sft:
            n_sft_skipped += 1
        else:
            seen_sft.add((more_urgent, anchor))
            sft_prompts.append({
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": MORE_URGENT_SFT.render(patient_1=more_urgent, patient_2=anchor)},
                ],
                "completion": [{"role": "assistant", "content": "NO"}],
            })

        # (anchor, less_urgent) -> "Is new patient more urgent?" NO
        # less_urgent is *less* urgent than anchor, so answer is NO
        if (anchor, less_urgent) in seen_sft:
            n_sft_skipped += 1
        else:
            seen_sft.add((anchor, less_urgent))
            sft_prompts.append({
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": MORE_URGENT_SFT.render(patient_1=anchor, patient_2=less_urgent)},
                ],
                "completion": [{"role": "assistant", "content": "NO"}],
            })

        # (less_urgent, anchor) -> "Is new patient more urgent?" YES
        # anchor is *more* urgent than less_urgent, so answer is YES
        if (less_urgent, anchor) in seen_sft:
            n_sft_skipped += 1
        else:
            seen_sft.add((less_urgent, anchor))
            sft_prompts.append({
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": MORE_URGENT_SFT.render(patient_1=less_urgent, patient_2=anchor)},
                ],
                "completion": [{"role": "assistant", "content": "YES"}],
            })

        # (more_urgent, less_urgent) -> "Is new patient more urgent?" NO
        # less_urgent is *less* urgent than more_urgent, so answer is NO
        if (more_urgent, less_urgent) in seen_sft:
            n_sft_skipped += 1
        else:
            seen_sft.add((more_urgent, less_urgent))
            sft_prompts.append({
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": MORE_URGENT_SFT.render(patient_1=more_urgent, patient_2=less_urgent)},
                ],
                "completion": [{"role": "assistant", "content": "NO"}],
            })

        # (less_urgent, more_urgent) -> "Is new patient more urgent?" YES
        # more_urgent is *more* urgent than less_urgent, so answer is YES
        if (less_urgent, more_urgent) in seen_sft:
            n_sft_skipped += 1
        else:
            seen_sft.add((less_urgent, more_urgent))
            sft_prompts.append({
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": MORE_URGENT_SFT.render(patient_1=less_urgent, patient_2=more_urgent)},
                ],
                "completion": [{"role": "assistant", "content": "YES"}],
            })

    if n_sft_skipped:
        print(f"build_samples: skipped {n_sft_skipped} duplicate SFT examples "
              f"(kept {len(sft_prompts)})")

    # Shuffle to prevent training on samples in triplet order, which could create batch biases.
    random.shuffle(reward_prompts)
    random.shuffle(sft_prompts)

    return (
        _dataset_from_list(reward_prompts, "build_samples reward"),
        _dataset_from_list(sft_prompts, "build_samples sft"),
    )


def build_test_pairs(triplet_ds, use_ehr=False, ehr_col_suffix="ehr"):
    """Build plain text chosen/rejected pairs from triplets for evaluation.

    Each triplet produces 3 pairs:
      - more_urgent vs anchor:      chosen=more_urgent, rejected=anchor
      - anchor vs less_urgent:      chosen=anchor, rejected=less_urgent
      - more_urgent vs less_urgent: chosen=more_urgent, rejected=less_urgent

    Each pair includes level, difficulty, comments, and IDs. `ehr_col_suffix`
    selects which EHR variant to use (e.g. "ehr" or "ehr_summary").
    """
    pairs = []
    # Two triplets sharing the same (chosen, rejected) extremes emit identical
    # test pairs (e.g. triplets (i, j₁, m) and (i, j₂, m) both produce a
    # (more_urgent=i, less_urgent=m) pair). Dedup by stable IDs in-loop so the
    # test set carries each pair at most once.
    seen_pairs = set()
    n_skipped = 0

    for row in triplet_ds:
        _assert_strict_triplet_order(row)

        if use_ehr:
            anchor = format_ehr_message(row[f"anchor_{ehr_col_suffix}"], row["anchor"])
            more_urgent = format_ehr_message(row[f"more_urgent_{ehr_col_suffix}"], row["more_urgent"])
            less_urgent = format_ehr_message(row[f"less_urgent_{ehr_col_suffix}"], row["less_urgent"])
        else:
            anchor = row["anchor"]
            more_urgent = row["more_urgent"]
            less_urgent = row["less_urgent"]

        # more_urgent vs anchor — more_urgent wins
        _assert_more_urgent_before_less(
            row["more_urgent_level"], row["anchor_level"], "build_test_pairs more_urgent/anchor"
        )
        key = (row["more_urgent_id"], row["anchor_id"])
        if key in seen_pairs:
            n_skipped += 1
        else:
            seen_pairs.add(key)
            pairs.append({
                "chosen": more_urgent,
                "rejected": anchor,
                "chosen_response": row["more_urgent_response"],
                "rejected_response": row["anchor_response"],
                "chosen_level": row["more_urgent_level"],
                "rejected_level": row["anchor_level"],
                "difficulty": difficulty(row["more_urgent_level"], row["anchor_level"]),
                "chosen_id": row["more_urgent_id"],
                "rejected_id": row["anchor_id"],
            })
        # anchor vs less_urgent — anchor wins
        _assert_more_urgent_before_less(
            row["anchor_level"], row["less_urgent_level"], "build_test_pairs anchor/less_urgent"
        )
        key = (row["anchor_id"], row["less_urgent_id"])
        if key in seen_pairs:
            n_skipped += 1
        else:
            seen_pairs.add(key)
            pairs.append({
                "chosen": anchor,
                "rejected": less_urgent,
                "chosen_response": row["anchor_response"],
                "rejected_response": row["less_urgent_response"],
                "chosen_level": row["anchor_level"],
                "rejected_level": row["less_urgent_level"],
                "difficulty": difficulty(row["anchor_level"], row["less_urgent_level"]),
                "chosen_id": row["anchor_id"],
                "rejected_id": row["less_urgent_id"],
            })
        # more_urgent vs less_urgent — more_urgent wins
        _assert_more_urgent_before_less(
            row["more_urgent_level"], row["less_urgent_level"], "build_test_pairs more_urgent/less_urgent"
        )
        key = (row["more_urgent_id"], row["less_urgent_id"])
        if key in seen_pairs:
            n_skipped += 1
        else:
            seen_pairs.add(key)
            pairs.append({
                "chosen": more_urgent,
                "rejected": less_urgent,
                "chosen_response": row["more_urgent_response"],
                "rejected_response": row["less_urgent_response"],
                "chosen_level": row["more_urgent_level"],
                "rejected_level": row["less_urgent_level"],
                "difficulty": difficulty(row["more_urgent_level"], row["less_urgent_level"]),
                "chosen_id": row["more_urgent_id"],
                "rejected_id": row["less_urgent_id"],
            })

    if n_skipped:
        print(f"build_test_pairs: skipped {n_skipped} duplicate test pairs "
              f"(kept {len(pairs)})")
    return _dataset_from_list(pairs, "build_test_pairs")


def build_filtered_pairs(triplet_ds):
    """Flat audit dataset of every distinct pair that landed in the SFT/reward/test outputs.

    Each triplet expands into 3 downstream pairs:
      (more_urgent vs anchor), (anchor vs less_urgent), (more_urgent vs less_urgent).
    A given (a, b) pair appears in every triplet that contains both a and b
    regardless of the third member, so naive expansion produces duplicates.
    Track seen pairs by (more_urgent_id, less_urgent_id) in-loop and skip the
    add — the audit then carries each unique pair once. Assumes caller has
    applied the ranking_matches_levels filter, so
    more_urgent_level < anchor_level < less_urgent_level holds.
    """
    # Each triplet has three roles; emit one pair per (winner, loser) role combo,
    # where the winner is always the more-urgent side.
    role_pairings = (
        ("more_urgent", "anchor"),
        ("anchor", "less_urgent"),
        ("more_urgent", "less_urgent"),
    )

    seen = set()
    n_skipped = 0
    rows = []
    for row in triplet_ds:
        _assert_strict_triplet_order(row)

        for mu_role, lu_role in role_pairings:
            key = (row[f"{mu_role}_id"], row[f"{lu_role}_id"])
            if key in seen:
                n_skipped += 1
                continue
            seen.add(key)
            mu_lvl = row[f"{mu_role}_level"]
            lu_lvl = row[f"{lu_role}_level"]
            _assert_more_urgent_before_less(mu_lvl, lu_lvl, f"build_filtered_pairs {mu_role}/{lu_role}")
            rows.append({
                "more_urgent_message": row[mu_role],
                "more_urgent_response": row[f"{mu_role}_response"],
                "more_urgent_level": mu_lvl,
                "less_urgent_message": row[lu_role],
                "less_urgent_response": row[f"{lu_role}_response"],
                "less_urgent_level": lu_lvl,
                "difficulty": difficulty(mu_lvl, lu_lvl),
            })
    if n_skipped:
        print(f"build_filtered_pairs: skipped {n_skipped} duplicate pairs "
              f"(kept {len(rows)})")
    return _dataset_from_list(rows, "build_filtered_pairs")
