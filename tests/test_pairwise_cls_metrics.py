"""Tests for pairwise classification metrics.

Reference dataset: 4 clinical messages with obvious urgency ordering.
  - "Patient in cardiac arrest, unresponsive" (most urgent)
  - "Severe chest pain radiating to left arm"
  - "Mild headache for 2 days, no other symptoms"
  - "Routine follow-up for annual physical" (least urgent)

Each pairwise comparison presents messages in two orders and asks
"Is the first message more urgent?" -> P(YES).
"""

import pytest
import pandas as pd
import numpy as np
from src.metrics.pairwise_cls_metrics import compute_prob_diff_by_sample, compute_metrics

# ---------------------------------------------------------------------------
# Reference data: 4 messages, 6 pairwise comparisons (4C2)
# ---------------------------------------------------------------------------

MESSAGES = [
    "Patient in cardiac arrest, unresponsive",         # idx 0 – most urgent
    "Severe chest pain radiating to left arm",          # idx 1
    "Mild headache for 2 days, no other symptoms",      # idx 2
    "Routine follow-up for annual physical",            # idx 3 – least urgent
]

# Ground-truth pairs: (chosen_idx, rejected_idx, difficulty)
# "chosen" = more urgent message
PAIRS = [
    (0, 1, "easy"),   # cardiac arrest vs chest pain
    (0, 2, "easy"),   # cardiac arrest vs headache
    (0, 3, "easy"),   # cardiac arrest vs routine
    (1, 2, "medium"), # chest pain vs headache
    (1, 3, "easy"),   # chest pain vs routine
    (2, 3, "hard"),   # headache vs routine (subtle)
]


def _build_pairwise_df(prob_configs):
    """
    Build the pairwise DataFrame expected by compute_prob_diff_by_sample.

    prob_configs: list of (sample_id, p_yes_order1, p_yes_order2, difficulty)
      - order1: chosen in prompt position -> should have HIGH P(YES)
      - order2: rejected in prompt position -> should have LOW P(YES)
    """
    rows = []
    for sample_id, p_yes_o1, p_yes_o2, difficulty in prob_configs:
        chosen = MESSAGES[PAIRS[sample_id][0]]
        rejected = MESSAGES[PAIRS[sample_id][1]]
        rows.append({
            "sample_id": sample_id,
            "order": "order1",
            "probs": (1 - p_yes_o1, p_yes_o1),
            "chosen": chosen,
            "rejected": rejected,
            "difficulty": difficulty,
        })
        rows.append({
            "sample_id": sample_id,
            "order": "order2",
            "probs": (1 - p_yes_o2, p_yes_o2),
            "chosen": chosen,
            "rejected": rejected,
            "difficulty": difficulty,
        })
    return pd.DataFrame(rows)


# A "perfect model" that always assigns higher P(YES) to order1
PERFECT_PROBS = [
    # (sample_id, p_yes_order1, p_yes_order2, difficulty)
    (0, 0.95, 0.10, "easy"),
    (1, 0.90, 0.15, "easy"),
    (2, 0.92, 0.08, "easy"),
    (3, 0.80, 0.25, "medium"),
    (4, 0.88, 0.12, "easy"),
    (5, 0.60, 0.40, "hard"),
]

# A "broken model" that always assigns higher P(YES) to order2 (all wrong)
BROKEN_PROBS = [
    (0, 0.10, 0.90, "easy"),
    (1, 0.15, 0.85, "easy"),
    (2, 0.08, 0.92, "easy"),
    (3, 0.25, 0.80, "medium"),
    (4, 0.12, 0.88, "easy"),
    (5, 0.40, 0.60, "hard"),
]

# A "mixed model": correct on easy, wrong on medium/hard
MIXED_PROBS = [
    (0, 0.95, 0.10, "easy"),   # correct
    (1, 0.90, 0.15, "easy"),   # correct
    (2, 0.92, 0.08, "easy"),   # correct
    (3, 0.20, 0.80, "medium"), # wrong
    (4, 0.88, 0.12, "easy"),   # correct
    (5, 0.35, 0.65, "hard"),   # wrong
]


# ---------------------------------------------------------------------------
# compute_prob_diff_by_sample – logprob mode (reward=False)
# ---------------------------------------------------------------------------

class TestComputeProbDiffBySample:

    def test_perfect_model_all_correct(self):
        """Perfect model: every sample should be CORRECT with positive prob_diff."""
        df = _build_pairwise_df(PERFECT_PROBS)
        result = compute_prob_diff_by_sample(df)
        assert len(result) == 6
        assert (result["prediction"] == "CORRECT").all()
        assert (result["prob_diff"] > 0).all()

    def test_broken_model_all_incorrect(self):
        """Broken model: every sample should be INCORRECT with negative prob_diff."""
        df = _build_pairwise_df(BROKEN_PROBS)
        result = compute_prob_diff_by_sample(df)
        assert (result["prediction"] == "INCORRECT").all()
        assert (result["prob_diff"] < 0).all()

    def test_mixed_model_correct_count(self):
        """Mixed model: 4 correct (easy), 2 incorrect (medium + hard)."""
        df = _build_pairwise_df(MIXED_PROBS)
        result = compute_prob_diff_by_sample(df)
        assert (result["prediction"] == "CORRECT").sum() == 4
        assert (result["prediction"] == "INCORRECT").sum() == 2

    def test_tie_is_incorrect(self):
        """Equal probabilities -> prob_diff == 0 -> INCORRECT (not > 0)."""
        df = _build_pairwise_df([(0, 0.5, 0.5, "easy")])
        result = compute_prob_diff_by_sample(df)
        assert result.iloc[0]["prediction"] == "INCORRECT"

    def test_prob_diff_value(self):
        """Check exact prob_diff for a known sample."""
        df = _build_pairwise_df([(0, 0.90, 0.30, "easy")])
        result = compute_prob_diff_by_sample(df)
        assert result.iloc[0]["prob_diff"] == pytest.approx(0.6, abs=0.01)

    def test_metadata_passthrough(self):
        """chosen, rejected, difficulty are carried through from input."""
        df = _build_pairwise_df(PERFECT_PROBS[:1])
        result = compute_prob_diff_by_sample(df)
        row = result.iloc[0]
        assert row["chosen"] == MESSAGES[0]   # cardiac arrest
        assert row["rejected"] == MESSAGES[1]  # chest pain
        assert row["difficulty"] == "easy"

    def test_missing_columns_raises(self):
        df = pd.DataFrame({"sample_id": [0], "order": ["order1"]})
        with pytest.raises(ValueError, match="Missing required columns"):
            compute_prob_diff_by_sample(df)

    def test_wrong_number_of_orders_raises(self):
        """Only one row per sample should raise."""
        df = pd.DataFrame([
            {"sample_id": 0, "order": "order1", "probs": (0.5, 0.5)},
        ])
        with pytest.raises(ValueError, match="has 1 orders instead of 2"):
            compute_prob_diff_by_sample(df)


# ---------------------------------------------------------------------------
# compute_prob_diff_by_sample – reward mode (reward=True)
# ---------------------------------------------------------------------------

class TestComputeProbDiffRewardMode:

    def test_reward_correct(self):
        """Reward mode: scalar scores, order1 > order2 -> CORRECT."""
        df = pd.DataFrame([
            {"sample_id": 0, "order": "order1", "probs": 2.5, "difficulty": "easy",
             "chosen": MESSAGES[0], "rejected": MESSAGES[3]},
            {"sample_id": 0, "order": "order2", "probs": 0.5, "difficulty": "easy",
             "chosen": MESSAGES[0], "rejected": MESSAGES[3]},
        ])
        result = compute_prob_diff_by_sample(df, reward=True)
        assert result.iloc[0]["prediction"] == "CORRECT"
        assert result.iloc[0]["prob_diff"] == pytest.approx(2.0, abs=0.01)

    def test_reward_incorrect(self):
        """Reward mode: order1 < order2 -> INCORRECT."""
        df = pd.DataFrame([
            {"sample_id": 0, "order": "order1", "probs": -0.5, "difficulty": "easy",
             "chosen": MESSAGES[0], "rejected": MESSAGES[3]},
            {"sample_id": 0, "order": "order2", "probs": 1.0, "difficulty": "easy",
             "chosen": MESSAGES[0], "rejected": MESSAGES[3]},
        ])
        result = compute_prob_diff_by_sample(df, reward=True)
        assert result.iloc[0]["prediction"] == "INCORRECT"

    def test_reward_tie_is_incorrect(self):
        """Equal reward scores -> prob_diff == 0 -> INCORRECT (mirrors logprob tie)."""
        df = pd.DataFrame([
            {"sample_id": 0, "order": "order1", "probs": 1.5, "difficulty": "easy",
             "chosen": MESSAGES[0], "rejected": MESSAGES[3]},
            {"sample_id": 0, "order": "order2", "probs": 1.5, "difficulty": "easy",
             "chosen": MESSAGES[0], "rejected": MESSAGES[3]},
        ])
        result = compute_prob_diff_by_sample(df, reward=True)
        assert result.iloc[0]["prediction"] == "INCORRECT"


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------

class TestComputeMetrics:

    def test_perfect_model_accuracy(self):
        """Perfect model -> accuracy = 1.0."""
        df = _build_pairwise_df(PERFECT_PROBS)
        metrics, sample_df = compute_metrics(df)
        assert metrics["overall_accuracy"] == 1.0
        assert metrics["total_samples"] == 6
        assert metrics["correct_samples"] == 6

    def test_broken_model_accuracy(self):
        """All-wrong model -> accuracy = 0.0."""
        df = _build_pairwise_df(BROKEN_PROBS)
        metrics, _ = compute_metrics(df)
        assert metrics["overall_accuracy"] == 0.0
        assert metrics["correct_samples"] == 0

    def test_mixed_model_accuracy(self):
        """Mixed model: 4/6 correct -> accuracy ≈ 0.667."""
        df = _build_pairwise_df(MIXED_PROBS)
        metrics, _ = compute_metrics(df)
        assert metrics["overall_accuracy"] == pytest.approx(4 / 6)

    def test_per_difficulty_metrics(self):
        """Check per-difficulty accuracy for mixed model."""
        df = _build_pairwise_df(MIXED_PROBS)
        metrics, _ = compute_metrics(df)
        # easy: 4/4 correct, medium: 0/1, hard: 0/1
        assert metrics["accuracy_easy"] == 1.0
        assert metrics["accuracy_medium"] == 0.0
        assert metrics["accuracy_hard"] == 0.0
        assert metrics["samples_easy"] == 4
        assert metrics["samples_medium"] == 1
        assert metrics["samples_hard"] == 1

    def test_mean_abs_prob_diff(self):
        """Verify mean absolute prob diff on perfect model."""
        df = _build_pairwise_df(PERFECT_PROBS)
        metrics, _ = compute_metrics(df)
        # All diffs are positive for perfect model, so abs == raw
        assert metrics["mean_abs_prob_diff"] > 0

    def test_include_per_difficulty_false_raises(self):
        """include_per_difficulty=False raises ValueError."""
        df = _build_pairwise_df(PERFECT_PROBS[:1])
        with pytest.raises(ValueError, match="Not computing per-difficulty"):
            compute_metrics(df, include_per_difficulty=False)

    def test_returns_sample_dataframe_columns(self):
        """Ensure the returned sample_df has expected columns."""
        df = _build_pairwise_df(PERFECT_PROBS)
        _, sample_df = compute_metrics(df)
        expected_cols = {"sample_id", "prob_order1", "prob_order2", "prob_diff", "prediction"}
        assert expected_cols.issubset(set(sample_df.columns))
