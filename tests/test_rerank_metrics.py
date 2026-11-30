"""Tests for reranking evaluation metrics.

Reference dataset: 5 clinical messages with known urgency labels (0-10).
These are used to build nC2 pairwise comparison DataFrames that mimic
what the inference pipeline produces.

Messages (index -> text, true_label):
  0: "Patient in cardiac arrest, unresponsive"         -> 10
  1: "Severe chest pain radiating to left arm"          -> 8
  2: "Persistent vomiting with blood, feeling dizzy"    -> 6
  3: "Mild headache for 2 days, no other symptoms"      -> 3
  4: "Routine follow-up for annual physical"            -> 0
"""

import pytest
import pandas as pd
import numpy as np
from src.metrics.rerank_metrics import (
    compute_win_scores,
    compute_ranking_metrics_with_ranx,
    compute_expected_ranking_metrics_with_ranx,
    compute_metrics,
)

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

TEXTS = [
    "Patient in cardiac arrest, unresponsive",
    "Severe chest pain radiating to left arm",
    "Persistent vomiting with blood, feeling dizzy",
    "Mild headache for 2 days, no other symptoms",
    "Routine follow-up for annual physical",
]

TRUE_LABELS = np.array([10, 8, 6, 3, 0])

N_TEXTS = len(TEXTS)


def _build_round_robin_df(winner_fn, margins=None):
    """
    Build a results_df for all nC2 pairs.

    Args:
        winner_fn: callable(i, j) -> winning index (i < j always)
        margins: optional callable(i, j) -> margin float. Defaults to 0.5.
    """
    rows = []
    for i in range(N_TEXTS):
        for j in range(i + 1, N_TEXTS):
            rows.append({
                "idx_a": i,
                "idx_b": j,
                "winning_idx": winner_fn(i, j),
                "margin": margins(i, j) if margins else 0.5,
                "text_a": TEXTS[i],
                "text_b": TEXTS[j],
                "label_a": int(TRUE_LABELS[i]),
                "label_b": int(TRUE_LABELS[j]),
            })
    df = pd.DataFrame(rows)
    for col in ["idx_a", "idx_b", "winning_idx", "label_a", "label_b"]:
        df[col] = df[col].astype(int)
    return df


# Pre-built DataFrames for common scenarios
# Perfect model: always picks the higher-urgency message
PERFECT_DF = _build_round_robin_df(winner_fn=lambda i, j: i)  # lower idx = higher label

# Inverted model: always picks the lower-urgency message
INVERTED_DF = _build_round_robin_df(winner_fn=lambda i, j: j)


# ---------------------------------------------------------------------------
# compute_win_scores
# ---------------------------------------------------------------------------

class TestComputeWinScores:

    def test_perfect_model_ranking(self):
        """Perfect model: text 0 gets most wins, text 4 gets none."""
        wins, totals = compute_win_scores(PERFECT_DF, N_TEXTS, use_margin=False)
        # text i should have (N-1-i) wins: 4, 3, 2, 1, 0
        for i in range(N_TEXTS):
            assert wins[i] == N_TEXTS - 1 - i
        # each text compared N-1 = 4 times
        np.testing.assert_array_equal(totals, np.full(N_TEXTS, N_TEXTS - 1))

    def test_margin_weighted_increases_score(self):
        """With margin, winner gets (1 + margin) instead of 1.0."""
        margin_val = 0.4
        df = _build_round_robin_df(
            winner_fn=lambda i, j: i,
            margins=lambda i, j: margin_val,
        )
        wins_margin, _ = compute_win_scores(df, N_TEXTS, use_margin=True)
        wins_binary, _ = compute_win_scores(df, N_TEXTS, use_margin=False)
        # Margin-weighted wins should be higher for all texts with >0 wins
        for i in range(N_TEXTS - 1):
            assert wins_margin[i] > wins_binary[i]

    def test_invalid_prediction_splits_win(self):
        """winning_idx == -1 gives 0.5 to each text."""
        df = _build_round_robin_df(winner_fn=lambda i, j: -1)
        wins, totals = compute_win_scores(df, N_TEXTS, use_margin=False)
        # Every text gets 0.5 * (N-1) = 2.0 total wins
        expected = 0.5 * (N_TEXTS - 1)
        np.testing.assert_array_almost_equal(wins, np.full(N_TEXTS, expected))

    def test_margin_out_of_range_uses_tanh(self):
        """Margins outside [0,1] should be normalized with tanh."""
        df = _build_round_robin_df(
            winner_fn=lambda i, j: i,
            margins=lambda i, j: 3.0,  # > 1, triggers tanh
        )
        wins, _ = compute_win_scores(df, N_TEXTS, use_margin=True)
        expected_margin = np.tanh(3.0)
        # text 0 wins 4 comparisons, each weighted (1 + tanh(3))
        assert wins[0] == pytest.approx((N_TEXTS - 1) * (1 + expected_margin), abs=0.01)

    def test_missing_margin_column_raises(self):
        """use_margin=True but no margin column -> ValueError."""
        df = PERFECT_DF.drop(columns=["margin"])
        with pytest.raises(ValueError):
            compute_win_scores(df, N_TEXTS, use_margin=True)


# ---------------------------------------------------------------------------
# compute_ranking_metrics_with_ranx
# ---------------------------------------------------------------------------

class TestComputeRankingMetricsWithRanx:

    def test_perfect_ranking(self):
        """Predicted scores match true labels -> NDCG = 1.0."""
        predicted = TRUE_LABELS.astype(float)
        metrics = compute_ranking_metrics_with_ranx(TRUE_LABELS, predicted)
        assert metrics["ndcg@10"] == pytest.approx(1.0)

    def test_inverted_ranking(self):
        """Inverted scores -> bottom NDCG should beat top NDCG."""
        predicted = -TRUE_LABELS.astype(float)
        metrics = compute_ranking_metrics_with_ranx(TRUE_LABELS, predicted)
        assert metrics["ndcg@10_bottom"] > metrics["ndcg@10"]
        assert metrics["delta_ndcg@10"] < 0

    def test_random_ranking_between_extremes(self):
        """Random scores -> NDCG strictly between 0 and 1."""
        rng = np.random.default_rng(42)
        predicted = rng.permutation(TRUE_LABELS).astype(float)
        metrics = compute_ranking_metrics_with_ranx(TRUE_LABELS, predicted)
        assert 0.0 < metrics["ndcg@10"] < 1.0

    def test_all_derived_metrics_present(self):
        """Check that weighted and delta metrics are returned."""
        predicted = TRUE_LABELS.astype(float)
        metrics = compute_ranking_metrics_with_ranx(TRUE_LABELS, predicted)
        for key in ["weighted_ndcg@10", "weighted_ndcg@30", "delta_ndcg@10", "delta_ndcg@30"]:
            assert key in metrics

    def test_perfect_ranking_has_positive_delta(self):
        """Perfect ranking -> top NDCG > bottom NDCG -> delta > 0."""
        predicted = TRUE_LABELS.astype(float)
        metrics = compute_ranking_metrics_with_ranx(TRUE_LABELS, predicted)
        assert metrics["delta_ndcg@10"] > 0


# ---------------------------------------------------------------------------
# compute_expected_ranking_metrics_with_ranx
# ---------------------------------------------------------------------------

class TestExpectedRankingMetrics:

    def test_no_ties_expected_equals_actual(self):
        """Well-separated scores: tiebreakers don't change ranking."""
        predicted = TRUE_LABELS.astype(float)
        result, shuffled = compute_expected_ranking_metrics_with_ranx(
            TRUE_LABELS, predicted, n_shuffles=20
        )
        assert result["expected_ndcg@10"] == pytest.approx(1.0, abs=0.01)

    def test_all_tied_scores_below_perfect(self):
        """All same predicted score: random ordering -> NDCG < 1.0."""
        predicted = np.full(N_TEXTS, 5.0)
        result, shuffled = compute_expected_ranking_metrics_with_ranx(
            TRUE_LABELS, predicted, n_shuffles=50
        )
        assert result["expected_ndcg@10"] < 1.0
        assert len(shuffled) == 50

    def test_reproducibility_with_same_seed(self):
        """Same seed -> identical results."""
        predicted = np.array([5.0, 5.0, 5.0, 3.0, 0.0])
        r1, _ = compute_expected_ranking_metrics_with_ranx(TRUE_LABELS, predicted, n_shuffles=30, seed=123)
        r2, _ = compute_expected_ranking_metrics_with_ranx(TRUE_LABELS, predicted, n_shuffles=30, seed=123)
        for key in r1:
            assert r1[key] == pytest.approx(r2[key])


# ---------------------------------------------------------------------------
# compute_metrics (end-to-end)
# ---------------------------------------------------------------------------

class TestComputeMetricsRerank:

    def test_perfect_model_ndcg(self):
        """Perfect model -> NDCG = 1.0, top rank = most urgent."""
        metrics, summary_df = compute_metrics(PERFECT_DF, N_TEXTS, use_margin=False)
        assert metrics["ndcg@10"] == pytest.approx(1.0, abs=0.01)
        assert len(summary_df) == N_TEXTS
        top_text = summary_df[summary_df["predicted_rank"] == 1].iloc[0]
        assert top_text["text_idx"] == 0  # cardiac arrest

    def test_inverted_model_worse_than_perfect(self):
        """Inverted model -> NDCG < 1 and bottom NDCG > top NDCG."""
        metrics, _ = compute_metrics(INVERTED_DF, N_TEXTS, use_margin=False)
        assert metrics["ndcg@10"] < 1.0
        assert metrics["ndcg@10_bottom"] > metrics["ndcg@10"]
        assert metrics["delta_ndcg@10"] < 0

    def test_summary_df_columns(self):
        """Summary DataFrame has all expected columns."""
        _, summary_df = compute_metrics(PERFECT_DF, N_TEXTS, use_margin=False)
        expected_cols = {"text_idx", "text", "true_label", "win_score",
                         "total_comparisons", "predicted_rank"}
        assert expected_cols.issubset(set(summary_df.columns))

    def test_summary_df_texts_match(self):
        """Summary df should contain our reference texts."""
        _, summary_df = compute_metrics(PERFECT_DF, N_TEXTS, use_margin=False)
        assert set(summary_df["text"].tolist()) == set(TEXTS)
