"""Tests for multiclass sorting inference.

Covers the pure-logic pieces of `inference.rerank.run_multiclass_sorting_inference`:
  - `parse_level` regex extraction
  - `LEVEL_TO_RELEVANCE` is the single source of truth across data prep and inference
  - End-to-end NDCG behavior with discrete level predictions
  - `build_multiclass_sort_eval_df` row invariants

Model loading is not exercised — those would require vLLM and are covered by
integration smoke tests elsewhere.
"""

import pytest
import numpy as np
import pandas as pd

from src.inference.rerank.run_multiclass_sorting_inference import (
    parse_level,
    LEVEL_TO_RELEVANCE as INFERENCE_LEVEL_TO_RELEVANCE,
)
from src.data_preparation.data_generation.data_gen_utils import (
    LEVEL_TO_RELEVANCE as DATAGEN_LEVEL_TO_RELEVANCE,
)
from src.data_preparation.rerank.data_prep_functions import build_multiclass_sort_eval_df
from src.metrics.rerank_metrics import (
    compute_ranking_metrics_with_ranx,
    compute_expected_ranking_metrics_with_ranx,
)


# ---------------------------------------------------------------------------
# parse_level
# ---------------------------------------------------------------------------

class TestParseLevel:

    @pytest.mark.parametrize("text,expected", [
        ("1", 1),
        ("6", 6),
        ("Level 3", 3),
        ("level 4", 4),
        ("  Level 2  ", 2),
        ("Level 5\n", 5),
        ("The answer is 1.", 1),
    ])
    def test_extracts_valid_levels(self, text, expected):
        assert parse_level(text) == expected

    @pytest.mark.parametrize("text", ["7", "0", "8", "Level 7", "Level 0"])
    def test_out_of_range_returns_none(self, text):
        assert parse_level(text) is None

    @pytest.mark.parametrize("text", ["", "no number here", "Level X", "abc"])
    def test_garbage_returns_none(self, text):
        assert parse_level(text) is None

    def test_none_input_returns_none(self):
        assert parse_level(None) is None

    def test_first_match_wins(self):
        # Regex picks the first standalone digit in 1-6
        assert parse_level("Level 3, not Level 5") == 3

    def test_word_boundary_excludes_multi_digit(self):
        # "12" has no \b between the digits so neither '1' nor '2' is a standalone match
        assert parse_level("12") is None
        assert parse_level("Level 12") is None


# ---------------------------------------------------------------------------
# LEVEL_TO_RELEVANCE single source of truth
# ---------------------------------------------------------------------------

class TestLevelToRelevanceAlignment:

    def test_inference_mapping_matches_datagen(self):
        """The mapping used to score predictions must equal the one that
        seeded the qrels labels — otherwise the multiclass eval is silently
        comparing apples to oranges."""
        assert INFERENCE_LEVEL_TO_RELEVANCE == DATAGEN_LEVEL_TO_RELEVANCE

    def test_mapping_is_descending(self):
        """Level 1 (most urgent) must map to the highest relevance, Level 6 to
        the lowest. NDCG depends on this direction."""
        levels = sorted(DATAGEN_LEVEL_TO_RELEVANCE.keys())
        relevances = [DATAGEN_LEVEL_TO_RELEVANCE[lvl] for lvl in levels]
        assert relevances == sorted(relevances, reverse=True)
        assert DATAGEN_LEVEL_TO_RELEVANCE[1] > DATAGEN_LEVEL_TO_RELEVANCE[6]


# ---------------------------------------------------------------------------
# End-to-end multiclass NDCG behavior
# ---------------------------------------------------------------------------

# 30-item inbox: 5 patients per level, levels 1..6.
# Mirrors what build_test_inbox produces.
INBOX_LEVELS = np.repeat(np.arange(1, 7), 5)
TRUE_LABELS = np.array([DATAGEN_LEVEL_TO_RELEVANCE[lvl] for lvl in INBOX_LEVELS])
N_TEXTS = len(INBOX_LEVELS)


def _predicted_scores_from_levels(predicted_levels):
    """Apply the same mapping the inference script uses."""
    return np.array([DATAGEN_LEVEL_TO_RELEVANCE[lvl] for lvl in predicted_levels])


class TestMulticlassRanking:

    def test_perfect_prediction_yields_unit_ndcg(self):
        """Predicted level == true level for every text -> NDCG@K = 1."""
        predicted = _predicted_scores_from_levels(INBOX_LEVELS)
        result, _ = compute_expected_ranking_metrics_with_ranx(
            TRUE_LABELS, predicted, n_shuffles=50, seed=0,
        )
        assert result["expected_ndcg@10"] == pytest.approx(1.0, abs=1e-6)
        assert result["expected_ndcg@30"] == pytest.approx(1.0, abs=1e-6)
        # Within-tie items share the same true label, so std must be exactly 0.
        assert result["expected_ndcg@10_std"] == pytest.approx(0.0, abs=1e-9)

    def test_inverted_prediction_yields_negative_delta(self):
        """Predicted level swapped (1<->6, 2<->5, 3<->4) -> delta_ndcg < 0."""
        flipped = 7 - INBOX_LEVELS  # 1->6, 2->5, ..., 6->1
        predicted = _predicted_scores_from_levels(flipped)
        result, _ = compute_expected_ranking_metrics_with_ranx(
            TRUE_LABELS, predicted, n_shuffles=50, seed=0,
        )
        assert result["expected_delta_ndcg@10"] < 0
        assert result["expected_delta_ndcg@30"] < 0

    def test_all_collapsed_prediction_delta_near_zero(self):
        """If model predicts the same level for every text, ranking is fully
        random within the single tie group and expected delta should average
        to ~0 with non-trivial std."""
        predicted = _predicted_scores_from_levels(np.full(N_TEXTS, 3))
        result, _ = compute_expected_ranking_metrics_with_ranx(
            TRUE_LABELS, predicted, n_shuffles=300, seed=42,
        )
        assert abs(result["expected_delta_ndcg@10"]) < 0.05
        assert result["expected_delta_ndcg@10_std"] > 0.05

    def test_partial_correctness_between_extremes(self):
        """A model that gets coarse buckets right but mixes neighbors should
        produce 0 < ndcg < 1."""
        rng = np.random.default_rng(0)
        # Add +/-1 noise to the true levels, clipped into [1, 6]
        noisy = np.clip(INBOX_LEVELS + rng.integers(-1, 2, size=N_TEXTS), 1, 6)
        predicted = _predicted_scores_from_levels(noisy)
        metrics = compute_ranking_metrics_with_ranx(TRUE_LABELS, predicted)
        assert 0.0 < metrics["ndcg@10"] < 1.0


# ---------------------------------------------------------------------------
# build_multiclass_sort_eval_df row invariants
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_input_csv(tmp_path):
    """Tiny 6-row inbox CSV (one per level) with relevance-mapped labels."""
    df = pd.DataFrame({
        "text": [f"patient message {i}" for i in range(6)],
        "label": [DATAGEN_LEVEL_TO_RELEVANCE[lvl] for lvl in range(1, 7)],
    })
    path = tmp_path / "inbox.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def tmp_prompt_files(tmp_path):
    """Minimal templates that just echo the patient text."""
    template = tmp_path / "tpl.txt"
    template.write_text("Classify: {{ patient }}")
    system = tmp_path / "sys.txt"
    system.write_text("You are a triage nurse.")
    return {"prompt_template_file": str(template), "system_prompt_file": str(system)}


class TestBuildMulticlassSortEvalDf:

    def test_text_idx_is_sequential(self, tmp_input_csv, tmp_prompt_files):
        cfg = {"input_path": tmp_input_csv, **tmp_prompt_files}
        eval_df, _ = build_multiclass_sort_eval_df(cfg)
        assert np.array_equal(eval_df["text_idx"].values, np.arange(len(eval_df)))

    def test_one_row_per_input_text(self, tmp_input_csv, tmp_prompt_files):
        cfg = {"input_path": tmp_input_csv, **tmp_prompt_files}
        eval_df, input_df = build_multiclass_sort_eval_df(cfg)
        assert len(eval_df) == len(input_df) == 6

    def test_required_columns_present(self, tmp_input_csv, tmp_prompt_files):
        cfg = {"input_path": tmp_input_csv, **tmp_prompt_files}
        eval_df, _ = build_multiclass_sort_eval_df(cfg)
        for col in ("prompt", "text_idx", "label", "text"):
            assert col in eval_df.columns

    def test_labels_preserved_from_input(self, tmp_input_csv, tmp_prompt_files):
        cfg = {"input_path": tmp_input_csv, **tmp_prompt_files}
        eval_df, _ = build_multiclass_sort_eval_df(cfg)
        # Labels in eval_df should match the LEVEL_TO_RELEVANCE values 6..1
        assert eval_df["label"].tolist() == [
            DATAGEN_LEVEL_TO_RELEVANCE[lvl] for lvl in range(1, 7)
        ]

    def test_prompt_renders_patient_text(self, tmp_input_csv, tmp_prompt_files):
        cfg = {"input_path": tmp_input_csv, **tmp_prompt_files}
        eval_df, _ = build_multiclass_sort_eval_df(cfg)
        first_user_msg = eval_df.iloc[0]["prompt"][1]["content"]
        assert "patient message 0" in first_user_msg
