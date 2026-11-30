"""Tests for the metric closures in src/training/sft_utils.py.

Focus: confirming the closures extract the *right information* from logits —
the right vocabulary columns (YES/NO ids; Level 1-6 ids), at the right
sequence position (causal-LM shift), with real tokenizer-resolved ids that
will actually appear in label tensors at training time.

Covers both:
- build_yes_no_metrics — used by sft.py for the pairwise YES/NO objective
- build_level_metrics  — used by sft_multiclass.py for Level 1-6 classification

Tokenizer: unsloth/Qwen3-4B-bnb-4bit (model_id from conf/model/base/qwen3_4b.yaml).
"""

import pytest
import numpy as np
import torch
from types import SimpleNamespace
from transformers import AutoTokenizer

from src.training.sft_utils import build_level_metrics, build_yes_no_metrics


QWEN3_4B = "unsloth/Qwen3-4B-bnb-4bit"


@pytest.fixture(scope="module")
def qwen_tokenizer():
    return AutoTokenizer.from_pretrained(QWEN3_4B)


# ===========================================================================
# build_level_metrics  (used by sft_multiclass.py)
# ===========================================================================

class TestLevelTokenResolution:
    """The closure must resolve to token ids that actually appear in real labels."""

    def test_resolved_ids_match_completion_token(self, qwen_tokenizer):
        """For each level, the id the closure looks for must equal the last
        token of `encode('Level X')` — i.e. what an assistant completion of
        'Level X' actually emits at that position."""
        preprocess_fn, compute_fn = build_level_metrics(qwen_tokenizer)

        for level in range(1, 7):
            expected_id = qwen_tokenizer.encode(f"Level {level}", add_special_tokens=False)[-1]

            # Round-trip: a 1-position eval where labels[:, 1] is the digit token
            # the assistant would actually emit. If the closure resolved a
            # different id, n_samples would be 0 and we'd hit the "No level
            # positions" raise.
            labels = np.array([[-100, expected_id]], dtype=int)
            preds = np.full((1, 1, 6), -1e9, dtype=float)
            preds[0, 0, level - 1] = 1.0  # predict this level

            m = compute_fn(SimpleNamespace(predictions=preds, label_ids=labels))
            assert m["n_samples"] == 1, f"Level {level} digit token not recognized"
            assert m["accuracy"] == 1.0

    def test_collision_raises(self):
        """If a tokenizer's 'Level X' resolutions collapse to one id, single-token
        argmax can't disambiguate — must fail loudly."""

        class CollidingTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [42, 99]  # last id always 99 regardless of level
            def decode(self, ids):
                return f"<{ids}>"

        with pytest.raises(AssertionError, match="6 unique level tokens"):
            build_level_metrics(CollidingTokenizer())


class TestLevelLogitExtraction:
    """Confirm preprocess pulls the right vocabulary columns and compute_metrics
    reads from the right sequence position (causal-LM shift)."""

    def test_preprocess_gathers_correct_vocab_columns(self, qwen_tokenizer):
        """preprocess output column j must hold the logit for the token id of Level j+1
        (and nothing else). We sentinel-mark each level's vocab column with its level
        number, zero everywhere else, then verify the gather extracts those values."""
        preprocess_fn, _ = build_level_metrics(qwen_tokenizer)

        V = qwen_tokenizer.vocab_size
        N, T = 2, 4
        logits = torch.zeros(N, T, V)
        # Mark each level's vocab column with the level value.
        for level in range(1, 7):
            tok_id = qwen_tokenizer.encode(f"Level {level}", add_special_tokens=False)[-1]
            logits[..., tok_id] = float(level)
        # Pollute many other columns with a value the gather must NOT pick up.
        logits[..., 0] = 999.0
        logits[..., 100] = 999.0

        out = preprocess_fn(logits, labels=None)
        assert out.shape == (N, T - 1, 6)
        for j in range(6):
            assert torch.allclose(out[..., j], torch.full((N, T - 1), float(j + 1))), (
                f"column {j} should hold level {j+1}'s logit value, got {out[..., j]}"
            )

    def test_position_alignment_reads_predicting_row(self, qwen_tokenizer):
        """Causal-LM convention: logits[t] predicts labels[t+1]. So a gold level
        token at labels[k] must be scored against logits[k-1]. After
        `shifted = logits[:, :-1, :]` and `shifted_labels = labels[:, 1:]`,
        index j in both lines up.

        We place the gold token at position 4 of a 5-token sequence; the metric
        must read from preds[0, 3, :] (row 3 of the shifted preds, which lines
        up with shifted_labels[0, 3] == labels[0, 4])."""
        compute_fn = build_level_metrics(qwen_tokenizer)[1]

        gold_id = qwen_tokenizer.encode("Level 3", add_special_tokens=False)[-1]
        N, T = 1, 5
        labels = np.full((N, T), -100, dtype=int)
        labels[0, 4] = gold_id

        # Shifted preds shape: (1, 4, 6). Row 3 is the predicting row for labels[0,4].
        preds = np.full((N, T - 1, 6), -1e9, dtype=float)
        preds[0, 3, 2] = 1.0  # at the predicting row, predict Level 3 (col 2)

        m = compute_fn(SimpleNamespace(predictions=preds, label_ids=labels))
        assert m["n_samples"] == 1
        assert m["accuracy"] == 1.0

    def test_neighbor_position_logits_are_ignored(self, qwen_tokenizer):
        """Negative of the alignment test: place the 'right answer' logit at a
        non-predicting row. The metric must NOT read it — accuracy should be 0."""
        compute_fn = build_level_metrics(qwen_tokenizer)[1]

        gold_id = qwen_tokenizer.encode("Level 3", add_special_tokens=False)[-1]
        N, T = 1, 5
        labels = np.full((N, T), -100, dtype=int)
        labels[0, 4] = gold_id

        preds = np.full((N, T - 1, 6), -1e9, dtype=float)
        preds[0, 3, 0] = 1.0  # predicting row says Level 1 (wrong)
        preds[0, 2, 2] = 1.0  # neighbor row says Level 3 — should be ignored

        m = compute_fn(SimpleNamespace(predictions=preds, label_ids=labels))
        assert m["n_samples"] == 1
        assert m["accuracy"] == 0.0

    def test_non_level_label_positions_are_skipped(self, qwen_tokenizer):
        """Only positions whose gold token is one of the 6 level tokens contribute.
        Other positions (-100, prompt tokens, unrelated content) must be skipped."""
        compute_fn = build_level_metrics(qwen_tokenizer)[1]

        l1 = qwen_tokenizer.encode("Level 1", add_special_tokens=False)[-1]
        l5 = qwen_tokenizer.encode("Level 5", add_special_tokens=False)[-1]
        unrelated = qwen_tokenizer.encode("the", add_special_tokens=False)[-1]

        # 3 rows: Level 1 gold, Level 5 gold, unrelated token gold.
        labels = np.full((3, 2), -100, dtype=int)
        labels[0, 1] = l1
        labels[1, 1] = l5
        labels[2, 1] = unrelated

        preds = np.full((3, 1, 6), -1e9, dtype=float)
        preds[0, 0, 0] = 1.0  # predict Level 1
        preds[1, 0, 4] = 1.0  # predict Level 5
        # Row 2 has no level-token gold, so its logits should never be read.

        m = compute_fn(SimpleNamespace(predictions=preds, label_ids=labels))
        assert m["n_samples"] == 2  # only the two level-token rows scored
        assert m["accuracy"] == 1.0

    def test_unwraps_tuple_logits(self, qwen_tokenizer):
        """Some HF models return (logits, ...) tuples; preprocess must unwrap."""
        preprocess_fn, _ = build_level_metrics(qwen_tokenizer)
        logits = torch.zeros(1, 3, qwen_tokenizer.vocab_size)
        out = preprocess_fn((logits, "extra"), labels=None)
        assert out.shape == (1, 2, 6)


# ===========================================================================
# build_yes_no_metrics  (used by sft.py)
# ===========================================================================

class TestYesNoTokenResolution:

    def test_resolved_ids_match_completion_token(self, qwen_tokenizer):
        """End-to-end round-trip: build the metric, hand it labels containing the
        real YES / NO token ids the assistant would emit, and confirm the metric
        recognizes and scores them."""
        yes_ids = qwen_tokenizer.encode("YES", add_special_tokens=False)
        no_ids = qwen_tokenizer.encode("NO", add_special_tokens=False)
        assert len(yes_ids) == 1 and len(no_ids) == 1, (
            f"Qwen3-4B is expected to tokenize YES/NO to single tokens; "
            f"got YES={yes_ids}, NO={no_ids}"
        )
        yes_id, no_id = yes_ids[0], no_ids[0]

        preprocess_fn, compute_fn = build_yes_no_metrics(qwen_tokenizer)

        labels = np.array([[-100, yes_id], [-100, no_id]], dtype=int)
        preds = np.zeros((2, 1, 2), dtype=float)
        preds[0, 0, 0] = 1.0   # row 0: gold YES, predict YES (col 0 high)
        preds[1, 0, 1] = 1.0   # row 1: gold NO,  predict NO  (col 1 high)

        m = compute_fn(SimpleNamespace(predictions=preds, label_ids=labels))
        assert m["n_samples"] == 2
        assert m["accuracy"] == 1.0

    def test_multitoken_yes_raises(self):
        class MultitokenTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [7, 8] if text == "YES" else [9]
            def decode(self, ids):
                return f"<{ids}>"
        with pytest.raises(AssertionError, match="YES to be a single token"):
            build_yes_no_metrics(MultitokenTokenizer())


class TestYesNoLogitExtraction:

    def test_preprocess_gathers_correct_vocab_columns(self, qwen_tokenizer):
        """Output column 0 holds the YES vocab column; column 1 holds the NO
        vocab column. Sentinel-mark both, pollute others, verify gather."""
        preprocess_fn, _ = build_yes_no_metrics(qwen_tokenizer)

        yes_id = qwen_tokenizer.encode("YES", add_special_tokens=False)[0]
        no_id = qwen_tokenizer.encode("NO", add_special_tokens=False)[0]

        V = qwen_tokenizer.vocab_size
        N, T = 2, 4
        logits = torch.zeros(N, T, V)
        logits[..., yes_id] = 1.0
        logits[..., no_id] = 2.0
        # Pollution that must not be picked up.
        logits[..., 0] = 999.0
        logits[..., V - 1] = 999.0

        out = preprocess_fn(logits, labels=None)
        assert out.shape == (N, T - 1, 2)
        assert torch.allclose(out[..., 0], torch.full((N, T - 1), 1.0)), "col 0 must be YES logit"
        assert torch.allclose(out[..., 1], torch.full((N, T - 1), 2.0)), "col 1 must be NO logit"

    def test_position_alignment_reads_predicting_row(self, qwen_tokenizer):
        """Same causal-shift contract as multiclass: gold YES at labels[k] reads
        from preds[k-1] in the shifted-preds tensor."""
        compute_fn = build_yes_no_metrics(qwen_tokenizer)[1]
        yes_id = qwen_tokenizer.encode("YES", add_special_tokens=False)[0]

        N, T = 1, 5
        labels = np.full((N, T), -100, dtype=int)
        labels[0, 4] = yes_id

        preds = np.zeros((N, T - 1, 2), dtype=float)
        preds[0, 3, 0] = 1.0  # at the predicting row: YES > NO

        m = compute_fn(SimpleNamespace(predictions=preds, label_ids=labels))
        assert m["n_samples"] == 1
        assert m["accuracy"] == 1.0

    def test_neighbor_position_logits_are_ignored(self, qwen_tokenizer):
        """Putting the YES-favoring logit at the wrong row must not produce a hit."""
        compute_fn = build_yes_no_metrics(qwen_tokenizer)[1]
        yes_id = qwen_tokenizer.encode("YES", add_special_tokens=False)[0]

        N, T = 1, 5
        labels = np.full((N, T), -100, dtype=int)
        labels[0, 4] = yes_id

        preds = np.zeros((N, T - 1, 2), dtype=float)
        preds[0, 3, 1] = 1.0  # predicting row says NO (wrong)
        preds[0, 2, 0] = 1.0  # neighbor row says YES — must be ignored

        m = compute_fn(SimpleNamespace(predictions=preds, label_ids=labels))
        assert m["n_samples"] == 1
        assert m["accuracy"] == 0.0

    def test_non_yesno_label_positions_are_skipped(self, qwen_tokenizer):
        """Only YES/NO label tokens contribute; other tokens at scored positions
        are ignored."""
        compute_fn = build_yes_no_metrics(qwen_tokenizer)[1]
        yes_id = qwen_tokenizer.encode("YES", add_special_tokens=False)[0]
        no_id = qwen_tokenizer.encode("NO", add_special_tokens=False)[0]
        unrelated = qwen_tokenizer.encode("the", add_special_tokens=False)[0]

        labels = np.full((3, 2), -100, dtype=int)
        labels[0, 1] = yes_id
        labels[1, 1] = no_id
        labels[2, 1] = unrelated

        preds = np.zeros((3, 1, 2), dtype=float)
        preds[0, 0, 0] = 1.0  # YES > NO
        preds[1, 0, 1] = 1.0  # NO > YES
        # Row 2 (unrelated gold) must be skipped entirely.

        m = compute_fn(SimpleNamespace(predictions=preds, label_ids=labels))
        assert m["n_samples"] == 2
        assert m["accuracy"] == 1.0

    def test_unwraps_tuple_logits(self, qwen_tokenizer):
        preprocess_fn, _ = build_yes_no_metrics(qwen_tokenizer)
        logits = torch.zeros(1, 3, qwen_tokenizer.vocab_size)
        out = preprocess_fn((logits, "extra"), labels=None)
        assert out.shape == (1, 2, 2)
