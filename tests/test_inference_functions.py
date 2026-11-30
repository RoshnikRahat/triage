"""Tests for inference utilities (inference.inference_functions).

Covers two pieces that the pairwise eval depends on:

  - parse_yes_no_responses: maps free-text YES/NO replies into (P(NO), P(YES))
    tuples. Used by the OpenAI and vLLM-reasoning paths. A regression here
    silently degrades both modes.

  - The YES/NO single-token assertion in run_transformers_pairwise_cls_inference,
    which protects the softmax-over-{YES,NO} logits from being computed over
    the wrong tokens (e.g. "Y" / "N") if a tokenizer ever splits the words.
"""

import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference.inference_functions import (
    parse_yes_no_responses,
    run_transformers_pairwise_cls_inference,
)


# ---------------------------------------------------------------------------
# parse_yes_no_responses
# ---------------------------------------------------------------------------


class TestParseYesNoResponses:

    def test_yes_maps_to_high_p_yes(self):
        assert parse_yes_no_responses(["YES"]) == [(0.0, 1.0)]

    def test_no_maps_to_high_p_no(self):
        assert parse_yes_no_responses(["NO"]) == [(1.0, 0.0)]

    def test_lowercase(self):
        assert parse_yes_no_responses(["yes", "no"]) == [(0.0, 1.0), (1.0, 0.0)]

    def test_mixed_case(self):
        assert parse_yes_no_responses(["Yes", "nO"]) == [(0.0, 1.0), (1.0, 0.0)]

    def test_whitespace_padded(self):
        assert parse_yes_no_responses([" YES\n", "\tNO "]) == [(0.0, 1.0), (1.0, 0.0)]

    def test_both_tokens_unclear_strict_raises(self):
        with pytest.raises(ValueError, match="Unclear"):
            parse_yes_no_responses(["YES and NO"], strict=True)

    def test_both_tokens_unclear_nonstrict_is_neutral(self):
        # Pins the (0.5, 0.5) fallback. With prob_diff > 0 in the metric, two
        # neutral parses become a tie and get marked INCORRECT — this is the
        # source of routine reasoning-mode losses on hard pairs.
        assert parse_yes_no_responses(["YES and NO"], strict=False) == [(0.5, 0.5)]

    def test_empty_string_unclear_nonstrict(self):
        assert parse_yes_no_responses([""], strict=False) == [(0.5, 0.5)]

    def test_neither_token_unclear_strict_raises(self):
        with pytest.raises(ValueError, match="Unclear"):
            parse_yes_no_responses(["maybe"], strict=True)

    def test_substring_match_treats_yes_sir_as_yes(self):
        # Pins current behavior: "yes sir" -> YES SIR; contains YES, no NO -> YES.
        # Substring matching, not exact match. Document so it can't drift silently.
        assert parse_yes_no_responses(["yes sir"]) == [(0.0, 1.0)]

    def test_substring_match_treats_cannot_as_no(self):
        # Pins a known foot-gun: "cannot" -> CANNOT contains "NO" as a substring
        # (positions 3-4) and no "YES", so it parses as NO. Reasoning models
        # almost never emit such a word at the YES/NO position, but worth pinning.
        assert parse_yes_no_responses(["cannot"]) == [(1.0, 0.0)]

    def test_batch_preserves_order(self):
        result = parse_yes_no_responses(["YES", "NO", "YES"])
        assert result == [(0.0, 1.0), (1.0, 0.0), (0.0, 1.0)]


# ---------------------------------------------------------------------------
# YES/NO single-token assertion (run_transformers_pairwise_cls_inference)
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    """Tokenizer stub that lets us control how YES / NO encode.

    Only implements the surface that run_transformers_pairwise_cls_inference
    touches before the YES/NO assertion fires.
    """

    def __init__(self, yes_ids, no_ids):
        self._yes_ids = yes_ids
        self._no_ids = no_ids
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "right"

    def encode(self, s, add_special_tokens=False):
        if s == "YES":
            return list(self._yes_ids)
        if s == "NO":
            return list(self._no_ids)
        raise ValueError(f"unexpected encode call: {s!r}")


class TestYesNoSingleTokenAssertion:

    def _patch_tokenizer(self, monkeypatch, yes_ids, no_ids):
        """Patch transformers.AutoTokenizer.from_pretrained to return our fake."""
        monkeypatch.setattr(
            "transformers.AutoTokenizer.from_pretrained",
            lambda *a, **kw: _FakeTokenizer(yes_ids, no_ids),
        )

    def test_multi_token_yes_raises(self, monkeypatch):
        self._patch_tokenizer(monkeypatch, yes_ids=[1, 2], no_ids=[3])
        with pytest.raises(AssertionError, match="multi-token YES"):
            run_transformers_pairwise_cls_inference(messages_list=[], model_id="fake")

    def test_multi_token_no_raises(self, monkeypatch):
        # YES single-token passes the first assert; NO multi-token trips the second.
        self._patch_tokenizer(monkeypatch, yes_ids=[1], no_ids=[2, 3])
        with pytest.raises(AssertionError, match="multi-token NO"):
            run_transformers_pairwise_cls_inference(messages_list=[], model_id="fake")
