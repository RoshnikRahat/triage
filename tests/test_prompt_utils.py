"""Tests for pairwise prompt construction (data_preparation.pairwise_cls.prompt_utils).

Pins the order-swap convention used by the pairwise classification eval. The
sign-of-delta scoring in src/metrics/pairwise_cls_metrics.py assumes:

  Logprob / reasoning / OpenAI mode (_create_pairwise_prompts):
    Order 1: rejected as Existing, chosen as New  -> correct_answer = "YES"
    Order 2: chosen as Existing, rejected as New  -> correct_answer = "NO"
    prob_diff = P(YES|order1) - P(YES|order2) > 0  =>  CORRECT

  Reward mode (_create_reward_pairwise_prompts):
    Order 1: query=rejected, completion=chosen   -> correct_answer = 1
    Order 2: query=chosen,   completion=rejected -> correct_answer = 0
    prob_diff = score(order1) - score(order2) > 0  =>  CORRECT

If either convention silently flips, the eval reports inverted accuracy. These
tests are the canary.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest
from jinja2 import Template

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_preparation.pairwise_cls.prompt_utils import (
    _create_pairwise_prompts,
    _create_reward_pairwise_prompts,
)


SYSTEM_PROMPT = "test system prompt"

# Compressed stand-in for prompts/standard_prompt.txt — only the placeholder
# names and patient_1/patient_2 ordering matter for these tests.
PAIRWISE_TEMPLATE = Template(
    "Existing Patient: {{ patient_1 }}\nNew Patient: {{ patient_2 }}"
)

# Compressed stand-in for prompts/model-specific/more_urgent_reward.txt.
REWARD_TEMPLATE = Template("Generate something more urgent than: {{ query }}")


def _one_row_df(chosen="URGENT_MSG", rejected="ROUTINE_MSG", **extra):
    row = {"chosen": chosen, "rejected": rejected}
    row.update(extra)
    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# _create_pairwise_prompts (logprob / reasoning / OpenAI path)
# ---------------------------------------------------------------------------


class TestCreatePairwisePrompts:

    def test_two_rows_per_sample(self):
        out = _create_pairwise_prompts(_one_row_df(), PAIRWISE_TEMPLATE, SYSTEM_PROMPT)
        assert len(out) == 2
        assert set(out["order"]) == {"order1", "order2"}
        assert (out["sample_id"] == 0).all()

    def test_n_samples_emit_2n_rows_with_paired_sample_ids(self):
        df = pd.DataFrame([{"chosen": f"u_{i}", "rejected": f"r_{i}"} for i in range(5)])
        out = _create_pairwise_prompts(df, PAIRWISE_TEMPLATE, SYSTEM_PROMPT)
        assert len(out) == 10
        # each sample_id appears exactly once with order1 and once with order2
        for sid in range(5):
            sub = out[out["sample_id"] == sid]
            assert set(sub["order"]) == {"order1", "order2"}

    def test_order1_label_is_yes(self):
        out = _create_pairwise_prompts(_one_row_df(), PAIRWISE_TEMPLATE, SYSTEM_PROMPT)
        order1 = out[out["order"] == "order1"].iloc[0]
        assert order1["correct_answer"] == "YES"

    def test_order2_label_is_no(self):
        out = _create_pairwise_prompts(_one_row_df(), PAIRWISE_TEMPLATE, SYSTEM_PROMPT)
        order2 = out[out["order"] == "order2"].iloc[0]
        assert order2["correct_answer"] == "NO"

    def test_order1_puts_rejected_as_existing_chosen_as_new(self):
        """Order 1 (the YES case): rejected (less urgent) shown as Existing,
        chosen (more urgent) shown as New. P(YES) here should be HIGH."""
        out = _create_pairwise_prompts(
            _one_row_df(chosen="URGENT_MSG", rejected="ROUTINE_MSG"),
            PAIRWISE_TEMPLATE, SYSTEM_PROMPT,
        )
        user_msg = out.loc[out["order"] == "order1", "messages"].iloc[0][1]["content"]
        assert "Existing Patient: ROUTINE_MSG" in user_msg
        assert "New Patient: URGENT_MSG" in user_msg

    def test_order2_swaps_positions(self):
        """Order 2 (the NO case): chosen as Existing, rejected as New. P(YES)
        here should be LOW."""
        out = _create_pairwise_prompts(
            _one_row_df(chosen="URGENT_MSG", rejected="ROUTINE_MSG"),
            PAIRWISE_TEMPLATE, SYSTEM_PROMPT,
        )
        user_msg = out.loc[out["order"] == "order2", "messages"].iloc[0][1]["content"]
        assert "Existing Patient: URGENT_MSG" in user_msg
        assert "New Patient: ROUTINE_MSG" in user_msg

    def test_messages_are_system_then_user(self):
        out = _create_pairwise_prompts(_one_row_df(), PAIRWISE_TEMPLATE, SYSTEM_PROMPT)
        for msgs in out["messages"]:
            assert len(msgs) == 2
            assert msgs[0]["role"] == "system"
            assert msgs[0]["content"] == SYSTEM_PROMPT
            assert msgs[1]["role"] == "user"

    def test_metadata_propagates_to_both_orders(self):
        df = _one_row_df(chosen="A", rejected="B", difficulty="hard")
        out = _create_pairwise_prompts(df, PAIRWISE_TEMPLATE, SYSTEM_PROMPT)
        assert (out["chosen"] == "A").all()
        assert (out["rejected"] == "B").all()
        assert (out["difficulty"] == "hard").all()

    def test_missing_difficulty_defaults_to_empty_string(self):
        out = _create_pairwise_prompts(_one_row_df(), PAIRWISE_TEMPLATE, SYSTEM_PROMPT)
        assert (out["difficulty"] == "").all()

    def test_empty_input_produces_empty_output(self):
        df = pd.DataFrame(columns=["chosen", "rejected"])
        out = _create_pairwise_prompts(df, PAIRWISE_TEMPLATE, SYSTEM_PROMPT)
        assert len(out) == 0


# ---------------------------------------------------------------------------
# _create_reward_pairwise_prompts (reward model path)
# ---------------------------------------------------------------------------


class TestCreateRewardPairwisePrompts:

    def test_two_rows_per_sample(self):
        out = _create_reward_pairwise_prompts(_one_row_df(), REWARD_TEMPLATE, SYSTEM_PROMPT)
        assert len(out) == 2
        assert set(out["order"]) == {"order1", "order2"}
        assert (out["sample_id"] == 0).all()

    def test_n_samples_emit_2n_rows_with_paired_sample_ids(self):
        df = pd.DataFrame([{"chosen": f"u_{i}", "rejected": f"r_{i}"} for i in range(4)])
        out = _create_reward_pairwise_prompts(df, REWARD_TEMPLATE, SYSTEM_PROMPT)
        assert len(out) == 8
        for sid in range(4):
            sub = out[out["sample_id"] == sid]
            assert set(sub["order"]) == {"order1", "order2"}

    def test_order1_correct_answer_is_1(self):
        out = _create_reward_pairwise_prompts(_one_row_df(), REWARD_TEMPLATE, SYSTEM_PROMPT)
        order1 = out[out["order"] == "order1"].iloc[0]
        assert order1["correct_answer"] == 1

    def test_order2_correct_answer_is_0(self):
        out = _create_reward_pairwise_prompts(_one_row_df(), REWARD_TEMPLATE, SYSTEM_PROMPT)
        order2 = out[out["order"] == "order2"].iloc[0]
        assert order2["correct_answer"] == 0

    def test_order1_query_rejected_completion_chosen(self):
        """Order 1: prompt asks 'give me more urgent than [rejected]', completion
        is [chosen]. A reward model should score this HIGH."""
        out = _create_reward_pairwise_prompts(
            _one_row_df(chosen="URGENT_MSG", rejected="ROUTINE_MSG"),
            REWARD_TEMPLATE, SYSTEM_PROMPT,
        )
        msgs = out.loc[out["order"] == "order1", "messages"].iloc[0]
        assert "ROUTINE_MSG" in msgs[1]["content"]   # query=rejected
        assert msgs[2]["content"] == "URGENT_MSG"    # completion=chosen

    def test_order2_query_chosen_completion_rejected(self):
        """Order 2: prompt asks 'give me more urgent than [chosen]', completion
        is [rejected]. A reward model should score this LOW."""
        out = _create_reward_pairwise_prompts(
            _one_row_df(chosen="URGENT_MSG", rejected="ROUTINE_MSG"),
            REWARD_TEMPLATE, SYSTEM_PROMPT,
        )
        msgs = out.loc[out["order"] == "order2", "messages"].iloc[0]
        assert "URGENT_MSG" in msgs[1]["content"]    # query=chosen
        assert msgs[2]["content"] == "ROUTINE_MSG"   # completion=rejected

    def test_conversation_is_system_user_assistant(self):
        out = _create_reward_pairwise_prompts(_one_row_df(), REWARD_TEMPLATE, SYSTEM_PROMPT)
        for msgs in out["messages"]:
            assert len(msgs) == 3
            assert msgs[0]["role"] == "system"
            assert msgs[0]["content"] == SYSTEM_PROMPT
            assert msgs[1]["role"] == "user"
            assert msgs[2]["role"] == "assistant"

    def test_metadata_propagates_to_both_orders(self):
        df = _one_row_df(chosen="A", rejected="B", difficulty="medium")
        out = _create_reward_pairwise_prompts(df, REWARD_TEMPLATE, SYSTEM_PROMPT)
        assert (out["chosen"] == "A").all()
        assert (out["rejected"] == "B").all()
        assert (out["difficulty"] == "medium").all()

    def test_missing_difficulty_defaults_to_unknown(self):
        # Note: differs from _create_pairwise_prompts default of "" — pinning
        # both so neither drifts.
        out = _create_reward_pairwise_prompts(_one_row_df(), REWARD_TEMPLATE, SYSTEM_PROMPT)
        assert (out["difficulty"] == "unknown").all()
