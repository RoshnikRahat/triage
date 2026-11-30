#!/usr/bin/env bash
# End-to-end Reddit data preparation pipeline.
#
# Stages:
#   1. Heuristic filter  (notebook — run manually, outputs to HF Hub)
#   2. LLM preprocessing (age → acute → triage filter → triage level)
#   3. Train/dev/test splits (dedup + stratified split)
#   4. Triplet generation (sample triplets + dual-pass LLM ranking)
#   5. Build training data (reward, SFT, and test-pair datasets)
#
# Usage:
#   bash src/data_preparation/data_generation/reddit/run_pipeline.sh
#
# Prerequisites:
#   - hf auth login (or HF_TOKEN in .env)
#   - GPU with enough VRAM for the model in MODEL_CONFIG

set -euo pipefail

source .venv/bin/activate

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_CONFIG="conf/model/generation/qwen3-30B-think-gptq.yaml"
MODEL_CONFIG_NOTHINK="conf/model/generation/qwen3-30B-nothink-gptq.yaml"
EMBEDDING_CONFIG="conf/embedding/sbert_minilm.yaml"
HUB_PREFIX="persist-lab"

# Stage 1 output (from the heuristic filter notebook)
RAW_DATASET="${HUB_PREFIX}/raw_reddit_data_single_comment_v3_all"
RAW_SPLIT="all_data"

# Stage 2: LLM preprocessing
PREPROCESS_HUB="${HUB_PREFIX}/reddit-filtered-all-single-qwen3"

# Stage 3: Splits
SPLITS_HUB="${HUB_PREFIX}/reddit-filtered-splits"

# Stage 4: Triplets
TRIPLETS_HUB="${HUB_PREFIX}/reddit-triplets"
MAX_TRIPLETS=7500
MAX_USAGE=25

# Stage 5: Training data
REWARD_HUB="${HUB_PREFIX}/reddit-reward"
SFT_HUB="${HUB_PREFIX}/reddit-sft"
TEST_HUB="${HUB_PREFIX}/reddit-test-pairs"
FILTERED_PAIRS_HUB="${HUB_PREFIX}/all-filtered-reddit-pairs"
MULTICLASS_OUTPUT="data/processed/multiclass-reddit"
MULTICLASS_HUB="${HUB_PREFIX}/reddit-multiclass-sft"

# Rerank test-inbox (30 messages, 5 per level 1-6) — consumed by src/inference/rerank.
INBOX_HUB="${HUB_PREFIX}/reddit-test-inbox"
INBOX_OUTPUT="data/processed/reddit-test-inbox"

# ── Stage 1: Heuristic filter ───────────────────────────────────────────────
echo "Stage 1: Heuristic Reddit filter (notebook)"
echo "  Run 1_heuristic_reddit_filter.ipynb manually if not already done."
echo "  Expected output: ${RAW_DATASET} (split: ${RAW_SPLIT})"
echo ""

# ── Stage 2: LLM preprocessing ──────────────────────────────────────────────
# echo "Stage 2: LLM preprocessing (age → acute → triage filter → triage level)"
# python -m src.data_preparation.data_generation.reddit.2_reddit_preprocess \
#     --dataset "${RAW_DATASET}" \
#     --split "${RAW_SPLIT}" \
#     --message_col text \
#     --response_col comment \
#     --model_config "${MODEL_CONFIG}" \
#     --push_to_hub "${PREPROCESS_HUB}"

# # ── Stage 3: Train/dev/test splits ──────────────────────────────────────────
# echo ""
# echo "Stage 3: Create train/dev/test splits"
# SBERT_MODEL=$(grep '^model_id:' "${EMBEDDING_CONFIG}" | awk '{print $2}')
# python -m src.data_preparation.data_generation.1_create_splits \
#     --source_dataset "${PREPROCESS_HUB}" \
#     --source_split "${RAW_SPLIT}" \
#     --push_to_hub "${SPLITS_HUB}" \
#     --sbert_model "${SBERT_MODEL}" \
#     --multiclass_output "${MULTICLASS_OUTPUT}" \
#     --multiclass_hub_id "${MULTICLASS_HUB}" \
#     --inbox_output "${INBOX_OUTPUT}" \
#     --inbox_hub_id "${INBOX_HUB}" \
#     --inbox_response_col provider_response \
#     --test_size 0.3

# # ── Stage 4: Triplet generation ─────────────────────────────────────────────
# echo ""
# echo "Stage 4: Triplet generation"
python -m src.data_preparation.data_generation.2_triplet_gen \
    --dataset "${SPLITS_HUB}" \
    --model_config "${MODEL_CONFIG_NOTHINK}" \
    --max_triplets "${MAX_TRIPLETS}" \
    --max_usage "${MAX_USAGE}" \
    --push_to_hub "${TRIPLETS_HUB}"

# # ── Stage 5: Build training data ────────────────────────────────────────────
echo ""
echo "Stage 5: Build reward, SFT, and test-pair datasets"
python -m src.data_preparation.data_generation.3_build_training_data \
    --triplet_dataset "${TRIPLETS_HUB}" \
    --push_reward "${REWARD_HUB}" \
    --push_sft "${SFT_HUB}" \
    --push_test "${TEST_HUB}" \
    --push_filtered_pairs "${FILTERED_PAIRS_HUB}"

echo ""
echo "Pipeline complete."
echo "  Reward:         ${REWARD_HUB}"
echo "  SFT:            ${SFT_HUB}"
echo "  Test pairs:     ${TEST_HUB}"
echo "  Filtered pairs: ${FILTERED_PAIRS_HUB}"
echo "  Test inbox:     ${INBOX_HUB} (local: ${INBOX_OUTPUT})"


# HF_HUB_ENABLE_HF_TRANSFER=1 hf download Qwen/Qwen3.5-27B-GPTQ-Int4 --local-dir /Users/work/Desktop/qwen_35_27B_Int4