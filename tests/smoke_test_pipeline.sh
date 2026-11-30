#!/usr/bin/env bash
# Smoke-test the full data generation pipeline on a small synthetic dataset.
#
# Runs all 3 stages on 36 synthetic samples (6 per triage level):
#   1. Splits + multiclass SFT (message-only and EHR+message)
#   2. Triplet generation (real LLM ranking via vLLM)
#   3. Build training data — reward, SFT, test pairs (message-only and EHR)
#
# All outputs go to debug/smoke_test/<stage>/ for manual inspection.
#
# Usage:
#   bash tests/smoke_test_pipeline.sh
#
# Prerequisites:
#   - GPU with enough VRAM for the model in MODEL_CONFIG
#   - sentence-transformers installed (for SBERT dedup)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_CONFIG="conf/model/generation/qwen3-32B-nothink.yaml"
EMBEDDING_CONFIG="conf/embedding/sbert_minilm.yaml"
OUTPUT_ROOT="debug/smoke_test"

# Input dataset — 36 synthetic samples, 6 per triage level (1-6)
# Columns: message, provider_response, ehr, triage_level
SOURCE_DATASET="demo_data/inbox_unit_test_36"

# Column names
MESSAGE_COL="message"
COMMENT_COL="provider_response"
EHR_COL="ehr"

# Stage outputs
SPLITS_OUTPUT="${OUTPUT_ROOT}/splits"
MULTICLASS_OUTPUT="${OUTPUT_ROOT}/multiclass-message-only"
MULTICLASS_EHR_OUTPUT="${OUTPUT_ROOT}/multiclass-ehr"
TRIPLETS_OUTPUT="${OUTPUT_ROOT}/triplets"
REWARD_OUTPUT="${OUTPUT_ROOT}/reward-message-only"
SFT_OUTPUT="${OUTPUT_ROOT}/sft-message-only"
TEST_OUTPUT="${OUTPUT_ROOT}/test-pairs-message-only"
REWARD_EHR_OUTPUT="${OUTPUT_ROOT}/reward-ehr"
SFT_EHR_OUTPUT="${OUTPUT_ROOT}/sft-ehr"
TEST_EHR_OUTPUT="${OUTPUT_ROOT}/test-pairs-ehr"

MAX_TRIPLETS=50
MAX_USAGE=5

# ── Clean previous run ──────────────────────────────────────────────────────
if [ -d "${OUTPUT_ROOT}" ]; then
    echo "Cleaning previous run at ${OUTPUT_ROOT}/"
    rm -rf "${OUTPUT_ROOT}"
fi

# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: Train/dev/test splits + multiclass SFT
# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "══ Stage 1: Splits + Multiclass SFT ══"
SBERT_MODEL=$(grep '^model_id:' "${EMBEDDING_CONFIG}" | awk '{print $2}')
python -m src.data_preparation.data_generation.1_create_splits \
    --source_dataset "${SOURCE_DATASET}" \
    --message_col "${MESSAGE_COL}" \
    --output_path "${SPLITS_OUTPUT}" \
    --sbert_model "${SBERT_MODEL}" \
    --multiclass_output "${MULTICLASS_OUTPUT}" \
    --multiclass_ehr_output "${MULTICLASS_EHR_OUTPUT}" \
    --ehr_col "${EHR_COL}" \
    --test_size 0.4

# ══════════════════════════════════════════════════════════════════════════════
# Stage 2: Triplet generation (real LLM ranking)
# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "══ Stage 2: Triplet Generation ══"
python -m src.data_preparation.data_generation.2_triplet_gen \
    --dataset "${SPLITS_OUTPUT}" \
    --text_col "${MESSAGE_COL}" \
    --comment_col "${COMMENT_COL}" \
    --model_config "${MODEL_CONFIG}" \
    --max_triplets "${MAX_TRIPLETS}" \
    --max_usage "${MAX_USAGE}" \
    --output_path "${TRIPLETS_OUTPUT}" \
    --ehr_col "${EHR_COL}"

# ══════════════════════════════════════════════════════════════════════════════
# Stage 3: Build training data (reward, SFT, test pairs — message-only + EHR)
# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "══ Stage 3: Build Training Data ══"
python -m src.data_preparation.data_generation.3_build_training_data \
    --triplet_dataset "${TRIPLETS_OUTPUT}" \
    --output_reward "${REWARD_OUTPUT}" \
    --output_sft "${SFT_OUTPUT}" \
    --output_test "${TEST_OUTPUT}" \
    --output_reward_ehr "${REWARD_EHR_OUTPUT}" \
    --output_sft_ehr "${SFT_EHR_OUTPUT}" \
    --output_test_ehr "${TEST_EHR_OUTPUT}"

# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "Smoke test complete. All outputs under ${OUTPUT_ROOT}/:"
echo "═══════════════════════════════════════════════════════════════"
echo "  Splits:              ${SPLITS_OUTPUT}"
echo "  Multiclass:          ${MULTICLASS_OUTPUT}"
echo "  Multiclass EHR:      ${MULTICLASS_EHR_OUTPUT}"
echo "  Triplets:            ${TRIPLETS_OUTPUT}"
echo "  Reward:              ${REWARD_OUTPUT}"
echo "  Reward EHR:          ${REWARD_EHR_OUTPUT}"
echo "  SFT:                 ${SFT_OUTPUT}"
echo "  SFT EHR:             ${SFT_EHR_OUTPUT}"
echo "  Test pairs:          ${TEST_OUTPUT}"
echo "  Test pairs EHR:      ${TEST_EHR_OUTPUT}"
