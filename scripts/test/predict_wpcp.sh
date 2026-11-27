#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"
: "${WPCP_OUTPUT_ROOT:?Set WPCP_OUTPUT_ROOT}"
: "${MODEL_PATH:?Set MODEL_PATH to a WPCP checkpoint}"

PYTHON="${PYTHON:-python}"
TEST_DATASET="${TEST_DATASET:-$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy}"
PREDICTION_DIR="${PREDICTION_DIR:-$WPCP_OUTPUT_ROOT/predictions/wpcp}"
CS="${CS:-3}"
YB="${YB:-30}"
MAX_TOKENS="${MAX_TOKENS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
if [ -z "${MODEL_VARIANT:-}" ]; then
  case "$MODEL_PATH" in
    # CLIP-initialised checkpoints are ordinary CNVcaller models after fine-tuning
    *clipped*|*clip_pretrained*) MODEL_VARIANT="cnvcaller" ;;
    *) MODEL_VARIANT="cnvcaller" ;;
  esac
fi

# Model switches (A5): must match training (predict.py checks run_config.json next to the checkpoint).
TOKENIZER="${TOKENIZER:-cnn}"
INPUT_REPR="${INPUT_REPR:-window}"
INCLUDE_EXTREME="${INCLUDE_EXTREME:-1}"
SWITCH_ARGS=(--tokenizer "$TOKENIZER" --input_repr "$INPUT_REPR")
if [[ "$INCLUDE_EXTREME" != "0" ]]; then SWITCH_ARGS+=(--include_extreme); fi

mkdir -p "$PREDICTION_DIR"

SEED="${SEED:-}"  # optional; passed as --seed only when set
SEED_ARGS=()
if [[ -n "$SEED" ]]; then SEED_ARGS=(--seed "$SEED"); fi

exec "$PYTHON" -u "$REPO_ROOT/src/wpcp/predict.py" \
  --model "$MODEL_PATH" \
  --model_variant "$MODEL_VARIANT" \
  --input "$TEST_DATASET" \
  --output "$PREDICTION_DIR" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --chunk_size "$CS" \
  --y_bins "$YB" \
  --preprocess_mode postchunk \
  --max_tokens "$MAX_TOKENS" \
  "${SWITCH_ARGS[@]}" \
  ${SEED_ARGS[@]+"${SEED_ARGS[@]}"}
