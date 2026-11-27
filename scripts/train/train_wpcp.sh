#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"
: "${WPCP_MODEL_ROOT:?Set WPCP_MODEL_ROOT}"

PYTHON="${PYTHON:-python}"
TRAIN_DATASET="${TRAIN_DATASET:-$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats}"
OUTPUT_DIR="${OUTPUT_DIR:-$WPCP_MODEL_ROOT/wpcp}"
RUN_TAG="${RUN_TAG:-wpcp-chaisson}"
CS="${CS:-3}"
YB="${YB:-30}"
MAX_TOKENS="${MAX_TOKENS:-1000}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
# Model switches (A5): TOKENIZER=cnn|linear, INPUT_REPR=window|ecole, INCLUDE_EXTREME=1|0, YB may be "none".
TOKENIZER="${TOKENIZER:-cnn}"
INPUT_REPR="${INPUT_REPR:-window}"
INCLUDE_EXTREME="${INCLUDE_EXTREME:-1}"
DEFAULT_CONFIG_TAG="postchunk${MAX_TOKENS}_${CS}x${YB}y"
[[ "$TOKENIZER" == "linear" ]] && DEFAULT_CONFIG_TAG="${DEFAULT_CONFIG_TAG}_lin"
[[ "$INPUT_REPR" == "ecole" ]] && DEFAULT_CONFIG_TAG="${DEFAULT_CONFIG_TAG}_ecoleinput"
[[ "$INCLUDE_EXTREME" == "0" ]] && DEFAULT_CONFIG_TAG="${DEFAULT_CONFIG_TAG}_nostats"
CONFIG_TAG="${CONFIG_TAG:-$DEFAULT_CONFIG_TAG}"
SWITCH_ARGS=(--tokenizer "$TOKENIZER" --input_repr "$INPUT_REPR")
if [[ "$INCLUDE_EXTREME" != "0" ]]; then SWITCH_ARGS+=(--include_extreme); fi

mkdir -p "$OUTPUT_DIR"

SEED="${SEED:-}"  # optional; passed as --seed only when set
SEED_ARGS=()
if [[ -n "$SEED" ]]; then SEED_ARGS=(--seed "$SEED"); fi

exec "$PYTHON" -u "$REPO_ROOT/src/wpcp/train.py" \
  --input "$TRAIN_DATASET" \
  --output "$OUTPUT_DIR/$RUN_TAG/$CONFIG_TAG" \
  --learning_rate "$LEARNING_RATE" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --chunk_size "$CS" \
  --y_bins "$YB" \
  --input_format postchunk_cached \
  --max_tokens "$MAX_TOKENS" \
  --config_tag "$CONFIG_TAG" \
  "${SWITCH_ARGS[@]}" \
  ${SEED_ARGS[@]+"${SEED_ARGS[@]}"}
