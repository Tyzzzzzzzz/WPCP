#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"
: "${WPCP_MODEL_ROOT:?Set WPCP_MODEL_ROOT}"
: "${ECOLE_BASE_MODEL:?Set ECOLE_BASE_MODEL to the base ECOLE checkpoint}"

PYTHON="${PYTHON:-python}"
TRAIN_DATASET="${TRAIN_DATASET:-$WPCP_DATA_ROOT/finetune/chaisson/class_dataset_frontpad}"
OUTPUT_DIR="${OUTPUT_DIR:-$WPCP_MODEL_ROOT/ecole_ft}"
RUN_TAG="${RUN_TAG:-ecole-ft-chaisson}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
STATS_PATH="${STATS_PATH:-$REPO_ROOT/src/baselines/ecole/ecole_stats.txt}"

mkdir -p "$OUTPUT_DIR/$RUN_TAG"

SEED="${SEED:-}"  # optional; passed as --seed only when set
SEED_ARGS=()
if [[ -n "$SEED" ]]; then SEED_ARGS=(--seed "$SEED"); fi

exec "$PYTHON" -u "$REPO_ROOT/src/baselines/ecole/train_ecole_ft.py" \
  --input "$TRAIN_DATASET" \
  --output "$OUTPUT_DIR/$RUN_TAG" \
  --base_model "$ECOLE_BASE_MODEL" \
  --stats_path "$STATS_PATH" \
  --epochs "$EPOCHS" \
  --learning_rate "$LEARNING_RATE" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  ${SEED_ARGS[@]+"${SEED_ARGS[@]}"}
