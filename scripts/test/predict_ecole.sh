#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"
: "${WPCP_OUTPUT_ROOT:?Set WPCP_OUTPUT_ROOT}"
: "${MODEL_PATH:?Set MODEL_PATH to an ECOLE checkpoint}"

PYTHON="${PYTHON:-python}"
TEST_DATASET="${TEST_DATASET:-$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy}"
PREDICTION_DIR="${PREDICTION_DIR:-$WPCP_OUTPUT_ROOT/predictions/ecole}"
STATS_PATH="${STATS_PATH:-$REPO_ROOT/src/baselines/ecole/ecole_stats.txt}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"

mkdir -p "$PREDICTION_DIR"

SEED="${SEED:-}"  # optional; passed as --seed only when set
SEED_ARGS=()
if [[ -n "$SEED" ]]; then SEED_ARGS=(--seed "$SEED"); fi

exec "$PYTHON" -u "$REPO_ROOT/src/baselines/ecole/predict.py" \
  --model "$MODEL_PATH" \
  --input "$TEST_DATASET" \
  --output "$PREDICTION_DIR" \
  --stats_path "$STATS_PATH" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  ${SEED_ARGS[@]+"${SEED_ARGS[@]}"}
