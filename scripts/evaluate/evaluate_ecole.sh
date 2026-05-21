#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_OUTPUT_ROOT:?Set WPCP_OUTPUT_ROOT}"
: "${RAW_DATA_DIR:?Set RAW_DATA_DIR to raw *_labeled_data.npy files}"

PYTHON="${PYTHON:-python}"
OUTPUTS_ROOT="${OUTPUTS_ROOT:-$WPCP_OUTPUT_ROOT/predictions/ecole}"
OUTPUT_CSV="${OUTPUT_CSV:-$WPCP_OUTPUT_ROOT/metrics/ecole.csv}"

mkdir -p "$(dirname "$OUTPUT_CSV")"

exec "$PYTHON" -u "$REPO_ROOT/src/baselines/ecole/evaluate.py" \
  --outputs_root "$OUTPUTS_ROOT" \
  --raw_data_dir "$RAW_DATA_DIR" \
  --output_csv "$OUTPUT_CSV"
