#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_OUTPUT_ROOT:?Set WPCP_OUTPUT_ROOT}"
: "${RAW_DATA_DIR:?Set RAW_DATA_DIR to raw *_labeled_data.npy files}"

PYTHON="${PYTHON:-python}"
OUTPUTS_ROOT="${OUTPUTS_ROOT:-$WPCP_OUTPUT_ROOT/predictions/ecole}"
OUTPUT_CSV="${OUTPUT_CSV:-$WPCP_OUTPUT_ROOT/metrics/ecole.csv}"

PREDICTIONS_DIR="${PREDICTIONS_DIR:-}"  # set to score one prediction folder (no <N>ep folder needed)
RUN_LABEL="${RUN_LABEL:-0}"           # written to the ep column with PREDICTIONS_DIR
FILL_SUMMARY_CSV="${FILL_SUMMARY_CSV:-}"  # optional fill counts per donor (A8)
FILL_ARGS=()
if [[ -n "$FILL_SUMMARY_CSV" ]]; then FILL_ARGS=(--fill_summary_csv "$FILL_SUMMARY_CSV"); fi
if [[ -n "$PREDICTIONS_DIR" ]]; then
  SOURCE_ARGS=(--predictions_dir "$PREDICTIONS_DIR" --run_label "$RUN_LABEL")
else
  SOURCE_ARGS=(--outputs_root "$OUTPUTS_ROOT")
fi

mkdir -p "$(dirname "$OUTPUT_CSV")"

exec "$PYTHON" -u "$REPO_ROOT/src/baselines/ecole/evaluate.py" \
  "${SOURCE_ARGS[@]}" \
  ${FILL_ARGS[@]+"${FILL_ARGS[@]}"} \
  --raw_data_dir "$RAW_DATA_DIR" \
  --output_csv "$OUTPUT_CSV"
