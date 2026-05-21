#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${INPUTS:?Set INPUTS to comma-separated metric CSV paths}"
: "${LABELS:?Set LABELS to comma-separated plot labels}"
: "${EPOCH:?Set EPOCH to the epoch number to plot}"

PYTHON="${PYTHON:-python}"
OUTPUT="${OUTPUT:-metric_bars.png}"
IFS=',' read -r -a INPUT_ARRAY <<< "$INPUTS"
IFS=',' read -r -a LABEL_ARRAY <<< "$LABELS"

exec "$PYTHON" "$REPO_ROOT/src/wpcp/plot_metric_bars.py" \
  --inputs "${INPUT_ARRAY[@]}" \
  --labels "${LABEL_ARRAY[@]}" \
  --epoch "$EPOCH" \
  --output "$OUTPUT"
