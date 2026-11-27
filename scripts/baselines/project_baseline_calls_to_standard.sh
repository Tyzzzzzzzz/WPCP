#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT to the external wpcp_data folder}"
: "${WPCP_OUTPUT_ROOT:?Set WPCP_OUTPUT_ROOT to the generated output folder}"

PYTHON="${PYTHON:-python}"
BENCHMARK="${BENCHMARK:-chaisson}"
TOOL="${TOOL:-exomedepth}"
# HGSVC3 test arrays come from the GRCh38 rebuild (docs/benchmark_construction.md); Chaisson is unchanged.
if [[ "$BENCHMARK" == "hgsvc3" ]]; then
  DEFAULT_RAW_DATA_DIR="$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy"
else
  DEFAULT_RAW_DATA_DIR="$WPCP_DATA_ROOT/test/$BENCHMARK/raw_labeled_npy"
fi
RAW_DATA_DIR="${RAW_DATA_DIR:-$DEFAULT_RAW_DATA_DIR}"
CALLS_DIR="${CALLS_DIR:-$WPCP_OUTPUT_ROOT/baselines/$BENCHMARK/$TOOL/calls}"
PREDICTIONS_ROOT="${PREDICTIONS_ROOT:-$WPCP_OUTPUT_ROOT/baselines/$BENCHMARK/$TOOL/standard_predictions}"
EPOCH_DIR_NAME="${EPOCH_DIR_NAME:-baseline_1ep}"
OUTPUT_DIR="$PREDICTIONS_ROOT/$EPOCH_DIR_NAME"
SUMMARY_CSV="${SUMMARY_CSV:-$WPCP_OUTPUT_ROOT/baselines/$BENCHMARK/$TOOL/projection_summary.csv}"
SCRIPT="$REPO_ROOT/src/baselines/project_cnv_calls_to_standard.py"

echo "Project baseline calls to standard prediction CSVs"
echo "BENCHMARK:    $BENCHMARK"
echo "TOOL:         $TOOL"
echo "RAW_DATA_DIR: $RAW_DATA_DIR"
echo "CALLS_DIR:    $CALLS_DIR"
echo "OUTPUT_DIR:   $OUTPUT_DIR"
echo "SUMMARY_CSV:  $SUMMARY_CSV"

"$PYTHON" "$SCRIPT" \
  --tool "$TOOL" \
  --raw_data_dir "$RAW_DATA_DIR" \
  --calls_dir "$CALLS_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --summary_csv "$SUMMARY_CSV" \
  "$@"
