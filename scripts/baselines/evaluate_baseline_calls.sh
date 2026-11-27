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
PREDICTIONS_ROOT="${PREDICTIONS_ROOT:-$WPCP_OUTPUT_ROOT/baselines/$BENCHMARK/$TOOL/standard_predictions}"
OUTPUT_CSV="${OUTPUT_CSV:-$WPCP_OUTPUT_ROOT/baselines/$BENCHMARK/$TOOL/metrics_standard.csv}"

PREDICTIONS_DIR="${PREDICTIONS_DIR:-}"  # set to score one prediction folder (no <N>ep folder needed)
RUN_LABEL="${RUN_LABEL:-0}"
FILL_SUMMARY_CSV="${FILL_SUMMARY_CSV:-}"  # optional fill counts per donor (A8)
FILL_ARGS=()
if [[ -n "$FILL_SUMMARY_CSV" ]]; then FILL_ARGS=(--fill_summary_csv "$FILL_SUMMARY_CSV"); fi
if [[ -n "$PREDICTIONS_DIR" ]]; then
  SOURCE_ARGS=(--predictions_dir "$PREDICTIONS_DIR" --run_label "$RUN_LABEL")
else
  SOURCE_ARGS=(--outputs_root "$PREDICTIONS_ROOT")
fi

echo "Evaluate projected baseline predictions"
echo "BENCHMARK:        $BENCHMARK"
echo "TOOL:             $TOOL"
echo "RAW_DATA_DIR:     $RAW_DATA_DIR"
echo "PREDICTIONS_ROOT: $PREDICTIONS_ROOT"
echo "OUTPUT_CSV:       $OUTPUT_CSV"

"$PYTHON" "$REPO_ROOT/src/wpcp/evaluate.py" \
  "${SOURCE_ARGS[@]}" \
  ${FILL_ARGS[@]+"${FILL_ARGS[@]}"} \
  --raw_data_dir "$RAW_DATA_DIR" \
  --output_csv "$OUTPUT_CSV" \
  --round 3 \
  "$@"
