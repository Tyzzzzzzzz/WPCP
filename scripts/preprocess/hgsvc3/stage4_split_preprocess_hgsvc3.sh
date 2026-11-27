#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"
HGSVC3_ROOT="${WPCP_HGSVC3_ROOT:-$WPCP_DATA_ROOT/reference/hgsvc3}"

PYTHON="${PYTHON:-python}"
PYTHON_SCRIPT="${PYTHON_SCRIPT:-$SCRIPT_DIR/stage4_split_preprocess_hgsvc3.py}"
RAW_DIR="${RAW_DIR:-$HGSVC3_ROOT/Raw_Data}"
FINETUNE_SAMPLES="${FINETUNE_SAMPLES:-$HGSVC3_ROOT/split_finetune_samples.txt}"
TEST_SAMPLES="${TEST_SAMPLES:-$HGSVC3_ROOT/split_test_samples.txt}"
FINETUNE_OUTPUT="${FINETUNE_OUTPUT:-$HGSVC3_ROOT/Finetune_ecole_frontpad}"
TEST_OUTPUT="${TEST_OUTPUT:-$HGSVC3_ROOT/Test_ecole_frontpad}"
SUMMARY="${SUMMARY:-$HGSVC3_ROOT/split_preprocess_summary.csv}"
MAX_LEN="${MAX_LEN:-1000}"
DRY_RUN="${DRY_RUN:-0}"

args=(
  --raw_dir "$RAW_DIR"
  --finetune_samples "$FINETUNE_SAMPLES"
  --test_samples "$TEST_SAMPLES"
  --finetune_output "$FINETUNE_OUTPUT"
  --test_output "$TEST_OUTPUT"
  --summary "$SUMMARY"
  --max_len "$MAX_LEN"
)

if [[ "$DRY_RUN" == "1" ]]; then
  args+=(--dry_run)
fi

"$PYTHON" "$PYTHON_SCRIPT" "${args[@]}"
