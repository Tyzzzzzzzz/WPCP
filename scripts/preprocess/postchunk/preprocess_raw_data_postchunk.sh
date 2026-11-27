#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"

PYTHON="${PYTHON:-python}"
PYTHON_SCRIPT="${PYTHON_SCRIPT:-$SCRIPT_DIR/preprocess_raw_data_postchunk.py}"
INPUT_DIR="${INPUT_DIR:-$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy}"
# Default OUTPUT_DIR: next to INPUT_DIR, named postchunk_{CHUNK_SIZE}x{Y_BINS}_{MAX_TOKENS}_rawstats
# (or ecolepos_1000_rawstats with INPUT_REPR=ecole); chosen by the Python script.
OUTPUT_DIR="${OUTPUT_DIR:-}"
INPUT_REPR="${INPUT_REPR:-window}"
CHUNK_SIZE="${CHUNK_SIZE:-3}"
Y_BINS="${Y_BINS:-30}"
MAX_TOKENS="${MAX_TOKENS:-1000}"
DRY_RUN="${DRY_RUN:-0}"

args=(
  --input "$INPUT_DIR"
  --input_repr "$INPUT_REPR"
  --chunk_size "$CHUNK_SIZE"
  --y_bins "$Y_BINS"
  --max_tokens "$MAX_TOKENS"
)

if [ -n "$OUTPUT_DIR" ]; then
  args+=(--output "$OUTPUT_DIR")
fi

if [ "$DRY_RUN" = "1" ]; then
  args+=(--dry_run)
fi

"$PYTHON" "$PYTHON_SCRIPT" "${args[@]}"
