#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"

PYTHON="${PYTHON:-python}"
PYTHON_SCRIPT="${PYTHON_SCRIPT:-$SCRIPT_DIR/preprocess_raw_data_postchunk.py}"
INPUT_DIR="${INPUT_DIR:-$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy}"
INPUT_REPR="${INPUT_REPR:-window}"  # window (binned tokens) or ecole (raw per-position depth)
if [[ "$INPUT_REPR" == "ecole" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-$WPCP_DATA_ROOT/finetune/chaisson/ecolepos_1000_rawstats}"
else
  OUTPUT_DIR="${OUTPUT_DIR:-$WPCP_DATA_ROOT/finetune/chaisson/postchunk_3x30_1000_rawstats}"
fi
CHUNK_SIZE="${CHUNK_SIZE:-3}"
Y_BINS="${Y_BINS:-30}"
MAX_TOKENS="${MAX_TOKENS:-1000}"
DRY_RUN="${DRY_RUN:-0}"

args=(
  --input "$INPUT_DIR"
  --output "$OUTPUT_DIR"
  --input_repr "$INPUT_REPR"
  --chunk_size "$CHUNK_SIZE"
  --y_bins "$Y_BINS"
  --max_tokens "$MAX_TOKENS"
)

if [ "$DRY_RUN" = "1" ]; then
  args+=(--dry_run)
fi

"$PYTHON" "$PYTHON_SCRIPT" "${args[@]}"
