#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"
PYTHON="${PYTHON:-python}"
PYTHON_SCRIPT="${PYTHON_SCRIPT:-$SCRIPT_DIR/preprocess_raw_data.py}"
INPUT_DIR="${INPUT_DIR:-$WPCP_DATA_ROOT/finetune/chaisson/raw_labeled_npy}"
OUTPUT_DIR="${OUTPUT_DIR:-$WPCP_DATA_ROOT/finetune/chaisson/class_dataset_frontpad}"

"$PYTHON" "$PYTHON_SCRIPT" \
    --input "$INPUT_DIR" \
    --output "$OUTPUT_DIR"
