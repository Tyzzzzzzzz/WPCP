#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT}"
: "${WPCP_OUTPUT_ROOT:?Set WPCP_OUTPUT_ROOT}"

PYTHON="${PYTHON:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
EXP_NAME="${EXP_NAME:-paired_omics_clip}"
PAIRS_JSON="${PAIRS_JSON:-$WPCP_DATA_ROOT/paired_wes_wgs_rds/wes_wgs_sample_overlap.json}"
WES_ROOT="${WES_ROOT:-$WPCP_DATA_ROOT/paired_wes_wgs_rds/wes_phase3_1kg}"
WGS_ROOT="${WGS_ROOT:-$WPCP_DATA_ROOT/paired_wes_wgs_rds/wgs_on_exome_targets}"
LOG_ROOT="${LOG_ROOT:-$WPCP_OUTPUT_ROOT/clip_pretrain}"

# Default learning rate 5e-5 matches the reported run (optimiser state of epoch3.pt).
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$REPO_ROOT/src/pretraining/clip${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON" -m torch.distributed.run --nproc_per_node "$NPROC_PER_NODE" \
  --module open_clip_train.main -- \
  --dataset-type paired_omics_npy \
  --model CNV-Dual-Performer-2048 \
  --paired-omics-pairs-json "$PAIRS_JSON" \
  --paired-omics-wes-root "$WES_ROOT" \
  --paired-omics-wgs-root "$WGS_ROOT" \
  --paired-omics-y-bins 64 \
  --paired-omics-max-len 2048 \
  --batch-size "${BATCH_SIZE:-64}" \
  --lr "${LEARNING_RATE:-5e-5}" \
  --warmup "${WARMUP:-1000}" \
  --wd "${WEIGHT_DECAY:-0.2}" \
  --epochs "${EPOCHS:-3}" \
  --workers "${NUM_WORKERS:-4}" \
  --precision "${PRECISION:-amp}" \
  --local-loss \
  --gather-with-grad \
  --logs "$LOG_ROOT" \
  --name "$EXP_NAME" \
  --save-most-recent

