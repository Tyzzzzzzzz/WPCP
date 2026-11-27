#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT to the external wpcp_data folder}"
: "${WPCP_OUTPUT_ROOT:?Set WPCP_OUTPUT_ROOT to the generated output folder}"
: "${BASELINE_BAM_DIR:?Set BASELINE_BAM_DIR to indexed 1000G WES BAM files}"

BENCHMARK="${BENCHMARK:-chaisson}"
RSCRIPT="${RSCRIPT:-Rscript}"
R_SCRIPT="${R_SCRIPT:-$REPO_ROOT/src/baselines/exomedepth/run_exomedepth.R}"
BAM_DIR="${BAM_DIR:-$BASELINE_BAM_DIR}"
# Use ${VAR-default}, not ${VAR:-default}, so REFERENCE_FASTA="" disables
# ExomeDepth GC-content extraction for target BEDs with boundary issues.
REFERENCE_FASTA="${REFERENCE_FASTA-}"
REFERENCE_SAMPLES="${REFERENCE_SAMPLES:-${BASELINE_REFERENCE_SAMPLES:-}}"
# HGSVC3 test arrays come from the GRCh38 rebuild (docs/benchmark_construction.md); Chaisson is unchanged.
if [[ "$BENCHMARK" == "hgsvc3" ]]; then
  DEFAULT_RAW_DATA_DIR="$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy"
else
  DEFAULT_RAW_DATA_DIR="$WPCP_DATA_ROOT/test/$BENCHMARK/raw_labeled_npy"
fi
RAW_DATA_DIR="${RAW_DATA_DIR:-$DEFAULT_RAW_DATA_DIR}"

MIN_MAPQ="${MIN_MAPQ:-20}"
READ_WIDTH="${READ_WIDTH:-300}"
TRANSITION_PROBABILITY="${TRANSITION_PROBABILITY:-1e-4}"
EXPECTED_CNV_LENGTH="${EXPECTED_CNV_LENGTH:-50000}"
CHROMOSOMES="${CHROMOSOMES:-all}"
SAMPLE_SEX_METADATA="${SAMPLE_SEX_METADATA:-}"
SUBSET_FOR_SPEED="${SUBSET_FOR_SPEED:-0}"
FORCE_COUNTS="${FORCE_COUNTS:-0}"
FORCE_CALLS="${FORCE_CALLS:-0}"
DRY_RUN="${DRY_RUN:-0}"

case "$BENCHMARK" in
  chaisson)
    TARGET_BED="${TARGET_BED:-$WPCP_DATA_ROOT/reference/chaisson/hglft_genome_64dc_dcbaa0.bed}"
    ;;
  hgsvc3)
    TARGET_BED="${TARGET_BED:-$WPCP_DATA_ROOT/reference/hgsvc3/grch38/hglft_genome_64dc_dcbaa0.bed}"
    ;;
  *)
    echo "BENCHMARK must be chaisson or hgsvc3. Got: $BENCHMARK" >&2
    exit 1
    ;;
esac

RESULT_DIR="${RESULT_DIR:-$WPCP_OUTPUT_ROOT/baselines/$BENCHMARK/exomedepth}"
CALLS_DIR="${CALLS_DIR:-$RESULT_DIR/calls}"
COUNTS_RDS="${COUNTS_RDS:-$RESULT_DIR/read_counts/${BENCHMARK}_exomedepth_counts.rds}"
FORMULA="${FORMULA:-}"
TEST_SAMPLES="${TEST_SAMPLES:-}"

make_sample_list_from_raw() {
  local raw_dir="$1"
  local out_file="$2"
  python - "$raw_dir" "$out_file" <<'PY'
from pathlib import Path
import sys
raw_dir = Path(sys.argv[1])
out_file = Path(sys.argv[2])
paths = sorted(raw_dir.glob('*_labeled_data.npy'))
if not paths:
    raise SystemExit(f'No *_labeled_data.npy files found under {raw_dir}')
out_file.parent.mkdir(parents=True, exist_ok=True)
out_file.write_text('\n'.join(path.name.removesuffix('_labeled_data.npy') for path in paths) + '\n')
PY
}

if [[ -z "$TEST_SAMPLES" ]]; then
  TEST_SAMPLES="$RESULT_DIR/sample_lists/test_samples.txt"
  make_sample_list_from_raw "$RAW_DATA_DIR" "$TEST_SAMPLES"
fi
if [[ -z "$REFERENCE_SAMPLES" ]]; then
  echo "Set REFERENCE_SAMPLES or BASELINE_REFERENCE_SAMPLES to a newline-delimited reference sample list." >&2
  exit 1
fi

mkdir -p "$CALLS_DIR" "$(dirname "$COUNTS_RDS")"

if [[ ! -s "$TARGET_BED" ]]; then
  echo "Target BED not found: $TARGET_BED" >&2
  exit 1
fi

cmd=(
  "$RSCRIPT" "$R_SCRIPT"
  --benchmark "$BENCHMARK"
  --target_bed "$TARGET_BED"
  --test_samples "$TEST_SAMPLES"
  --reference_samples "$REFERENCE_SAMPLES"
  --bam_dir "$BAM_DIR"
  --calls_dir "$CALLS_DIR"
  --counts_rds "$COUNTS_RDS"
  --reference_fasta "$REFERENCE_FASTA"
  --min_mapq "$MIN_MAPQ"
  --read_width "$READ_WIDTH"
  --transition_probability "$TRANSITION_PROBABILITY"
  --expected_cnv_length "$EXPECTED_CNV_LENGTH"
  --chromosomes "$CHROMOSOMES"
  --subset_for_speed "$SUBSET_FOR_SPEED"
  --force_counts "$FORCE_COUNTS"
  --force_calls "$FORCE_CALLS"
  --dry_run "$DRY_RUN"
)

if [[ -n "$SAMPLE_SEX_METADATA" ]]; then
  cmd+=(--sample_sex_metadata "$SAMPLE_SEX_METADATA")
fi
if [[ -n "$FORMULA" ]]; then
  cmd+=(--formula "$FORMULA")
fi

echo "Run ExomeDepth baseline"
echo "REPO_ROOT:              $REPO_ROOT"
echo "BENCHMARK:              $BENCHMARK"
echo "BAM_DIR:                $BAM_DIR"
echo "TARGET_BED:             $TARGET_BED"
echo "TEST_SAMPLES:           $TEST_SAMPLES"
echo "REFERENCE_SAMPLES:      $REFERENCE_SAMPLES"
echo "REFERENCE_FASTA:        ${REFERENCE_FASTA:-<disabled>}"
echo "CALLS_DIR:              $CALLS_DIR"
echo "COUNTS_RDS:             $COUNTS_RDS"
echo "CHROMOSOMES:            $CHROMOSOMES"

"${cmd[@]}" "$@"
