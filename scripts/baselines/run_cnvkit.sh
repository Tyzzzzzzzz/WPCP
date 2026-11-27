#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${WPCP_DATA_ROOT:?Set WPCP_DATA_ROOT to the external wpcp_data folder}"
: "${WPCP_OUTPUT_ROOT:?Set WPCP_OUTPUT_ROOT to the generated output folder}"
: "${BASELINE_BAM_DIR:?Set BASELINE_BAM_DIR to indexed 1000G WES BAM files}"

BENCHMARK="${BENCHMARK:-chaisson}"
CNVKIT="${CNVKIT:-cnvkit.py}"
SAMTOOLS="${SAMTOOLS:-samtools}"
BAM_DIR="${BAM_DIR:-$BASELINE_BAM_DIR}"
REFERENCE_FASTA="${REFERENCE_FASTA-}"
REFERENCE_SAMPLES="${REFERENCE_SAMPLES:-${BASELINE_REFERENCE_SAMPLES:-}}"
# HGSVC3 test arrays come from the GRCh38 rebuild (docs/benchmark_construction.md); Chaisson is unchanged.
if [[ "$BENCHMARK" == "hgsvc3" ]]; then
  DEFAULT_RAW_DATA_DIR="$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy"
else
  DEFAULT_RAW_DATA_DIR="$WPCP_DATA_ROOT/test/$BENCHMARK/raw_labeled_npy"
fi
RAW_DATA_DIR="${RAW_DATA_DIR:-$DEFAULT_RAW_DATA_DIR}"

METHOD="${METHOD:-hybrid}"
SEGMENT_METHOD="${SEGMENT_METHOD:-hmm-germline}"
CALL_METHOD="${CALL_METHOD:-threshold}"
PROCESSES="${PROCESSES:-1}"
FORCE_REFERENCE="${FORCE_REFERENCE:-0}"
FORCE_BATCH="${FORCE_BATCH:-0}"
FORCE_CALLS="${FORCE_CALLS:-0}"
STRICT_BOUNDS="${STRICT_BOUNDS:-0}"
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

RESULT_DIR="${RESULT_DIR:-$WPCP_OUTPUT_ROOT/baselines/$BENCHMARK/cnvkit}"
WORK_DIR="${WORK_DIR:-$RESULT_DIR/work}"
CALLS_DIR="${CALLS_DIR:-$RESULT_DIR/calls}"
REFERENCE_DIR="${REFERENCE_DIR:-$RESULT_DIR/reference}"
REFERENCE_CNN="${REFERENCE_CNN:-$REFERENCE_DIR/${BENCHMARK}_pooled_reference.cnn}"
ACCESS_BED="${ACCESS_BED:-$REFERENCE_DIR/${BENCHMARK}_access.bed}"
TARGET_BED_CNVKIT="${TARGET_BED_CNVKIT:-$REFERENCE_DIR/${BENCHMARK}_targets.cnvkit.bed}"
TEST_SAMPLES="${TEST_SAMPLES:-}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/cnvkit-matplotlib}"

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

read_samples() {
  local path="$1"
  sed -e 's/[[:space:]]*$//' -e '/^$/d' -e '/^#/d' "$path"
}

bam_for_sample() {
  local sample="$1"
  printf '%s/%s.exome.bam\n' "$BAM_DIR" "$sample"
}

find_cns_for_sample() {
  local sample="$1"
  local candidate
  for candidate in \
    "$WORK_DIR/${sample}.cns" \
    "$WORK_DIR/${sample}.exome.cns" \
    "$WORK_DIR/${sample}.exome.call.cns"
  do
    if [[ -s "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  find "$WORK_DIR" -maxdepth 1 -type f \( -name "${sample}*.cns" ! -name "*.call.cns" \) | sort | head -n 1
}

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

if [[ -z "$TEST_SAMPLES" ]]; then
  TEST_SAMPLES="$RESULT_DIR/sample_lists/test_samples.txt"
  make_sample_list_from_raw "$RAW_DATA_DIR" "$TEST_SAMPLES"
fi
if [[ -z "$REFERENCE_SAMPLES" ]]; then
  echo "Set REFERENCE_SAMPLES or BASELINE_REFERENCE_SAMPLES to a newline-delimited reference sample list." >&2
  exit 1
fi
if [[ ! -s "$TARGET_BED" ]]; then
  echo "Target BED not found: $TARGET_BED" >&2
  exit 1
fi

mapfile -t test_samples < <(read_samples "$TEST_SAMPLES")
mapfile -t reference_samples < <(read_samples "$REFERENCE_SAMPLES")

test_bams=()
reference_bams=()
for sample in "${test_samples[@]}"; do
  bam="$(bam_for_sample "$sample")"
  [[ -s "$bam" ]] || { echo "Missing test BAM: $bam" >&2; exit 1; }
  [[ -s "$bam.bai" ]] || { echo "Missing test BAM index: $bam.bai" >&2; exit 1; }
  test_bams+=("$bam")
done
for sample in "${reference_samples[@]}"; do
  bam="$(bam_for_sample "$sample")"
  [[ -s "$bam" ]] || { echo "Missing reference BAM: $bam" >&2; exit 1; }
  [[ -s "$bam.bai" ]] || { echo "Missing reference BAM index: $bam.bai" >&2; exit 1; }
  reference_bams+=("$bam")
done

mkdir -p "$WORK_DIR" "$CALLS_DIR" "$REFERENCE_DIR" "$MPLCONFIGDIR"

first_header="$REFERENCE_DIR/.first_bam_header.sam"
"$SAMTOOLS" view -H "${test_bams[0]}" > "$first_header"
first_chrom="$(awk -F'\t' '$1 == "@SQ" {for (i = 1; i <= NF; i++) if ($i ~ /^SN:/) {print substr($i, 4); exit}}' "$first_header")"
if [[ -z "$first_chrom" ]]; then
  echo "Could not determine BAM chromosome naming from ${test_bams[0]}" >&2
  exit 1
fi

chrom_style="nochr"
if [[ "$first_chrom" == chr* ]]; then
  chrom_style="chr"
fi

awk -v chrom_style="$chrom_style" '
  BEGIN { OFS = "\t" }
  /^#/ || NF < 3 { next }
  {
    if (chrom_style == "chr" && $1 !~ /^chr/) {
      $1 = "chr" $1
    } else if (chrom_style == "nochr") {
      sub(/^chr/, "", $1)
    }
    print
  }
' "$TARGET_BED" > "$TARGET_BED_CNVKIT"

if [[ -n "$REFERENCE_FASTA" && -s "$REFERENCE_FASTA.fai" ]]; then
  bounds_report="$REFERENCE_DIR/${BENCHMARK}_target_bounds_check.txt"
  python - "$REFERENCE_FASTA.fai" "$TARGET_BED_CNVKIT" > "$bounds_report" <<'PY'
import sys
from pathlib import Path
fai = Path(sys.argv[1])
bed = Path(sys.argv[2])
lengths = {}
for line in fai.read_text().splitlines():
    fields = line.split('\t')
    lengths[fields[0]] = int(fields[1])
total = 0
out = 0
examples = []
with bed.open() as handle:
    for line in handle:
        if not line.strip() or line.startswith('#'):
            continue
        chrom, start, end = line.rstrip('\n').split('\t')[:3]
        total += 1
        end = int(end)
        if chrom not in lengths or end > lengths[chrom]:
            out += 1
            if len(examples) < 5:
                examples.append(f'{chrom}:{start}-{end} length={lengths.get(chrom, "missing")}')
print(f'total_targets={total}')
print(f'out_of_fasta_bounds={out}')
for example in examples:
    print(f'example={example}')
PY
  out_of_bounds="$(awk -F= '$1 == "out_of_fasta_bounds" {print $2}' "$bounds_report")"
  if [[ "${out_of_bounds:-0}" != "0" ]]; then
    echo "WARNING: $out_of_bounds targets are outside FASTA bounds. See: $bounds_report" >&2
    if [[ "$STRICT_BOUNDS" == "1" ]]; then
      exit 1
    fi
  fi
fi

echo "Run CNVkit baseline"
echo "REPO_ROOT:         $REPO_ROOT"
echo "BENCHMARK:         $BENCHMARK"
echo "CNVKIT:            $CNVKIT"
echo "BAM_DIR:           $BAM_DIR"
echo "TARGET_BED:        $TARGET_BED"
echo "TARGET_BED_CNVKIT: $TARGET_BED_CNVKIT"
echo "TEST_SAMPLES:      $TEST_SAMPLES"
echo "REFERENCE_SAMPLES: $REFERENCE_SAMPLES"
echo "REFERENCE_FASTA:   ${REFERENCE_FASTA:-<disabled>}"
echo "REFERENCE_CNN:     $REFERENCE_CNN"
echo "WORK_DIR:          $WORK_DIR"
echo "CALLS_DIR:         $CALLS_DIR"
echo "METHOD:            $METHOD"
echo "SEGMENT_METHOD:    $SEGMENT_METHOD"
echo "CALL_METHOD:       $CALL_METHOD"
echo "PROCESSES:         $PROCESSES"

need_batch="$FORCE_BATCH"
if [[ ! -s "$REFERENCE_CNN" || "$FORCE_REFERENCE" == "1" ]]; then
  need_batch="1"
fi
for sample in "${test_samples[@]}"; do
  if [[ -z "$(find_cns_for_sample "$sample")" ]]; then
    need_batch="1"
  fi
done

if [[ "$need_batch" == "1" ]]; then
  if [[ -n "$REFERENCE_FASTA" && ! -s "$ACCESS_BED" ]]; then
    run_cmd "$CNVKIT" access "$REFERENCE_FASTA" -o "$ACCESS_BED"
  fi

  batch_cmd=("$CNVKIT" batch "${test_bams[@]}" --method "$METHOD" --segment-method "$SEGMENT_METHOD" --output-dir "$WORK_DIR")
  if [[ "$PROCESSES" != "0" ]]; then
    batch_cmd+=(--processes "$PROCESSES")
  fi
  if [[ -s "$REFERENCE_CNN" && "$FORCE_REFERENCE" != "1" ]]; then
    batch_cmd+=(--reference "$REFERENCE_CNN")
  else
    batch_cmd+=(--normal "${reference_bams[@]}" --targets "$TARGET_BED_CNVKIT" --output-reference "$REFERENCE_CNN")
    if [[ -n "$REFERENCE_FASTA" ]]; then
      batch_cmd+=(--fasta "$REFERENCE_FASTA")
    fi
    if [[ -s "$ACCESS_BED" ]]; then
      batch_cmd+=(--access "$ACCESS_BED")
    fi
  fi
  run_cmd "${batch_cmd[@]}"
else
  echo "Existing CNVkit batch outputs found; skip batch. Set FORCE_BATCH=1 to rerun."
fi

summary_csv="$RESULT_DIR/cnvkit_call_summary.csv"
if [[ "$DRY_RUN" != "1" ]]; then
  printf 'sample,cns_file,call_file,status\n' > "$summary_csv"
fi

for sample in "${test_samples[@]}"; do
  cns_file="$(find_cns_for_sample "$sample")"
  out_file="$CALLS_DIR/${sample}_cnvkit_calls.cns"
  if [[ -z "$cns_file" && "$DRY_RUN" == "1" ]]; then
    cns_file="$WORK_DIR/${sample}.exome.cns"
  fi
  if [[ -z "$cns_file" ]]; then
    echo "Missing CNVkit segment file for sample: $sample" >&2
    exit 1
  fi
  if [[ -s "$out_file" && "$FORCE_CALLS" != "1" ]]; then
    echo "[$sample] Existing calls found, skip: $out_file"
    status="skipped_existing"
  else
    run_cmd "$CNVKIT" call "$cns_file" --method "$CALL_METHOD" -o "$out_file"
    status="called"
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    printf '%s,%s,%s,%s\n' "$sample" "$cns_file" "$out_file" "$status" >> "$summary_csv"
  fi
done

echo "Saved CNVkit calls: $CALLS_DIR"
if [[ "$DRY_RUN" != "1" ]]; then
  echo "Saved call summary: $summary_csv"
fi
