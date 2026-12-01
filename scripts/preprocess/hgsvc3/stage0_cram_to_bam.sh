#!/usr/bin/env bash
# Stage 0b (alignments): convert the CRAMs listed in a manifest to indexed BAMs.
# Manifests: `configs/hgsvc3_grch38_exome_crams.tsv` (HGSVC3 build, 32 donors) and
#            `configs/chaisson_grch38_exome_crams.tsv` (Chaisson baselines, 8 donors).
# Environment: hgsvc3_build (samtools 1.21). See docs/benchmark_construction.md.
#
#   MANIFEST    manifest TSV (default configs/hgsvc3_grch38_exome_crams.tsv)
#   ALIGN_ROOT  alignment root (required): reads $ALIGN_ROOT/cram/, writes $ALIGN_ROOT/bam/<S>.exome.bam
#   REF         GRCh38_full_analysis_set_plus_decoy_hla.fa (default $ALIGN_ROOT/reference/...)
#   THREADS     samtools threads per sample (default 8)
#   JOBS        samples in parallel (default 2)
#
# <S>.exome.bam is the name the baseline wrappers expect (BASELINE_BAM_DIR=$ALIGN_ROOT/bam).
# Checks per sample (written to $ALIGN_ROOT/bam/checks/<S>.tsv): samtools quickcheck, and the total of
# `samtools idxstats` columns 3 + 4 must be equal for CRAM and BAM. A BAM that exists and passes is
# skipped. CRAMs are never deleted.
# $ALIGN_ROOT/bam/bam_check.tsv collects the checks of every sample converted under this ALIGN_ROOT, from
# any manifest, sorted by sample. The exit code covers only the samples of the current manifest.
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/../../.." && pwd)"

export MANIFEST="${MANIFEST:-$REPO_ROOT/configs/hgsvc3_grch38_exome_crams.tsv}"
export THREADS="${THREADS:-8}"
export JOBS="${JOBS:-2}"
export SAMTOOLS="${SAMTOOLS:-samtools}"
export REQUIRED_SAMTOOLS="${REQUIRED_SAMTOOLS:-1.21}"

manifest_rows() { awk -F'\t' '!/^#/ && $1 != "sample" && NF >= 7' "$MANIFEST"; }

total_reads() {  # mapped + unmapped from idxstats; a CRAM is read through, so it gets the reference
  local ref_args=()
  [[ "$1" == *.cram ]] && ref_args=(--input-fmt-option "reference=$REF")
  "$SAMTOOLS" idxstats ${ref_args[@]+"${ref_args[@]}"} "$1" | awk -F'\t' '{s += $3 + $4} END {printf "%d\n", s}'
}

check_sample() {  # sample cram bam -> writes checks/<S>.tsv, returns 0 if passed
  local sample="$1" cram="$2" bam="$3" cram_reads bam_reads equal bam_gb
  if ! "$SAMTOOLS" quickcheck "$bam"; then
    printf '%s\tNA\tNA\tno (quickcheck failed)\tNA\n' "$sample" > "$ALIGN_ROOT/bam/checks/$sample.tsv"
    return 1
  fi
  if [[ ! -s "$bam.bai" ]]; then
    printf '%s\tNA\tNA\tno (index missing)\tNA\n' "$sample" > "$ALIGN_ROOT/bam/checks/$sample.tsv"
    return 1
  fi
  cram_reads="$(total_reads "$cram")" || return 1
  bam_reads="$(total_reads "$bam")" || return 1
  equal="no"; [[ "$cram_reads" == "$bam_reads" ]] && equal="yes"
  bam_gb="$(awk -v b="$(wc -c < "$bam")" 'BEGIN {printf "%.2f", b / 1e9}')"
  printf '%s\t%s\t%s\t%s\t%s\n' "$sample" "$cram_reads" "$bam_reads" "$equal" "$bam_gb" > "$ALIGN_ROOT/bam/checks/$sample.tsv"
  [[ "$equal" == "yes" ]]
}

convert_sample() {  # sample
  local sample="$1" cram_file cram bam
  cram_file="$(manifest_rows | awk -F'\t' -v s="$sample" '$1 == s {print $4}')"
  cram="$ALIGN_ROOT/cram/$cram_file"
  bam="$ALIGN_ROOT/bam/$sample.exome.bam"
  [[ -s "$cram" ]] || { echo "CRAM missing for $sample: $cram" >&2; return 1; }
  if [[ -s "$bam" ]] && check_sample "$sample" "$cram" "$bam" 2>/dev/null; then
    echo "$sample: BAM present and checked, skipped"
    return 0
  fi
  echo "$sample: converting $cram_file"
  "$SAMTOOLS" view -b -@ "$THREADS" -T "$REF" -o "$bam" "$cram"
  "$SAMTOOLS" index "$bam"
  if check_sample "$sample" "$cram" "$bam"; then
    echo "$sample: OK"
  else
    echo "$sample: CHECK FAILED (see $ALIGN_ROOT/bam/checks/$sample.tsv)" >&2
    return 1
  fi
}

if [[ "${1:-}" == "__worker" ]]; then
  [[ -n "${2:-}" ]] || exit 0   # GNU xargs runs the command once even when its input is empty
  convert_sample "$2"
  exit $?
fi

: "${ALIGN_ROOT:?Set ALIGN_ROOT to the alignment folder (e.g. \$WPCP_ALIGN_ROOT)}"
export ALIGN_ROOT
export REF="${REF:-$ALIGN_ROOT/reference/GRCh38_full_analysis_set_plus_decoy_hla.fa}"
[[ -s "$MANIFEST" ]] || { echo "Manifest not found: $MANIFEST" >&2; exit 1; }
[[ -s "$REF" ]] || { echo "Reference FASTA not found: $REF" >&2; exit 1; }

version_line="$("$SAMTOOLS" --version | head -n 1 || true)"
if [[ "$version_line" != "samtools $REQUIRED_SAMTOOLS" ]]; then
  echo "samtools $REQUIRED_SAMTOOLS required (hgsvc3_build env); found: '$version_line'" >&2
  exit 1
fi

mkdir -p "$ALIGN_ROOT/bam/checks"
status=0
manifest_rows | cut -f1 | xargs -n 1 -P "$JOBS" bash "$SCRIPT_PATH" __worker || status=$?

# bam_check.tsv: every sample with a check file (all manifests), sorted by sample
out="$ALIGN_ROOT/bam/bam_check.tsv"
{
  printf 'sample\tcram_reads\tbam_reads\tequal\tbam_GB\n'
  find "$ALIGN_ROOT/bam/checks" -maxdepth 1 -name '*.tsv' -exec cat {} + | LC_ALL=C sort -t "$(printf '\t')" -k1,1
} > "$out"
echo "Wrote $out"

# pass/fail: only the samples of the current manifest
bad=""
missing=""
while read -r sample; do
  check="$ALIGN_ROOT/bam/checks/$sample.tsv"
  if [[ ! -s "$check" ]]; then
    missing="$missing $sample"
  elif [[ "$(cut -f4 "$check")" != "yes" ]]; then
    bad="$bad $sample"
  fi
done < <(manifest_rows | cut -f1)
if [[ "$status" != "0" || -n "${bad// /}" || -n "${missing// /}" ]]; then
  echo "FAILED samples: ${bad}${missing}" >&2
  exit 1
fi
echo "All BAMs converted and checked."
