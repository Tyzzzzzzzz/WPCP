#!/usr/bin/env bash
# Stage 0c (read depth): per-base read depth of the listed samples on the exome targets, with ECOLE's command.
# Samples: `configs/hgsvc3_samples.txt` (the 32 HGSVC3 donors). The Chaisson baselines need BAMs only (stage 0b).
# Environment: hgsvc3_build (sambamba 0.6.6). See docs/benchmark_construction.md.
#
#   SAMPLES    sample list (default configs/hgsvc3_samples.txt)
#   BAM_DIR    folder of <S>.exome.bam (+ .bai)
#   TARGETS    hglft_genome_64dc_dcbaa0.bed
#   DEPTH_DIR  output folder: <S>.exome.bam.txt.gz
#   JOBS       samples in parallel (default 4)
#   MIN_LINES  minimum number of lines per output (default 1000000; lower it for a one-chromosome test)
#
# Per sample, ECOLE's command with nothing added (gzip only changes storage):
#   sambamba depth base -L $TARGETS $BAM_DIR/<S>.exome.bam | gzip -c > $DEPTH_DIR/<S>.exome.bam.txt.gz
# The Chaisson comparison depends on sambamba 0.6.6, so any other version stops the script.
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/../../.." && pwd)"

export SAMPLES="${SAMPLES:-$REPO_ROOT/configs/hgsvc3_samples.txt}"
export JOBS="${JOBS:-4}"
export MIN_LINES="${MIN_LINES:-1000000}"
export SAMBAMBA="${SAMBAMBA:-sambamba}"
export REQUIRED_SAMBAMBA="${REQUIRED_SAMBAMBA:-0.6.6}"

sample_ids() { sed -e 's/#.*//' -e 's/[[:space:]]*$//' -e 's/^[[:space:]]*//' "$SAMPLES" | awk 'NF'; }

sambamba_version_line() {
  local out
  out="$("$SAMBAMBA" --version 2>&1 || true)"
  if ! printf '%s\n' "$out" | grep -Eq 'sambamba[[:space:]]+v?[0-9]'; then
    out="$("$SAMBAMBA" 2>&1 || true)"   # 0.6.x prints its version in the usage banner
  fi
  printf '%s\n' "$out" | grep -Eo 'sambamba[[:space:]]+v?[0-9]+\.[0-9]+\.[0-9]+' | head -n 1
}

check_depth() {  # file -> prints line count, returns 0 if OK
  local f="$1" first lines
  first="$(gzip -dc "$f" 2>/dev/null | head -n 1 || true)"
  [[ "$first" == REF$'\t'POS$'\t'COV* ]] || { echo "bad header in $f: '$first'" >&2; return 1; }
  lines="$(gzip -dc "$f" | wc -l | tr -d ' ')"
  echo "$lines"
  (( lines > MIN_LINES )) || { echo "$f has only $lines lines (MIN_LINES=$MIN_LINES)" >&2; return 1; }
}

depth_sample() {  # sample
  local sample="$1" bam out lines
  bam="$BAM_DIR/$sample.exome.bam"
  out="$DEPTH_DIR/$sample.exome.bam.txt.gz"
  [[ -s "$bam" ]] || { echo "BAM missing for $sample: $bam" >&2; return 1; }
  if [[ -s "$out" ]] && lines="$(check_depth "$out" 2>/dev/null)"; then
    echo "$sample: depth present ($lines lines), skipped"
    return 0
  fi
  echo "$sample: sambamba depth base"
  "$SAMBAMBA" depth base -L "$TARGETS" "$bam" | gzip -c > "$out.tmp"
  mv "$out.tmp" "$out"
  lines="$(check_depth "$out")" || return 1
  printf '%s\t%s\t%s\t%s\n' "$sample" "$lines" "$SAMBAMBA_VERSION_LINE" "$(date '+%Y-%m-%dT%H:%M:%S')" >> "$DEPTH_DIR/depth_log.tsv"
  echo "$sample: OK ($lines lines)"
}

if [[ "${1:-}" == "__worker" ]]; then
  [[ -n "${2:-}" ]] || exit 0   # GNU xargs runs the command once even when its input is empty
  depth_sample "$2"
  exit $?
fi

: "${BAM_DIR:?Set BAM_DIR (e.g. \$WPCP_ALIGN_ROOT/bam)}"
: "${TARGETS:?Set TARGETS to hglft_genome_64dc_dcbaa0.bed}"
: "${DEPTH_DIR:?Set DEPTH_DIR (output folder)}"
export BAM_DIR TARGETS DEPTH_DIR
[[ -s "$TARGETS" ]] || { echo "Target file not found: $TARGETS" >&2; exit 1; }
[[ -s "$SAMPLES" ]] || { echo "Sample list not found: $SAMPLES" >&2; exit 1; }

SAMBAMBA_VERSION_LINE="$(sambamba_version_line || true)"
case "$SAMBAMBA_VERSION_LINE" in
  "sambamba $REQUIRED_SAMBAMBA"|"sambamba v$REQUIRED_SAMBAMBA") ;;
  *) echo "sambamba $REQUIRED_SAMBAMBA required (ECOLE's version; hgsvc3_build env); found: '$SAMBAMBA_VERSION_LINE'" >&2; exit 1 ;;
esac
export SAMBAMBA_VERSION_LINE

mkdir -p "$DEPTH_DIR"
[[ -s "$DEPTH_DIR/depth_log.tsv" ]] || printf 'sample\tlines\tsambamba_version\tdate\n' > "$DEPTH_DIR/depth_log.tsv"
status=0
sample_ids | xargs -n 1 -P "$JOBS" bash "$SCRIPT_PATH" __worker || status=$?
if [[ "$status" != "0" ]]; then
  echo "At least one sample failed (exit $status)" >&2
  exit 1
fi
echo "Depth files in $DEPTH_DIR (log: $DEPTH_DIR/depth_log.tsv)"
