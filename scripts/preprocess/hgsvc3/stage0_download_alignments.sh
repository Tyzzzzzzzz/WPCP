#!/usr/bin/env bash
# Stage 0a (alignments): download the IGSR GRCh38 exome CRAMs (+ .crai) listed in a manifest, and the reference.
# Manifests: `configs/hgsvc3_grch38_exome_crams.tsv` (HGSVC3 build, 32 donors) and
#            `configs/chaisson_grch38_exome_crams.tsv` (Chaisson baselines, 8 donors).
# Environment: hgsvc3_build (wget, samtools, md5sum/sha256sum). See docs/benchmark_construction.md.
#
#   MANIFEST    manifest TSV (default configs/hgsvc3_grch38_exome_crams.tsv)
#   ALIGN_ROOT  output root (required); CRAMs go to $ALIGN_ROOT/cram/, the reference to $ALIGN_ROOT/reference/
#   BASE_URL    IGSR data folder (or a mirror)
#   REF_URL     GRCh38 reference folder (or a mirror)
#   JOBS        parallel downloads (default 4)
#   DOWNLOADER  command called as: $DOWNLOADER <dest> <url> (default "wget -c -q -O", resumes partial files)
#   DRY_RUN=1   print the URLs only
#   SKIP_REFERENCE=1  do not fetch/check the reference (it is already in place, or for tests)
#
# Each CRAM/CRAI is md5-checked against the manifest. A file already present with the right md5 is
# skipped. On a mismatch the file is deleted and fetched again, up to 3 tries; then the script stops
# with the list of failed samples. Log: $ALIGN_ROOT/cram/download_log.tsv.
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/../../.." && pwd)"

export MANIFEST="${MANIFEST:-$REPO_ROOT/configs/hgsvc3_grch38_exome_crams.tsv}"
export BASE_URL="${BASE_URL:-https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/data}"
export REF_URL="${REF_URL:-https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/reference/GRCh38_reference_genome}"
export REF_NAME="${REF_NAME:-GRCh38_full_analysis_set_plus_decoy_hla}"
export JOBS="${JOBS:-4}"
export DOWNLOADER="${DOWNLOADER:-wget -c -q -O}"
export DRY_RUN="${DRY_RUN:-0}"
export SKIP_REFERENCE="${SKIP_REFERENCE:-0}"
export MAX_TRIES="${MAX_TRIES:-3}"

md5_of() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}'
  elif command -v md5 >/dev/null 2>&1; then md5 -q "$1"
  else python3 -c 'import hashlib,sys; h=hashlib.md5(); f=open(sys.argv[1],"rb"); [h.update(b) for b in iter(lambda: f.read(1<<20), b"")]; print(h.hexdigest())' "$1"
  fi
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | awk '{print $1}'
  else python3 -c 'import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(b) for b in iter(lambda: f.read(1<<20), b"")]; print(h.hexdigest())' "$1"
  fi
}

file_bytes() { wc -c < "$1" | tr -d ' '; }

manifest_rows() {
  # sample population split cram_file size_GB cram_md5 crai_md5 (comments and header skipped)
  awk -F'\t' '!/^#/ && $1 != "sample" && NF >= 7' "$MANIFEST"
}

log_line() {  # sample file bytes md5_expected md5_ok
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$(date '+%Y-%m-%dT%H:%M:%S')" >> "$ALIGN_ROOT/cram/download_log.tsv"
}

fetch_checked() {  # url dest md5 sample
  local url="$1" dest="$2" md5="$3" sample="$4" try got
  if [[ -s "$dest" && "$(md5_of "$dest")" == "$md5" ]]; then
    log_line "$sample" "$(basename "$dest")" "$(file_bytes "$dest")" "$md5" "skipped_present"
    return 0
  fi
  for ((try = 1; try <= MAX_TRIES; try++)); do
    # shellcheck disable=SC2086
    $DOWNLOADER "$dest" "$url" || true
    if [[ -s "$dest" ]]; then
      got="$(md5_of "$dest")"
      if [[ "$got" == "$md5" ]]; then
        log_line "$sample" "$(basename "$dest")" "$(file_bytes "$dest")" "$md5" "yes"
        return 0
      fi
      echo "md5 mismatch for $(basename "$dest") (try $try/$MAX_TRIES): expected $md5, got $got" >&2
    else
      echo "download failed for $(basename "$dest") (try $try/$MAX_TRIES)" >&2
    fi
    rm -f "$dest"
  done
  log_line "$sample" "$(basename "$dest")" "0" "$md5" "FAIL"
  return 1
}

download_sample() {  # sample
  local sample="$1" row population cram_file cram_md5 crai_md5 base rc=0
  row="$(manifest_rows | awk -F'\t' -v s="$sample" '$1 == s')"
  population="$(printf '%s' "$row" | cut -f2)"
  cram_file="$(printf '%s' "$row" | cut -f4)"
  cram_md5="$(printf '%s' "$row" | cut -f6)"
  crai_md5="$(printf '%s' "$row" | cut -f7)"
  base="$BASE_URL/$population/$sample/exome_alignment"
  fetch_checked "$base/$cram_file" "$ALIGN_ROOT/cram/$cram_file" "$cram_md5" "$sample" || rc=1
  fetch_checked "$base/$cram_file.crai" "$ALIGN_ROOT/cram/$cram_file.crai" "$crai_md5" "$sample" || rc=1
  return $rc
}

if [[ "${1:-}" == "__worker" ]]; then
  [[ -n "${2:-}" ]] || exit 0   # GNU xargs runs the command once even when its input is empty
  download_sample "$2"
  exit $?
fi

: "${ALIGN_ROOT:?Set ALIGN_ROOT to the alignment output folder (e.g. \$WPCP_ALIGN_ROOT)}"
export ALIGN_ROOT
[[ -s "$MANIFEST" ]] || { echo "Manifest not found: $MANIFEST" >&2; exit 1; }

REF_FILES=("$REF_NAME.fa" "$REF_NAME.fa.fai" "$REF_NAME.dict")

if [[ "$DRY_RUN" == "1" ]]; then
  while IFS=$'\t' read -r sample population _split cram_file _size _m1 _m2; do
    echo "$BASE_URL/$population/$sample/exome_alignment/$cram_file"
    echo "$BASE_URL/$population/$sample/exome_alignment/$cram_file.crai"
  done < <(manifest_rows)
  if [[ "$SKIP_REFERENCE" != "1" ]]; then
    for f in "${REF_FILES[@]}"; do echo "$REF_URL/$f"; done
  fi
  exit 0
fi

mkdir -p "$ALIGN_ROOT/cram" "$ALIGN_ROOT/reference"
LOG="$ALIGN_ROOT/cram/download_log.tsv"
[[ -s "$LOG" ]] || printf 'sample\tfile\tbytes\tmd5_expected\tmd5_ok\tdate\n' > "$LOG"

n_rows="$(manifest_rows | wc -l | tr -d ' ')"
echo "Downloading $n_rows samples from $BASE_URL with JOBS=$JOBS into $ALIGN_ROOT/cram"
status=0
manifest_rows | cut -f1 | xargs -n 1 -P "$JOBS" bash "$SCRIPT_PATH" __worker || status=$?

failed="$(awk -F'\t' 'NR > 1 && $5 == "FAIL" {print $1}' "$LOG" | sort -u)"
still_failed=""
for s in $failed; do
  # a later successful try of the same sample clears an earlier failure
  if ! manifest_rows | awk -F'\t' -v s="$s" '$1 == s' | {
      IFS=$'\t' read -r _s _p _sp cram _sz cm km
      [[ -s "$ALIGN_ROOT/cram/$cram" && -s "$ALIGN_ROOT/cram/$cram.crai" ]] &&
      [[ "$(md5_of "$ALIGN_ROOT/cram/$cram")" == "$cm" && "$(md5_of "$ALIGN_ROOT/cram/$cram.crai")" == "$km" ]]
    }; then
    still_failed="$still_failed $s"
  fi
done
if [[ -n "${still_failed// /}" ]]; then
  echo "FAILED after $MAX_TRIES tries:$still_failed" >&2
  exit 1
fi
if [[ "$status" != "0" ]]; then
  echo "A download worker failed (exit $status); see $LOG" >&2
  exit 1
fi
echo "All CRAM/CRAI files present with matching md5."

if [[ "$SKIP_REFERENCE" != "1" ]]; then
  fa="$ALIGN_ROOT/reference/$REF_NAME.fa"
  verified="$ALIGN_ROOT/reference/$REF_NAME.fa.sha256"  # written only after the checks below passed
  all_present=1
  for f in "${REF_FILES[@]}"; do [[ -s "$ALIGN_ROOT/reference/$f" ]] || all_present=0; done
  if [[ "$all_present" == "1" && -s "$verified" ]] && \
     [[ "$(cut -d' ' -f1 "$verified")" == "$(sha256_of "$fa")" ]]; then
    echo "Reference already downloaded and checked: $fa"
    exit 0
  fi
  for f in "${REF_FILES[@]}"; do
    dest="$ALIGN_ROOT/reference/$f"
    echo "Fetching $REF_URL/$f"
    # shellcheck disable=SC2086
    $DOWNLOADER "$dest" "$REF_URL/$f" || true   # wget -c resumes a partial file
    [[ -s "$dest" ]] || { echo "Reference file missing after download: $dest" >&2; exit 1; }
  done
  if ! seq_out="$(samtools faidx "$fa" chr1:1000000-1000100)" || [[ "$(printf '%s\n' "$seq_out" | sed -n 2p)" == "" ]]; then
    echo "samtools faidx cannot read chr1:1000000-1000100 from $fa" >&2
    exit 1
  fi
  sha="$(sha256_of "$fa")"
  printf '%s  %s\n' "$sha" "$REF_NAME.fa" > "$verified"
  echo "Reference OK: $fa (sha256 $sha)"
fi
