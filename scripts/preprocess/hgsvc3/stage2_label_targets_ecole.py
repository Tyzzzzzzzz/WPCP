#!/usr/bin/env python3
"""HGSVC3 stage 2 (GRCh38): label targets in the released Chaisson array format.

Adapted from ECOLE's ``scripts/finetune_preprocess_sample.py`` (commit 5cb8e35; an
unchanged copy is kept at ``src/baselines/ecole/finetune_preprocess_sample.py``).
Sambamba 0.6.6 emits zero-based POS, so coverage is indexed at POS, not POS - 1.
Input BED intervals are half-open; nonempty output rows store the first and last
covered positions, both inclusive, as observed in the released Chaisson arrays.
The historical producer of those arrays has not been established. Other adaptations:

1. paths are arguments and samples come from a list;
2. calls are read from stage-1 CSVs (header row, ``chr`` names); chromosomes are compared as ECOLE
   does (call chromosome without ``chr`` == target chromosome with ``chr`` removed). ECOLE's own call
   format (no header, no ``chr``) is still accepted with ``--calls_format ecole``;
3. the output is a preallocated ``np.empty((n, 6), dtype=object)``, because ``np.asarray`` of ragged
   rows fails on numpy >= 1.24; ``start``/``end`` are stored as Python ints;
4. ``.txt.gz`` depth files are accepted, and only the REF/POS/COV columns are read (same values,
   much less memory than ECOLE's full object array);
5. audit outputs are written: ``summary.csv``, ``overlap_cases.csv``, ``run_summary.txt``.

Released-array convention, per sample:
- chromosomes are processed in ``np.unique`` order of the target file (string sort); a chromosome
  without any depth line is skipped, so its rows are absent;
- ``maps = np.full(max(POS) + 1, inf)``; ``maps[POS] = COV``;
- per target (file order): ``seq = maps[bed_start:bed_end]``; if any value is finite,
  save the first and last finite position as inclusive start/end. Remove inf values.
  A target without any covered base keeps its original BED coordinates and an empty
  array; this exception must be recognized before interpreting its end coordinate.
- label: the first call (file order) on the same chromosome with ``call_start <= end`` and
  ``call_end >= start`` (trimmed coordinates, boundaries included); none -> ``<NO-CALL>``;
  ``<INV>`` -> row dropped; ``<INS>`` -> ``<DUP>``.
Rows are ``[sample, chr, start, end, seq(float64), label]`` saved as ``<SAMPLE>_labeled_data.npy``.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import subprocess
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]

OVERLAP_COLUMNS = [
    "sample",
    "chromosome",
    "exonstart",
    "exonend",
    "assigned_label",
    "overlap_event_count",
    "overlap_labels",
    "num_overlap_del",
    "num_overlap_dup",
    "first_event_chromosome",
    "first_event_start",
    "first_event_end",
    "first_event_label",
]

SUMMARY_COLUMNS = [
    "sample",
    "rows",
    "num_del",
    "num_dup",
    "num_nocall",
    "num_empty",
    "num_trimmed",
    "num_conflict",
    "dropped_inv",
    "chromosomes_skipped",
]


# -----------------------------------------------------------------------------
# Inputs
# -----------------------------------------------------------------------------
def read_sample_list(path: Path) -> List[str]:
    samples: List[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        item = line.split("#", 1)[0].strip()
        if item:
            samples.append(item)
    if len(samples) != len(set(samples)):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return samples


def find_depth_file(depth_dir: Path, sample: str) -> Path:
    for name in (f"{sample}.exome.bam.txt", f"{sample}.exome.bam.txt.gz"):
        candidate = Path(depth_dir) / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No depth file for {sample} in {depth_dir} (expected {sample}.exome.bam.txt[.gz])")


def read_targets(targets_path: Path) -> np.ndarray:
    # Exactly as ECOLE: pd.read_csv(target_list_path, sep="\t", header=None).values
    return pd.read_csv(targets_path, sep="\t", header=None).values


def read_depth(depth_path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Read a sambamba ``depth base`` file (header line REF POS COV ...; ``.gz`` allowed).

    Returns the POS and COV columns and, per chromosome, the row indices in file order. ECOLE reads
    the whole file into an object array and selects ``read_depth_data[:,0] == chr_``; reading only the
    first three columns gives the same values.
    """
    frame = pd.read_csv(depth_path, sep="\t", usecols=[0, 1, 2])
    frame.columns = ["REF", "POS", "COV"]
    pos = frame["POS"].to_numpy()
    cov = frame["COV"].to_numpy()
    groups = {str(k): np.asarray(v) for k, v in frame.groupby("REF", sort=False).indices.items()}
    return np.stack([pos, cov], axis=1) if len(frame) else np.empty((0, 2)), groups


def read_calls(calls_path: Path, calls_format: str) -> np.ndarray:
    """Return an object array with ECOLE's call columns: [chr (no 'chr'), start, end, label]."""
    if calls_format == "ecole":
        # Exactly as ECOLE: pd.read_csv(..., sep=",", comment='#', header=None).values
        try:
            data = pd.read_csv(calls_path, sep=",", comment="#", header=None).values
        except pd.errors.EmptyDataError:
            return np.empty((0, 4), dtype=object)
        out = np.empty((data.shape[0], 4), dtype=object)
        out[:, 0] = [str(x) for x in data[:, 0]]
        out[:, 1] = data[:, 1]
        out[:, 2] = data[:, 2]
        out[:, 3] = data[:, 3]
        return out

    frame = pd.read_csv(calls_path, sep=",", comment="#", dtype={"chromosome": str})
    expected = ["chromosome", "exonstart", "exonend", "projected_cnv"]
    if list(frame.columns) != expected:
        raise ValueError(f"Unexpected stage-1 header in {calls_path}: {list(frame.columns)} (expected {expected})")
    out = np.empty((len(frame), 4), dtype=object)
    out[:, 0] = [c[3:] if c.startswith("chr") else c for c in frame["chromosome"].astype(str)]
    out[:, 1] = frame["exonstart"].to_numpy()
    out[:, 2] = frame["exonend"].to_numpy()
    out[:, 3] = frame["projected_cnv"].astype(str).to_numpy()
    return out


def call_display_chromosome(calls_format: str, chrom_no_prefix: str) -> str:
    return chrom_no_prefix if calls_format == "ecole" else f"chr{chrom_no_prefix}"


# -----------------------------------------------------------------------------
# ECOLE's labelling rules with released-array depth coordinates
# -----------------------------------------------------------------------------
def label_sample(
    sample_name: str,
    target_data: np.ndarray,
    depth_path: Path,
    calls_path: Path,
    calls_format: str = "stage1",
) -> Tuple[np.ndarray, Dict[str, object], List[List[object]]]:
    depth_values, depth_groups = read_depth(depth_path)
    wgs_calls_data = read_calls(calls_path, calls_format)
    wgs_ends_list = np.asarray([int(x) for x in wgs_calls_data[:, 2]])
    wgs_start_list = np.asarray([int(x) for x in wgs_calls_data[:, 1]])
    wgs_chr = np.asarray([str(x) for x in wgs_calls_data[:, 0]])

    labeled_data: List[List[object]] = []
    overlap_rows: List[List[object]] = []
    stats = OrderedDict(rows=0, num_del=0, num_dup=0, num_nocall=0, num_empty=0, num_trimmed=0, num_conflict=0, dropped_inv=0)
    skipped: List[str] = []

    chromosomes = np.unique(target_data[:, 0])

    for chr_ in chromosomes:
        chr_formatted = str(chr_[3:])
        cond_2 = wgs_chr == chr_formatted
        if chr_ not in depth_groups:  # ECOLE: if not np.any(cond_1): continue
            skipped.append(str(chr_))
            continue

        cond_3 = target_data[:, 0] == chr_

        rows_1 = depth_groups[chr_]
        rd_d = depth_values[rows_1, 1]
        rd_data_1 = depth_values[rows_1, 0].astype(int)
        max_val = max(rd_data_1)

        # Sambamba depth base POS is already zero-based. Include the largest POS,
        # including POS=0 for a chromosome with only its first base covered.
        maps = np.full(max_val + 1, np.inf)
        maps[rd_data_1] = rd_d

        # The call subsets do not depend on the target, so they are taken once per chromosome.
        starts_c = wgs_start_list[cond_2]
        ends_c = wgs_ends_list[cond_2]
        calls_c = wgs_calls_data[cond_2]

        target_data_cond = target_data[cond_3]
        for i in range(target_data_cond.shape[0]):
            target_st = target_data_cond[i, 1]
            target_end = target_data_cond[i, 2]
            bed_st, bed_end = target_st, target_end

            rd_seq = maps[target_st:target_end]
            indices = np.where(rd_seq != np.inf)[0]

            if indices.shape[0] > 0:
                # BED selection above is half-open; the saved nonempty array end
                # is inclusive, matching the released Chaisson raw arrays.
                target_end = target_st + np.max(indices)
                target_st = target_st + np.min(indices)

            rd_seq = np.delete(rd_seq, np.where(rd_seq == np.inf))

            appropriate_inds_wgscalls = (starts_c <= target_end) * (ends_c >= target_st)

            if np.sum(appropriate_inds_wgscalls) == 0:
                groundtruthcall = "<NO-CALL>"
            else:
                groundtruthcall = calls_c[appropriate_inds_wgscalls, 3][0]

            # --- audit (does not change the output) ---
            overlapping = calls_c[appropriate_inds_wgscalls]
            mapped = ["<DUP>" if str(lab) == "<INS>" else str(lab) for lab in overlapping[:, 3]]
            is_conflict = "<DEL>" in mapped and "<DUP>" in mapped
            # ---

            if groundtruthcall == "<INV>":
                stats["dropped_inv"] += 1
                if len(overlapping):
                    overlap_rows.append(_overlap_row(sample_name, chr_, target_st, target_end, "dropped:<INV>", overlapping, mapped, calls_format))
                continue
            elif groundtruthcall == "<INS>":
                groundtruthcall = "<DUP>"

            labeled_data.append([sample_name, chr_, int(target_st), int(target_end), rd_seq, groundtruthcall])

            stats["rows"] += 1
            if groundtruthcall == "<DEL>":
                stats["num_del"] += 1
            elif groundtruthcall == "<DUP>":
                stats["num_dup"] += 1
            elif groundtruthcall == "<NO-CALL>":
                stats["num_nocall"] += 1
            if rd_seq.shape[0] == 0:
                stats["num_empty"] += 1
            # An inclusive saved end alone is not evidence of coverage trimming.
            if rd_seq.size and (int(target_st) != int(bed_st) or int(target_end) + 1 != int(bed_end)):
                stats["num_trimmed"] += 1
            if is_conflict:
                stats["num_conflict"] += 1
            if len(overlapping):
                overlap_rows.append(_overlap_row(sample_name, chr_, target_st, target_end, groundtruthcall, overlapping, mapped, calls_format))

    out = np.empty((len(labeled_data), 6), dtype=object)
    for row_idx, row in enumerate(labeled_data):
        for col_idx, value in enumerate(row):
            out[row_idx, col_idx] = value

    stats_out: Dict[str, object] = dict(stats)
    stats_out["chromosomes_skipped"] = ";".join(skipped)
    return out, stats_out, overlap_rows


def _overlap_row(sample, chrom, start, end, assigned, overlapping, mapped, calls_format) -> List[object]:
    labels: List[str] = []
    for lab in mapped:
        if lab not in labels:
            labels.append(lab)
    first = overlapping[0]
    return [
        sample,
        chrom,
        int(start),
        int(end),
        assigned,
        len(overlapping),
        "|".join(labels),
        sum(1 for lab in mapped if lab == "<DEL>"),
        sum(1 for lab in mapped if lab == "<DUP>"),
        call_display_chromosome(calls_format, str(first[0])),
        int(first[1]),
        int(first[2]),
        str(first[3]),
    ]


# -----------------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        return out.stdout.decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not a git repository)"


def sambamba_version_from_log(depth_dir: Path) -> str:
    log = Path(depth_dir) / "depth_log.tsv"
    if not log.is_file():
        return "not found (no depth_log.tsv)"
    versions = set()
    with log.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row.get("sambamba_version"):
                versions.add(row["sambamba_version"].strip())
    return " | ".join(sorted(versions)) if versions else "not recorded"


def run(args: argparse.Namespace) -> Dict[str, int]:
    samples = read_sample_list(args.samples)
    if args.expected_samples is not None and len(samples) != args.expected_samples:
        raise SystemExit(f"Expected {args.expected_samples} samples in {args.samples}, found {len(samples)}")

    missing = []
    inputs = {}
    for sample in samples:
        try:
            depth_path = find_depth_file(args.depth_dir, sample)
        except FileNotFoundError:
            missing.append(f"{sample} (depth)")
            continue
        calls_path = Path(args.calls_dir) / f"{sample}.csv"
        if not calls_path.is_file():
            missing.append(f"{sample} (calls)")
            continue
        inputs[sample] = (depth_path, calls_path)
    if missing:
        raise SystemExit("Missing inputs: " + ", ".join(missing))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_data = read_targets(args.targets)

    totals = OrderedDict(total_rows=0, total_del=0, total_dup=0, total_nocall=0, total_empty=0, total_conflict=0, total_trimmed=0, total_dropped_inv=0)
    summary_rows = []
    with (out_dir / "overlap_cases.csv").open("w", newline="", encoding="utf-8") as overlap_handle:
        overlap_writer = csv.writer(overlap_handle)
        overlap_writer.writerow(OVERLAP_COLUMNS)
        for idx, sample in enumerate(samples, start=1):
            depth_path, calls_path = inputs[sample]
            print(f"[{idx}/{len(samples)}] {sample}: {depth_path.name}", flush=True)
            labeled, stats, overlap_rows = label_sample(sample, target_data, depth_path, calls_path, args.calls_format)
            np.save(out_dir / f"{sample}_labeled_data.npy", labeled)
            overlap_writer.writerows(overlap_rows)
            summary_rows.append([sample] + [stats[c] for c in SUMMARY_COLUMNS[1:]])
            totals["total_rows"] += stats["rows"]
            totals["total_del"] += stats["num_del"]
            totals["total_dup"] += stats["num_dup"]
            totals["total_nocall"] += stats["num_nocall"]
            totals["total_empty"] += stats["num_empty"]
            totals["total_conflict"] += stats["num_conflict"]
            totals["total_trimmed"] += stats["num_trimmed"]
            totals["total_dropped_inv"] += stats["dropped_inv"]

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(SUMMARY_COLUMNS)
        writer.writerows(summary_rows)

    lines = [f"{k}={v}" for k, v in totals.items()]
    lines += [
        f"samples={len(samples)}",
        f"targets={args.targets}",
        f"targets_rows={target_data.shape[0]}",
        f"targets_sha256={sha256_file(args.targets)}",
        f"depth_dir={args.depth_dir}",
        f"calls_dir={args.calls_dir}",
        f"calls_format={args.calls_format}",
        "depth_position_convention=zero_based",
        "target_interval_convention=half_open",
        "nonempty_array_interval_convention=inclusive",
        "empty_array_coordinates=original_bed",
        f"sambamba_version={sambamba_version_from_log(args.depth_dir)}",
        f"git_commit={git_commit()}",
        f"date={datetime.datetime.now().isoformat(timespec='seconds')}",
    ]
    (out_dir / "run_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(samples)} arrays and audit files to {out_dir}")
    print("  " + ", ".join(f"{k}={v}" for k, v in totals.items()))
    return dict(totals)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HGSVC3 stage 2: ECOLE-convention labelling of exome targets (GRCh38 build)")
    parser.add_argument("--depth_dir", type=Path, required=True, help="Folder of <S>.exome.bam.txt[.gz] (sambamba depth base).")
    parser.add_argument("--calls_dir", type=Path, required=True, help="Folder of <S>.csv call files (stage 1 output).")
    parser.add_argument("--targets", type=Path, required=True, help="Target BED (hglft_genome_64dc_dcbaa0.bed).")
    parser.add_argument("--samples", type=Path, required=True, help="Sample list, one ID per line ('#' comments allowed).")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--expected_samples", type=int, default=None)
    parser.add_argument("--calls_format", choices=["stage1", "ecole"], default="stage1",
                        help="stage1: header chromosome,exonstart,exonend,projected_cnv with chr names (default). "
                             "ecole: ECOLE's ground-truth CSV (no header, no chr).")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
