#!/usr/bin/env python3
"""Combine WES read-depth arrays with HGSVC3 exon labels into raw labeled npy.

Output rows match the existing raw labeled format:
  [sample, chromosome, start, end, read_depth_sequence, label]
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np


DEFAULT_DATA_ROOT = Path(os.environ.get("WPCP_DATA_ROOT", "data"))
DEFAULT_HGSVC3_ROOT = Path(os.environ.get("WPCP_HGSVC3_ROOT", DEFAULT_DATA_ROOT / "reference" / "hgsvc3"))
DEFAULT_WES_NPY_DIR = Path(os.environ.get("WPCP_WES_NPY_DIR", DEFAULT_DATA_ROOT / "paired_wes_wgs_rds" / "wes_phase3_1kg"))
DEFAULT_STAGE2_DIR = DEFAULT_HGSVC3_ROOT / "per_sample_exon_labels_phase3_1kg_npy"
DEFAULT_OUT_DIR = DEFAULT_HGSVC3_ROOT / "raw_labeled_npy"

VALID_LABELS = {"<DEL>", "<DUP>", "<NO-CALL>"}


def to_chr_name(value: object) -> str:
    token = str(value).strip()
    if token.lower().startswith("chr"):
        token = token[3:]
    token_upper = token.upper()
    if token_upper in {"X", "Y", "M", "MT"}:
        token = token_upper
    return f"chr{token}"


def read_sample_list(stage2_dir: Path) -> list[str]:
    sample_path = stage2_dir / "matched_samples.txt"
    if sample_path.is_file():
        return [line.strip() for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    return sorted(
        path.stem
        for path in stage2_dir.glob("*.csv")
        if path.name not in {"summary.csv", "overlap_cases.csv", "conflict_cases.csv"}
    )


def load_stage2_labels(label_csv: Path) -> list[tuple[str, int, int, str]]:
    rows: list[tuple[str, int, int, str]] = []
    with label_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["chromosome", "exonstart", "exonend", "projected_cnv"]
        if reader.fieldnames != expected:
            raise ValueError(f"Unexpected Stage 2 header in {label_csv}: {reader.fieldnames}")
        for line_no, row in enumerate(reader, start=2):
            label = row["projected_cnv"]
            if label not in VALID_LABELS:
                raise ValueError(f"Unexpected label in {label_csv}:{line_no}: {label}")
            rows.append(
                (
                    to_chr_name(row["chromosome"]),
                    int(row["exonstart"]),
                    int(row["exonend"]),
                    label,
                )
            )
    return rows


def convert_one_sample(sample: str, wes_npy_dir: Path, stage2_dir: Path, out_dir: Path) -> dict[str, int]:
    wes_path = wes_npy_dir / f"{sample}.npy"
    label_path = stage2_dir / f"{sample}.csv"
    out_path = out_dir / f"{sample}_labeled_data.npy"

    if not wes_path.is_file():
        raise FileNotFoundError(f"WES npy not found for {sample}: {wes_path}")
    if not label_path.is_file():
        raise FileNotFoundError(f"Stage 2 label CSV not found for {sample}: {label_path}")

    wes = np.load(wes_path, allow_pickle=True)
    labels = load_stage2_labels(label_path)

    if wes.shape[0] != len(labels):
        raise ValueError(f"Row count mismatch for {sample}: WES={wes.shape[0]}, labels={len(labels)}")
    if wes.shape[1] < 5:
        raise ValueError(f"Unexpected WES npy shape for {sample}: {wes.shape}")

    output = np.empty((wes.shape[0], 6), dtype=object)
    label_counts = Counter()
    chroms: set[str] = set()
    rd_len_unchanged = 0

    for idx, (label_chrom, label_start, label_end, label) in enumerate(labels):
        wes_sample = str(wes[idx, 0])
        wes_chrom = to_chr_name(wes[idx, 1])
        wes_start = int(wes[idx, 2])
        wes_end = int(wes[idx, 3])
        read_depth = wes[idx, 4]

        if wes_sample != sample:
            raise ValueError(f"Sample mismatch in {wes_path} row {idx}: {wes_sample} != {sample}")
        if (wes_chrom, wes_start, wes_end) != (label_chrom, label_start, label_end):
            raise ValueError(
                f"Coordinate mismatch for {sample} row {idx}: "
                f"WES={(wes_chrom, wes_start, wes_end)} labels={(label_chrom, label_start, label_end)}"
            )

        output[idx, 0] = sample
        output[idx, 1] = label_chrom
        output[idx, 2] = label_start
        output[idx, 3] = label_end
        output[idx, 4] = read_depth
        output[idx, 5] = label

        label_counts[label] += 1
        chroms.add(label_chrom)
        if len(read_depth) == (wes_end - wes_start):
            rd_len_unchanged += 1

    np.save(out_path, output)

    return {
        "num_del": label_counts["<DEL>"],
        "num_dup": label_counts["<DUP>"],
        "num_nocall": label_counts["<NO-CALL>"],
        "total": int(output.shape[0]),
        "rd_len_matches_interval": rd_len_unchanged,
        "num_chromosomes": len(chroms),
    }


def convert(args: argparse.Namespace) -> None:
    samples = read_sample_list(args.stage2_dir)
    if args.expected_samples is not None and len(samples) != args.expected_samples:
        raise RuntimeError(f"Expected {args.expected_samples} samples, found {len(samples)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[tuple[str, dict[str, int]]] = []
    for idx, sample in enumerate(samples, start=1):
        print(f"[{idx}/{len(samples)}] Creating raw labeled npy for {sample}", flush=True)
        summary = convert_one_sample(sample, args.wes_npy_dir, args.stage2_dir, args.out_dir)
        if args.expected_rows is not None and summary["total"] != args.expected_rows:
            raise RuntimeError(f"Expected {args.expected_rows} rows for {sample}, found {summary['total']}")
        summary_rows.append((sample, summary))

    summary_path = args.out_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample",
                "num_del",
                "num_dup",
                "num_nocall",
                "total",
                "rd_len_matches_interval",
                "num_chromosomes",
            ]
        )
        for sample, summary in summary_rows:
            writer.writerow(
                [
                    sample,
                    summary["num_del"],
                    summary["num_dup"],
                    summary["num_nocall"],
                    summary["total"],
                    summary["rd_len_matches_interval"],
                    summary["num_chromosomes"],
                ]
            )

    run_summary_path = args.out_dir / "run_summary.txt"
    totals = Counter()
    for _, summary in summary_rows:
        totals.update(summary)
    run_summary_path.write_text(
        "\n".join(
            [
                f"wes_npy_dir={args.wes_npy_dir}",
                f"stage2_dir={args.stage2_dir}",
                f"out_dir={args.out_dir}",
                f"samples={len(samples)}",
                f"total_rows={totals['total']}",
                f"total_del={totals['num_del']}",
                f"total_dup={totals['num_dup']}",
                f"total_nocall={totals['num_nocall']}",
                f"total_rd_len_matches_interval={totals['rd_len_matches_interval']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sample_list_path = args.out_dir / "matched_samples.txt"
    sample_list_path.write_text("\n".join(samples) + "\n", encoding="utf-8")

    print(f"Wrote raw labeled npy files to: {args.out_dir}")
    print(f"Wrote summary: {summary_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create raw labeled HGSVC3 npy files from WES read-depth npy and Stage 2 labels."
    )
    parser.add_argument("--wes_npy_dir", type=Path, default=DEFAULT_WES_NPY_DIR)
    parser.add_argument("--stage2_dir", type=Path, default=DEFAULT_STAGE2_DIR)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--expected_samples", type=int, default=32)
    parser.add_argument("--expected_rows", type=int, default=193637)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    convert(args)


if __name__ == "__main__":
    main()
