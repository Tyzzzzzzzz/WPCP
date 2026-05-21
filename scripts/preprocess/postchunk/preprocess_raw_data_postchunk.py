#!/usr/bin/env python3
"""Create cached postchunk WPCP training data from raw labeled exon arrays."""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm


LABEL_TO_DIR = {
    "<NO-CALL>": "nocall",
    "<DUP>": "duplication",
    "<DEL>": "deletion",
}

DEFAULT_DATA_ROOT = Path(os.environ.get("WPCP_DATA_ROOT", "data"))


def transform_exon(raw_rds_list, y_bins: int, chunk_size: int) -> list[float] | None:
    if not isinstance(raw_rds_list, (list, np.ndarray)) or len(raw_rds_list) == 0:
        return None

    signal = np.asarray(raw_rds_list, dtype=float)
    sig_min, sig_max = np.min(signal), np.max(signal)
    if sig_max == sig_min:
        quantized_signal = np.zeros_like(signal, dtype=float)
    else:
        bin_width = (sig_max - sig_min) / y_bins
        normalized_signal = (signal - sig_min) / bin_width
        quantized_signal = np.floor(normalized_signal)
        quantized_signal = np.clip(quantized_signal, 0, y_bins - 1)

    return [
        float(np.mean(chunk))
        for i in range(0, len(quantized_signal), chunk_size)
        for chunk in [quantized_signal[i : i + chunk_size]]
    ]


def pad_postchunk_signal(signal: list[float], max_tokens: int) -> np.ndarray:
    padded = np.full(max_tokens, -1.0, dtype=np.float32)
    arr = np.asarray(signal, dtype=np.float32)
    padded[: len(arr)] = arr
    return padded


def chromosome_to_int(chromosome: object) -> int:
    chrom = str(chromosome).strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    chrom = chrom.upper()
    if chrom == "Y":
        return 23
    if chrom == "X":
        return 24
    return int(chrom)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Postchunk WPCP preprocessor: raw RDS -> y-bin -> chunk -> "
            "postchunk length filter -> pad to max_tokens."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_DATA_ROOT / "finetune" / "raw_labeled_npy",
        help="Directory containing *_labeled_data.npy raw labeled files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_DATA_ROOT / "finetune" / "dataset_postchunk",
        help="Output class-folder dataset directory.",
    )
    parser.add_argument("--chunk_size", type=int, default=4)
    parser.add_argument("--y_bins", type=int, default=30)
    parser.add_argument("--max_tokens", type=int, default=1000)
    parser.add_argument(
        "--summary_csv",
        type=Path,
        default=None,
        help="Optional summary CSV path. Defaults to <output>/postchunk_summary.csv.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Count rows without writing .npy files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.chunk_size <= 0:
        raise ValueError("--chunk_size must be > 0")
    if args.y_bins <= 0:
        raise ValueError("--y_bins must be > 0")
    if args.max_tokens <= 0:
        raise ValueError("--max_tokens must be > 0")
    if not args.input.is_dir():
        raise FileNotFoundError(f"Input directory not found: {args.input}")

    summary_csv = args.summary_csv or (args.output / "postchunk_summary.csv")
    output_dirs = {label: args.output / folder for label, folder in LABEL_TO_DIR.items()}
    if not args.dry_run:
        args.output.mkdir(parents=True, exist_ok=True)
        for output_dir in output_dirs.values():
            output_dir.mkdir(parents=True, exist_ok=True)

    sample_files = sorted(args.input.glob("*_labeled_data.npy"))
    if not sample_files:
        raise FileNotFoundError(f"No *_labeled_data.npy files found under {args.input}")

    raw_counts: Counter[str] = Counter()
    kept_counts: Counter[str] = Counter()
    skipped_empty = 0
    skipped_postchunk_too_long = 0
    skipped_unknown_label = 0
    skipped_transform_none = 0

    for sample_path in tqdm(sample_files, desc="Postchunk preprocessing samples"):
        sample_name = sample_path.name.replace("_labeled_data.npy", "")
        raw_data = np.load(sample_path, allow_pickle=True)

        for row_index, row in enumerate(raw_data):
            _, chromosome, start, end, rds_list, label = row
            label = str(label)
            raw_counts[label] += 1

            if label not in LABEL_TO_DIR:
                skipped_unknown_label += 1
                continue

            if not isinstance(rds_list, (list, np.ndarray)) or len(rds_list) == 0:
                skipped_empty += 1
                continue

            transformed = transform_exon(rds_list, args.y_bins, args.chunk_size)
            if transformed is None or len(transformed) == 0:
                skipped_transform_none += 1
                continue

            if len(transformed) > args.max_tokens:
                skipped_postchunk_too_long += 1
                continue

            kept_counts[label] += 1

            if args.dry_run:
                continue

            padded_signal = pad_postchunk_signal(transformed, args.max_tokens)
            metadata = np.array(
                [0, 0, float(end), float(start), float(chromosome_to_int(chromosome))],
                dtype=np.float32,
            )
            final_data = np.concatenate([padded_signal, metadata])[np.newaxis, :]
            save_path = output_dirs[label] / f"{sample_name}_datapoint_{row_index}.npy"
            np.save(save_path, final_data)

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "chunk_size",
                "y_bins",
                "max_tokens",
                "dry_run",
                "raw_del",
                "raw_dup",
                "raw_nocall",
                "raw_total",
                "kept_del",
                "kept_dup",
                "kept_nocall",
                "kept_total",
                "skipped_empty",
                "skipped_postchunk_too_long",
                "skipped_transform_none",
                "skipped_unknown_label",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "chunk_size": args.chunk_size,
                "y_bins": args.y_bins,
                "max_tokens": args.max_tokens,
                "dry_run": int(args.dry_run),
                "raw_del": raw_counts["<DEL>"],
                "raw_dup": raw_counts["<DUP>"],
                "raw_nocall": raw_counts["<NO-CALL>"],
                "raw_total": sum(raw_counts.values()),
                "kept_del": kept_counts["<DEL>"],
                "kept_dup": kept_counts["<DUP>"],
                "kept_nocall": kept_counts["<NO-CALL>"],
                "kept_total": sum(kept_counts.values()),
                "skipped_empty": skipped_empty,
                "skipped_postchunk_too_long": skipped_postchunk_too_long,
                "skipped_transform_none": skipped_transform_none,
                "skipped_unknown_label": skipped_unknown_label,
            }
        )

    print(f"Wrote summary: {summary_csv}")
    if args.dry_run:
        print("Dry run complete; no .npy files were written.")
    else:
        print(f"Postchunk dataset written under: {args.output}")


if __name__ == "__main__":
    main()
