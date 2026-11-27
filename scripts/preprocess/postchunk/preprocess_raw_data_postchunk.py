#!/usr/bin/env python3
"""Create cached postchunk WPCP training data from raw labeled exon arrays.

Each kept target is saved as one row of width max_tokens + 9 (cache_format postchunk_rawstats_v2):
[tokens padded with -1 | raw_min, raw_max, raw_mean, raw_var | 0, 0, end, start, chr_int].
The four stats come from the raw read depth of the target (src/wpcp/features.py).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Shared feature code (numpy only): src/wpcp/features.py, found relative to this file.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "wpcp"))
from features import (  # noqa: E402
    CACHE_FORMAT,
    ECOLE_MAX_POSITIONS,
    INPUT_REPRS,
    ecole_positions,
    pack_cached_example,
    parse_y_bins,
    raw_depth_stats,
    transform_exon,
    y_bins_label,
)


LABEL_TO_DIR = {
    "<NO-CALL>": "nocall",
    "<DUP>": "duplication",
    "<DEL>": "deletion",
}

DEFAULT_DATA_ROOT = Path(os.environ.get("WPCP_DATA_ROOT", "data"))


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
        default=None,
        help="Output class-folder dataset directory. Default: next to the input folder, named "
        "postchunk_{chunk_size}x{y_bins}_{max_tokens}_rawstats (window) or ecolepos_{max_tokens}_rawstats (ecole).",
    )
    parser.add_argument("--chunk_size", type=int, default=4)
    parser.add_argument("--y_bins", type=parse_y_bins, default=30, help="Number of y bins, or 'none' (continuous scaling).")
    parser.add_argument("--max_tokens", type=int, default=1000)
    parser.add_argument(
        "--input_repr",
        choices=INPUT_REPRS,
        default="window",
        help="window: binned and chunked tokens (default). ecole: ECOLE's input, the raw per-position depth "
        "(at most 1000 positions; --chunk_size and --y_bins are ignored and recorded as 1 and raw).",
    )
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
    if args.max_tokens <= 0:
        raise ValueError("--max_tokens must be > 0")
    if args.input_repr == "ecole":
        if args.max_tokens != ECOLE_MAX_POSITIONS:
            raise ValueError(f"--input_repr ecole needs --max_tokens {ECOLE_MAX_POSITIONS} (ECOLE's input size)")
        chunk_size_written, y_bins_written = 1, "raw"
        default_name = f"ecolepos_{args.max_tokens}_rawstats"
    else:
        chunk_size_written, y_bins_written = args.chunk_size, y_bins_label(args.y_bins)
        default_name = f"postchunk_{args.chunk_size}x{y_bins_written}_{args.max_tokens}_rawstats"
    if args.output is None:
        args.output = args.input.parent / default_name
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

            if args.input_repr == "ecole":
                transformed = ecole_positions(rds_list, args.max_tokens)
                if transformed is None:  # longer than 1000 positions: not predicted (filled), as in ECOLE
                    skipped_postchunk_too_long += 1
                    continue
            else:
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

            final_data = pack_cached_example(
                transformed,
                raw_depth_stats(rds_list),
                start=start,
                end=end,
                chr_int=chromosome_to_int(chromosome),
                max_tokens=args.max_tokens,
            )
            save_path = output_dirs[label] / f"{sample_name}_datapoint_{row_index}.npy"
            np.save(save_path, final_data)

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "cache_format",
                "input_repr",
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
                "cache_format": CACHE_FORMAT,
                "input_repr": args.input_repr,
                "chunk_size": chunk_size_written,
                "y_bins": y_bins_written,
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
