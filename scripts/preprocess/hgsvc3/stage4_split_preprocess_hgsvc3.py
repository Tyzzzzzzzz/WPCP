#!/usr/bin/env python3
"""Split HGSVC3 raw labeled arrays into ECOLE-format class folders for ECOLE fine-tuning.

Each kept exon is saved as the (1, 1005) ECOLE input, front-padded with -1 exactly as ECOLE builds it
at training and prediction time (``build_ecole_input`` in src/baselines/ecole/ecole_inputs.py):

    [ -1 ... -1 | depth (<= 1000 values) | 0, 0, end, start, chr_int ]

These folders are used only for ECOLE fine-tuning (layout ``ecole_frontpad_v2``). The WPCP training
cache is built separately by scripts/preprocess/postchunk/preprocess_raw_data_postchunk.py.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

# numpy-only ECOLE input builder, found relative to this file (no torch needed).
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "baselines" / "ecole"))
from ecole_inputs import EXON_SIZE, build_ecole_input  # noqa: E402

LAYOUT = "ecole_frontpad_v2"


LABEL_TO_DIR = {
    "<DEL>": "deletion",
    "<DUP>": "duplication",
    "<NO-CALL>": "nocall",
}


def read_samples(path: Path) -> list[str]:
    with path.open() as handle:
        return [line.strip() for line in handle if line.strip() and not line.startswith("#")]


def preprocess_split(
    split_name: str,
    samples: list[str],
    raw_dir: Path,
    output_dir: Path,
    max_len: int,
    dry_run: bool,
) -> dict[str, int | str]:
    raw_counts: Counter[str] = Counter()
    kept_counts: Counter[str] = Counter()
    missing_samples: list[str] = []
    skipped_empty = 0
    skipped_long = 0
    skipped_unknown_label = 0

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        for folder in LABEL_TO_DIR.values():
            (output_dir / folder).mkdir(parents=True, exist_ok=True)

    for sample in tqdm(samples, desc=f"Processing {split_name}"):
        raw_path = raw_dir / f"{sample}_labeled_data.npy"
        if not raw_path.exists():
            missing_samples.append(sample)
            continue

        raw_data = np.load(raw_path, allow_pickle=True)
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

            if len(rds_list) > max_len:
                skipped_long += 1
                continue

            kept_counts[label] += 1

            if dry_run:
                continue

            final_data = build_ecole_input(rds_list, chromosome, start, end)
            save_path = output_dir / LABEL_TO_DIR[label] / f"{sample}_datapoint_{row_index}.npy"
            np.save(save_path, final_data)

    return {
        "layout": LAYOUT,
        "split": split_name,
        "samples": len(samples),
        "missing_samples": ",".join(missing_samples),
        "raw_del": raw_counts["<DEL>"],
        "raw_dup": raw_counts["<DUP>"],
        "raw_nocall": raw_counts["<NO-CALL>"],
        "raw_total": sum(raw_counts.values()),
        "kept_del": kept_counts["<DEL>"],
        "kept_dup": kept_counts["<DUP>"],
        "kept_nocall": kept_counts["<NO-CALL>"],
        "kept_total": sum(kept_counts.values()),
        "skipped_empty": skipped_empty,
        "skipped_long": skipped_long,
        "skipped_unknown_label": skipped_unknown_label,
    }


def write_summary(summary_path: Path, rows: list[dict[str, int | str]]) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "layout",
        "split",
        "samples",
        "missing_samples",
        "raw_del",
        "raw_dup",
        "raw_nocall",
        "raw_total",
        "kept_del",
        "kept_dup",
        "kept_nocall",
        "kept_total",
        "skipped_empty",
        "skipped_long",
        "skipped_unknown_label",
    ]
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create HGSVC3 finetune/test per-exon datasets from raw labeled npy files."
    )
    parser.add_argument("--raw_dir", type=Path, required=True)
    parser.add_argument("--finetune_samples", type=Path, required=True)
    parser.add_argument("--test_samples", type=Path, required=True)
    parser.add_argument("--finetune_output", type=Path, required=True)
    parser.add_argument("--test_output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--max_len", type=int, default=EXON_SIZE, help="Longest depth kept (at most 1000, ECOLE's input size).")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_len > EXON_SIZE:
        raise SystemExit(f"--max_len {args.max_len} > {EXON_SIZE}: ECOLE's input holds at most {EXON_SIZE} depth values")
    rows = [
        preprocess_split(
            "Finetune",
            read_samples(args.finetune_samples),
            args.raw_dir,
            args.finetune_output,
            args.max_len,
            args.dry_run,
        ),
        preprocess_split(
            "Test",
            read_samples(args.test_samples),
            args.raw_dir,
            args.test_output,
            args.max_len,
            args.dry_run,
        ),
    ]
    write_summary(args.summary, rows)
    print(f"Wrote summary: {args.summary}")
    if args.dry_run:
        print("Dry run complete; no per-exon npy files were written.")


if __name__ == "__main__":
    main()
