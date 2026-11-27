#!/usr/bin/env python3
"""Target-length distribution of DEL and DUP rows (paper Table 1).

For DEL and DUP rows, length = len(read_depth) (the actual RDS length). Per dataset and class:
Total, <1000 (n), <1000 (%), <=3000 (n), <=3000 (%), Gain (n) (= <=3000 - <1000), Gain (%) (of Total).
Percentages have 2 decimals. Pass all donors of a benchmark (training and test folders together).

  python scripts/analysis/length_distribution.py \
      --dataset HGSVC3=$D/finetune/hgsvc3_grch38/raw_labeled_npy,$D/test/hgsvc3_grch38/raw_labeled_npy \
      --dataset Chaisson=$D/finetune/chaisson/raw_labeled_npy,$D/test/chaisson/raw_labeled_npy \
      --out table1.csv --latex table1.tex
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_common import load_rows, parse_named_dirs, raw_files, write_latex_table  # noqa: E402

COLUMNS = ["dataset", "class", "Total", "<1000 (n)", "<1000 (%)", "≤3000 (n)", "≤3000 (%)", "Gain (n)", "Gain (%)"]
CLASSES = (("DUP", "<DUP>"), ("DEL", "<DEL>"))


def lengths_by_class(folders):
    out = {label: [] for _, label in CLASSES}
    files = raw_files(folders)
    if not files:
        raise SystemExit(f"no *_labeled_data.npy files in {', '.join(map(str, folders))}")
    for path in files:
        for row in load_rows(path):
            label = str(row[5])
            if label in out:
                out[label].append(len(row[4]))
    return out


def summarise(name: str, lengths) -> list:
    rows = []
    for short, label in CLASSES:
        values = lengths[label]
        total = len(values)
        lt1000 = sum(1 for v in values if v < 1000)
        le3000 = sum(1 for v in values if v <= 3000)
        pct = lambda n: round(100.0 * n / total, 2) if total else 0.0  # noqa: E731
        rows.append([name, short, total, lt1000, pct(lt1000), le3000, pct(le3000), le3000 - lt1000, pct(le3000 - lt1000)])
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Target-length distribution of DEL/DUP rows (Table 1).")
    parser.add_argument("--dataset", action="append", required=True, help="NAME=DIR[,DIR...] (repeatable)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--latex", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = []
    for name, folders in parse_named_dirs(args.dataset, "--dataset"):
        rows.extend(summarise(name, lengths_by_class(folders)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    if args.latex:
        body = [[r[0], r[1], f"{r[2]:,}", f"{r[3]:,}", f"{r[4]:.2f}", f"{r[5]:,}", f"{r[6]:.2f}", f"{r[7]:,}", f"{r[8]:.2f}"] for r in rows]
        write_latex_table(args.latex, COLUMNS, body, caption="Lengths (RDS positions) of DEL and DUP targets.",
                          label="tab:length_distribution", align="llrrrrrrr")
    for r in rows:
        print(f"{r[0]} {r[1]}: total {r[2]:,}  <1000 {r[3]:,} ({r[4]:.2f}%)  <=3000 {r[5]:,} ({r[6]:.2f}%)  gain {r[7]:,} ({r[8]:.2f}%)")
    print(f"Wrote {args.out}" + (f" and {args.latex}" if args.latex else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
