#!/usr/bin/env python3
"""Label counts per donor and per set (Table S1, HGSVC3 construction table, old vs new arrays).

Usage:
  python scripts/analysis/label_counts.py --set hgsvc3_test=$WPCP_DATA_ROOT/test/hgsvc3_grch38/raw_labeled_npy \
      --set chaisson_test=$WPCP_DATA_ROOT/test/chaisson/raw_labeled_npy --out label_counts.csv

Rows: set, sample, n_targets, n_del, n_dup, n_nocall, plus one TOTAL row per set.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_common import load_rows, parse_named_dirs, raw_files, sample_name  # noqa: E402

COLUMNS = ["set", "sample", "n_targets", "n_del", "n_dup", "n_nocall"]


def count_set(name: str, folders) -> list:
    rows, total = [], Counter()
    files = raw_files(folders)
    if not files:
        raise SystemExit(f"--set {name}: no *_labeled_data.npy files in {', '.join(map(str, folders))}")
    for path in files:
        labels = Counter(str(r[5]) for r in load_rows(path))
        n = sum(labels.values())
        rows.append([name, sample_name(path), n, labels["<DEL>"], labels["<DUP>"], labels["<NO-CALL>"]])
        total.update(labels)
        total["n"] += n
    rows.append([name, "TOTAL", total["n"], total["<DEL>"], total["<DUP>"], total["<NO-CALL>"]])
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Label counts per donor and per set.")
    parser.add_argument("--set", dest="sets", action="append", required=True, help="NAME=DIR[,DIR...] (repeatable)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = []
    for name, folders in parse_named_dirs(args.sets, "--set"):
        rows.extend(count_set(name, folders))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    for row in rows:
        if row[1] == "TOTAL":
            print(f"{row[0]}: targets {row[2]:,}  DEL {row[3]:,}  DUP {row[4]:,}  NO-CALL {row[5]:,}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
