#!/usr/bin/env python3
"""Check the GRCh38 HGSVC3 build against ECOLE's Chaisson arrays for the donors in both benchmarks.

Six donors are in both benchmarks (HG00513, HG00731, HG00732, NA19238, NA19239, NA19240). Built from
the same alignments, target file, depth tool and labelling code, their depth rows must equal the
Chaisson rows. Rows are matched by (chr, start, end) as multisets (duplicate intervals occur), and the
depth arrays are compared exactly after casting to float64. Chromosome names are compared without a
leading "chr" (``22`` and ``chr22`` match); each side's naming is recorded in ``chaisson_chr_style`` and
``new_chr_style`` (``chr``, ``bare`` or ``mixed``). Labels are not compared (the call sets differ), and rows
only in the new build are expected (Chaisson drops <INV> rows).

Exit code 1 if a donor present on both sides has frac_equal < --min_match.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SHARED_DONORS = ["HG00513", "HG00731", "HG00732", "NA19238", "NA19239", "NA19240"]

COLUMNS = [
    "sample",
    "chaisson_rows",
    "new_rows",
    "coord_matched",
    "depth_equal",
    "frac_equal",
    "chaisson_only",
    "new_only",
    "chaisson_empty",
    "new_empty",
    "chaisson_chr_style",
    "new_chr_style",
    "status",
]


def norm_chrom(chrom: object) -> str:
    """Chromosome name without a leading 'chr'/'CHR', so '22' and 'chr22' match."""
    text = str(chrom)
    return text[3:] if text[:3].lower() == "chr" else text


def chr_style(names) -> str:
    styles = {"chr" if str(n)[:3].lower() == "chr" else "bare" for n in names}
    if not styles:
        return ""
    return styles.pop() if len(styles) == 1 else "mixed"


def read_sample_list(path: Path) -> List[str]:
    return [line.split("#", 1)[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.split("#", 1)[0].strip()]


def find_array(folders: Sequence[Path], sample: str) -> Optional[Path]:
    for folder in folders:
        candidate = Path(folder) / f"{sample}_labeled_data.npy"
        if candidate.is_file():
            return candidate
    return None


def load_rows(path: Path, chromosomes: Optional[set]) -> Tuple[List[Tuple[Tuple[str, int, int], np.ndarray]], str]:
    """Rows keyed by (normalised chromosome, start, end), and the file's chromosome naming style."""
    data = np.load(path, allow_pickle=True)
    rows = []
    names = set()
    for row in data:
        chrom = norm_chrom(row[1])
        if chromosomes is not None and chrom not in chromosomes:
            continue
        names.add(str(row[1]))
        depth = np.asarray(row[4], dtype=np.float64).reshape(-1)
        rows.append(((chrom, int(row[2]), int(row[3])), depth))
    return rows, chr_style(names)


def compare_rows(chaisson: List[Tuple[Tuple[str, int, int], np.ndarray]], new: List[Tuple[Tuple[str, int, int], np.ndarray]]) -> Dict[str, object]:
    by_key_new: Dict[Tuple[str, int, int], List[np.ndarray]] = defaultdict(list)
    for key, depth in new:
        by_key_new[key].append(depth)
    by_key_chaisson: Dict[Tuple[str, int, int], List[np.ndarray]] = defaultdict(list)
    for key, depth in chaisson:
        by_key_chaisson[key].append(depth)

    coord_matched = 0
    depth_equal = 0
    for key, chaisson_list in by_key_chaisson.items():
        new_list = by_key_new.get(key, [])
        coord_matched += min(len(chaisson_list), len(new_list))
        used = [False] * len(new_list)
        for chaisson_depth in chaisson_list:
            for j, new_depth in enumerate(new_list):
                if not used[j] and np.array_equal(chaisson_depth, new_depth):
                    used[j] = True
                    depth_equal += 1
                    break

    chaisson_rows = len(chaisson)
    return {
        "chaisson_rows": chaisson_rows,
        "new_rows": len(new),
        "coord_matched": coord_matched,
        "depth_equal": depth_equal,
        "frac_equal": (depth_equal / chaisson_rows) if chaisson_rows else float("nan"),
        "chaisson_only": chaisson_rows - coord_matched,
        "new_only": len(new) - coord_matched,
        "chaisson_empty": sum(1 for _, d in chaisson if d.size == 0),
        "new_empty": sum(1 for _, d in new if d.size == 0),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--new_dir", type=Path, required=True, help="Folder of the new <S>_labeled_data.npy arrays.")
    parser.add_argument("--chaisson_dir", type=Path, action="append", required=True,
                        help="Chaisson raw folder (repeatable: finetune and test).")
    parser.add_argument("--samples", nargs="+", default=None,
                        help="Donor IDs or one sample-list file (default: the six shared donors).")
    parser.add_argument("--out_csv", type=Path, required=True)
    parser.add_argument("--min_match", type=float, default=0.999)
    parser.add_argument("--chromosomes", nargs="+", default=None,
                        help="Compare only these chromosomes on both sides (e.g. chr22).")
    args = parser.parse_args(argv)

    samples = SHARED_DONORS
    if args.samples:
        if len(args.samples) == 1 and Path(args.samples[0]).is_file():
            samples = read_sample_list(Path(args.samples[0]))
        else:
            samples = list(args.samples)
    chromosomes = {norm_chrom(c) for c in args.chromosomes} if args.chromosomes else None

    rows = []
    failed = []
    for sample in samples:
        chaisson_path = find_array(args.chaisson_dir, sample)
        new_path = find_array([args.new_dir], sample)
        if chaisson_path is None or new_path is None:
            side = "missing_chaisson" if chaisson_path is None else "missing_new"
            if chaisson_path is None and new_path is None:
                side = "missing_both"
            print(f"WARNING: {sample} not found ({side}); not compared.", file=sys.stderr)
            rows.append({"sample": sample, "status": side})
            continue
        chaisson_rows, chaisson_style = load_rows(chaisson_path, chromosomes)
        new_rows, new_style = load_rows(new_path, chromosomes)
        result = compare_rows(chaisson_rows, new_rows)
        result["chaisson_chr_style"], result["new_chr_style"] = chaisson_style, new_style
        frac = result["frac_equal"]
        ok = frac == frac and frac >= args.min_match  # NaN (no Chaisson rows) fails
        result["status"] = "ok" if ok else "below_min_match"
        if not ok:
            failed.append(sample)
        rows.append({"sample": sample, **result})
        print(f"{sample}: chaisson_rows={result['chaisson_rows']} new_rows={result['new_rows']} "
              f"coord_matched={result['coord_matched']} depth_equal={result['depth_equal']} frac_equal={frac:.6f}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            out = {c: row.get(c, "") for c in COLUMNS}
            if isinstance(out["frac_equal"], float):
                out["frac_equal"] = f"{out['frac_equal']:.6f}"
            writer.writerow(out)
    print(f"Wrote {args.out_csv}")

    if failed:
        print(f"FAIL: frac_equal < {args.min_match} for: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
