#!/usr/bin/env python3
"""Build a CRAM download manifest from the IGSR 1000 Genomes GRCh38 exome alignment index.

Input: ``1000genomes.exome.GRCh38DH.alignment.index`` (``##`` comment lines, a
``#CRAM CRAM_MD5 CRAI CRAI_MD5 BAS BAS_MD5`` header, tab-separated rows whose paths look like
``ftp:/ftp.1000genomes.ebi.ac.uk/vol1/ftp/.../data/<POP>/<SAMPLE>/exome_alignment/<file>``).

Output: the columns of ``configs/hgsvc3_grch38_exome_crams.tsv``
(``sample, population, split, cram_file, size_GB, cram_md5, crai_md5``). ``size_GB`` is left empty
because the index has no sizes. ``split`` is ``test`` for samples in ``--test_samples``, ``finetune``
for the others, or empty when ``--test_samples`` is not given.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

COLUMNS = ["sample", "population", "split", "cram_file", "size_GB", "cram_md5", "crai_md5"]


def read_sample_list(path: Path) -> List[str]:
    return [line.split("#", 1)[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.split("#", 1)[0].strip()]


def parse_index(index_path: Path) -> Dict[str, Dict[str, str]]:
    header: Optional[List[str]] = None
    entries: Dict[str, Dict[str, str]] = {}
    for line in Path(index_path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("##"):
            continue
        if line.startswith("#"):
            header = line.lstrip("#").split("\t")
            continue
        if header is None:
            raise SystemExit(f"No '#CRAM ...' header line before the first row in {index_path}")
        fields = dict(zip(header, line.split("\t")))
        cram_path = fields["CRAM"]
        parts = cram_path.split("/")
        try:
            idx = parts.index("exome_alignment")
        except ValueError:
            raise SystemExit(f"Unexpected CRAM path (no exome_alignment folder): {cram_path}")
        sample, population = parts[idx - 1], parts[idx - 2]
        if sample in entries:
            raise SystemExit(f"Sample {sample} appears twice in {index_path}")
        entries[sample] = {
            "sample": sample,
            "population": population,
            "cram_file": parts[-1],
            "cram_md5": fields.get("CRAM_MD5", ""),
            "crai_md5": fields.get("CRAI_MD5", ""),
        }
    return entries


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", type=Path, required=True, help="IGSR 1000genomes.exome.GRCh38DH.alignment.index")
    parser.add_argument("--samples", type=Path, required=True, help="Sample list, one ID per line ('#' comments allowed).")
    parser.add_argument("--test_samples", type=Path, default=None, help="Optional list of test donors (sets the split column).")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    entries = parse_index(args.index)
    samples = read_sample_list(args.samples)
    missing = [s for s in samples if s not in entries]
    if missing:
        raise SystemExit(f"Samples not in the index: {', '.join(missing)}")
    test = set(read_sample_list(args.test_samples)) if args.test_samples else None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for sample in samples:
            row = dict(entries[sample])
            row["split"] = "" if test is None else ("test" if sample in test else "finetune")
            row["size_GB"] = ""
            writer.writerow(row)
    print(f"Wrote {len(samples)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
