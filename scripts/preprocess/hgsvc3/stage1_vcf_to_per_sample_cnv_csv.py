#!/usr/bin/env python3
"""Convert HGSVC3 multi-sample SV VCF into per-sample CNV interval CSVs.

Stage 1 intentionally stays at the VCF interval level. It does not create
exon-level NO-CALL rows; that requires a later overlap against the WES target
BED.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_DATA_ROOT = Path(os.environ.get("WPCP_DATA_ROOT", "data"))
DEFAULT_HGSVC3_ROOT = Path(os.environ.get("WPCP_HGSVC3_ROOT", DEFAULT_DATA_ROOT / "reference" / "hgsvc3"))
DEFAULT_VCF = DEFAULT_HGSVC3_ROOT / "variants_GRCh38_sv_insdel_sym_HGSVC2024v1.0.vcf.gz"
DEFAULT_NPY_DIR = Path(os.environ.get("WPCP_WES_NPY_DIR", DEFAULT_DATA_ROOT / "paired_wes_wgs_rds" / "wes_phase3_1kg"))
DEFAULT_OUT_DIR = DEFAULT_HGSVC3_ROOT / "per_sample_cnv_labels_phase3_1kg_npy"

LABEL_MAP = {
    "DEL": "<DEL>",
    "INS": "<DUP>",
}


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def parse_info(info_text: str) -> dict[str, str]:
    info: dict[str, str] = {}
    for item in info_text.split(";"):
        if not item:
            continue
        if "=" in item:
            key, value = item.split("=", 1)
            info[key] = value
        else:
            info[item] = ""
    return info


def parse_svlen(info: dict[str, str]) -> int | None:
    raw = info.get("SVLEN")
    if raw is None:
        return None
    first = raw.split(",", 1)[0]
    try:
        return int(first)
    except ValueError:
        return None


def genotype_carries_alt(gt: str) -> bool:
    """Treat any allele 1 as carrier, including 1|. and .|1."""
    alleles = re.split(r"[|/]", gt)
    return any(allele == "1" for allele in alleles)


def chrom_sort_key(chrom: str) -> tuple[int, str]:
    name = chrom.removeprefix("chr").removeprefix("CHR")
    if name.isdigit():
        return (int(name), "")
    special = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    upper = name.upper()
    if upper in special:
        return (special[upper], "")
    return (100, name)


def collect_npy_samples(npy_dir: Path) -> set[str]:
    if not npy_dir.is_dir():
        raise FileNotFoundError(f"NPY directory not found: {npy_dir}")
    return {path.stem for path in npy_dir.glob("*.npy") if path.is_file()}


def read_sample_list(path: Path) -> list[str]:
    samples: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.split("#", 1)[0].strip()
        if item:
            samples.append(item)
    return samples


def read_vcf_header(vcf_path: Path) -> list[str]:
    with open_text(vcf_path) as handle:
        for line in handle:
            if line.startswith("#CHROM"):
                fields = line.rstrip("\n").split("\t")
                return fields[9:]
    raise ValueError(f"VCF header line not found: {vcf_path}")


def convert(args: argparse.Namespace) -> None:
    vcf_path = args.vcf
    npy_dir = args.npy_dir
    out_dir = args.out_dir

    vcf_samples = read_vcf_header(vcf_path)
    if args.samples is not None:
        # --samples replaces the --npy_dir matching. Samples keep the VCF column order, so the
        # outputs are identical to the --npy_dir path for the same samples.
        listed = read_sample_list(args.samples)
        not_in_vcf = [sample for sample in listed if sample not in set(vcf_samples)]
        if not_in_vcf:
            raise RuntimeError(f"Samples not in the VCF: {', '.join(not_in_vcf)}")
        npy_samples = set(listed)
        sample_source = f"samples={args.samples}"
    else:
        npy_samples = collect_npy_samples(npy_dir)
        sample_source = f"npy_dir={npy_dir}"
    matched_samples = [sample for sample in vcf_samples if sample in npy_samples]

    if not matched_samples:
        raise RuntimeError("No overlapping samples between VCF and NPY directory")

    expected = args.expected_matched
    if expected is None:
        # unchanged default (32) for the --npy_dir path; with --samples, the number of listed samples
        expected = len(npy_samples) if args.samples is not None else 32
    if expected is not None and len(matched_samples) != expected:
        raise RuntimeError(
            f"Expected {expected} matched samples, found {len(matched_samples)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    matched_path = out_dir / "matched_samples.txt"
    matched_path.write_text("\n".join(matched_samples) + "\n", encoding="utf-8")

    sample_to_rows: dict[str, list[tuple[str, int, int, str]]] = {
        sample: [] for sample in matched_samples
    }
    sample_counts: dict[str, Counter[str]] = {sample: Counter() for sample in matched_samples}
    global_counts = Counter()

    sample_indices: list[tuple[str, int]] = [
        (sample, 9 + idx)
        for idx, sample in enumerate(vcf_samples)
        if sample in set(matched_samples)
    ]

    with open_text(vcf_path) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue

            fields = line.rstrip("\n").split("\t")
            if len(fields) < 10:
                global_counts["malformed_rows"] += 1
                continue

            chrom = fields[0]
            try:
                pos = int(fields[1])
            except ValueError:
                global_counts["bad_pos"] += 1
                continue

            info = parse_info(fields[7])
            svtype = info.get("SVTYPE")
            projected_cnv = LABEL_MAP.get(svtype or "")
            if projected_cnv is None:
                global_counts["unsupported_svtype"] += 1
                continue

            svlen = parse_svlen(info)
            if svtype == "DEL":
                if svlen is None:
                    global_counts["del_missing_svlen"] += 1
                    continue
                end = pos + abs(svlen)
            elif svtype == "INS":
                end = pos + 1
            else:
                continue

            if end <= pos:
                global_counts["bad_interval"] += 1
                continue

            format_keys = fields[8].split(":")
            try:
                gt_index = format_keys.index("GT")
            except ValueError:
                global_counts["missing_gt_format"] += 1
                continue

            for sample, field_idx in sample_indices:
                sample_value = fields[field_idx]
                sample_fields = sample_value.split(":")
                if gt_index >= len(sample_fields):
                    global_counts["missing_sample_gt"] += 1
                    continue

                gt = sample_fields[gt_index]
                if not genotype_carries_alt(gt):
                    continue

                sample_to_rows[sample].append((chrom, pos, end, projected_cnv))
                sample_counts[sample][projected_cnv] += 1
                global_counts[projected_cnv] += 1

    for sample, rows in sample_to_rows.items():
        rows.sort(key=lambda row: (chrom_sort_key(row[0]), row[1], row[2], row[3]))
        out_csv = out_dir / f"{sample}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["chromosome", "exonstart", "exonend", "projected_cnv"])
            writer.writerows(rows)

    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "num_del", "num_dup", "total"])
        for sample in matched_samples:
            num_del = sample_counts[sample]["<DEL>"]
            num_dup = sample_counts[sample]["<DUP>"]
            writer.writerow([sample, num_del, num_dup, num_del + num_dup])

    run_summary_path = out_dir / "run_summary.txt"
    run_summary_path.write_text(
        "\n".join(
            [
                f"vcf={vcf_path}",
                sample_source,
                f"out_dir={out_dir}",
                f"vcf_samples={len(vcf_samples)}",
                f"{'listed_samples' if args.samples is not None else 'npy_samples'}={len(npy_samples)}",
                f"matched_samples={len(matched_samples)}",
                f"total_del_rows={global_counts['<DEL>']}",
                f"total_dup_rows={global_counts['<DUP>']}",
                f"total_projected_rows={global_counts['<DEL>'] + global_counts['<DUP>']}",
                f"other_counts={dict(global_counts)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Matched samples: {len(matched_samples)}")
    print(f"Wrote per-sample CSVs to: {out_dir}")
    print(f"Wrote summary: {summary_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1 HGSVC3 VCF to per-sample CNV interval CSV conversion"
    )
    parser.add_argument("--vcf", type=Path, default=DEFAULT_VCF)
    parser.add_argument("--npy_dir", type=Path, default=DEFAULT_NPY_DIR)
    parser.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="Sample list (one ID per line, '#' comments allowed). Replaces the --npy_dir matching; "
        "every listed sample must be in the VCF.",
    )
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--expected_matched",
        type=int,
        default=None,
        help="Fail if the VCF/NPY sample overlap does not match this count "
        "(default: 32 with --npy_dir; the number of listed samples with --samples).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
