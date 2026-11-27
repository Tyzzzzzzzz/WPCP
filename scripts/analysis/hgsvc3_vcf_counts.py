#!/usr/bin/env python3
"""HGSVC3 VCF and construction counts for the revised HGSVC3 section (R1-M1).

From the release VCF and the donor lists:
- records by SVTYPE; records carried (any allele "1") by at least one donor;
- |SVLEN| quantiles of carried DEL and INS records;
- label rows that come from INS -> DUP (stage-2 overlap_cases.csv: assigned label <DUP>);
- mobile-element insertions among those DUP label rows, if the VCF header (or --annotation_table) has an
  MEI / repeat annotation; otherwise "not annotated in the release" (nothing is inferred).
From the build outputs:
- per split (one --samples file per split): donors, rows, empty rows, trimmed rows, DEL/DUP conflicts,
  skipped chromosomes (stage-2 summary.csv);
- the target file's rows and repeated intervals (--targets);
- the six shared donors' frac_equal (--chaisson_check, compare_with_chaisson_arrays.py output).

Writes hgsvc3_construction.csv (section, split, item, value) and hgsvc3_construction.tex into --out_dir.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_common import write_latex_table  # noqa: E402

MEI_PATTERN = re.compile(r"mobile|\bMEI?\b|\bME_|transpos|repeat|\bLINE\b|\bSINE\b|\bAlu\b|\bSVA\b|\bL1\b|RepeatMasker|rmsk|\bTE\b",
                         re.IGNORECASE)
NOT_ANNOTATED = "not annotated in the release"


def read_list(path: Path):
    return [l.split("#", 1)[0].strip() for l in Path(path).read_text().splitlines() if l.split("#", 1)[0].strip()]


def open_text(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "rt")


def parse_info(text: str) -> dict:
    out = {}
    for item in text.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
        elif item:
            out[item] = ""
    return out


def carries(gt: str) -> bool:
    return any(a == "1" for a in re.split(r"[|/]", gt))


def scan_vcf(vcf: Path, donors: set):
    mei_keys = {}
    by_type, carried_by_type = Counter(), Counter()
    svlen = defaultdict(list)
    ins_tags = defaultdict(set)  # (chrom, pos) -> set of MEI tag values on INS records
    missing_donors = None
    with open_text(vcf) as handle:
        for line in handle:
            if line.startswith("##INFO=<"):
                m_id = re.search(r"ID=([^,>]+)", line)
                m_desc = re.search(r'Description="([^"]*)"', line)
                key, desc = (m_id.group(1) if m_id else ""), (m_desc.group(1) if m_desc else "")
                if MEI_PATTERN.search(key) or MEI_PATTERN.search(desc):
                    mei_keys[key] = desc
                continue
            if line.startswith("#CHROM"):
                header = line.rstrip("\n").split("\t")
                idx = [i for i, s in enumerate(header) if s in donors]
                missing_donors = sorted(donors - set(header[9:]))
                continue
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            info = parse_info(f[7])
            svtype = info.get("SVTYPE", "NA")
            by_type[svtype] += 1
            gt_i = f[8].split(":").index("GT") if "GT" in f[8].split(":") else None
            is_carried = gt_i is not None and any(carries(f[i].split(":")[gt_i]) for i in idx if gt_i < len(f[i].split(":")))
            if is_carried:
                carried_by_type[svtype] += 1
                if svtype in ("DEL", "INS") and "SVLEN" in info:
                    try:
                        svlen[svtype].append(abs(int(info["SVLEN"].split(",")[0])))
                    except ValueError:
                        pass
            if svtype == "INS":
                tags = {f"{k}={info[k]}" if info[k] else k for k in mei_keys if k in info and info[k] not in (".", "NA", "None")}
                if tags:
                    ins_tags[(f[0], int(f[1]))] |= tags
    return {"mei_keys": mei_keys, "by_type": by_type, "carried": carried_by_type, "svlen": svlen, "ins_tags": ins_tags,
            "missing_donors": missing_donors or []}


def annotation_table_tags(path: Path):
    """Optional release annotation table: rows with CHROM/POS (or ID) and MEI/repeat columns."""
    tags = defaultdict(set)
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        cols = [c for c in (reader.fieldnames or []) if MEI_PATTERN.search(c)]
        chrom_col = next((c for c in reader.fieldnames or [] if c.upper() in ("CHROM", "#CHROM", "CHR")), None)
        pos_col = next((c for c in reader.fieldnames or [] if c.upper() in ("POS", "START")), None)
        if not cols or chrom_col is None or pos_col is None:
            return cols, tags
        for row in reader:
            for c in cols:
                v = (row.get(c) or "").strip()
                if v and v not in (".", "NA", "None", "0", "False"):
                    tags[(row[chrom_col], int(row[pos_col]))].add(f"{c}={v}")
    return cols, tags


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="HGSVC3 VCF and construction counts.")
    parser.add_argument("--vcf", type=Path, required=True)
    parser.add_argument("--samples", type=Path, nargs="+", required=True, help="One or more sample-list files (one per split).")
    parser.add_argument("--overlap_cases", type=Path, required=True, help="Stage-2 overlap_cases.csv")
    parser.add_argument("--build_summary", type=Path, required=True, help="Stage-2 summary.csv")
    parser.add_argument("--chaisson_check", type=Path, default=None, help="compare_with_chaisson_arrays.py CSV (optional)")
    parser.add_argument("--targets", type=Path, default=None, help="Target BED, to count rows and repeated intervals (optional)")
    parser.add_argument("--annotation_table", type=Path, default=None,
                        help="Optional release annotation table (annotation_table/ folder) with MEI/repeat columns.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output folder (created if missing).")
    args = parser.parse_args(argv)

    splits = {Path(p).stem: read_list(p) for p in args.samples}
    donor_split = {s: name for name, ss in splits.items() for s in ss}
    donors = set(donor_split)
    rows = []  # section, split, item, value

    vcf = scan_vcf(args.vcf, donors)
    if vcf["missing_donors"]:
        raise SystemExit(f"Donors not in the VCF: {vcf['missing_donors']}")
    for t, n in sorted(vcf["by_type"].items()):
        rows.append(["vcf", "all", f"records SVTYPE={t}", n])
    rows.append(["vcf", "all", "records total", sum(vcf["by_type"].values())])
    for t, n in sorted(vcf["carried"].items()):
        rows.append(["vcf", "all", f"records carried by >=1 of the {len(donors)} donors, SVTYPE={t}", n])
    for t in ("DEL", "INS"):
        values = np.asarray(vcf["svlen"].get(t, []), dtype=float)
        if values.size:
            for q in (0, 5, 25, 50, 75, 95, 100):
                rows.append(["vcf", "all", f"|SVLEN| {t} carried, q{q}", int(np.percentile(values, q))])

    tags = dict(vcf["ins_tags"])
    mei_source = "VCF header INFO: " + ", ".join(sorted(vcf["mei_keys"])) if vcf["mei_keys"] else ""
    if args.annotation_table:
        cols, extra = annotation_table_tags(args.annotation_table)
        for k, v in extra.items():
            tags.setdefault(k, set()).update(v)
        if cols:
            mei_source = (mei_source + "; " if mei_source else "") + f"annotation table columns: {', '.join(cols)}"
    annotated = bool(mei_source)
    rows.append(["mei", "all", "MEI/repeat annotation source", mei_source or NOT_ANNOTATED])

    with args.overlap_cases.open() as handle:
        cases = list(csv.DictReader(handle))
    for name in splits:
        # first_event_label is the first overlapping call's label; stage 1 writes INS as <DUP> (ECOLE-format <INS>)
        dup_rows = [c for c in cases if c["first_event_label"] in ("<DUP>", "<INS>") and not c["assigned_label"].startswith("dropped")
                    and donor_split.get(c["sample"]) == name]
        rows.append(["labels", name, "DUP label rows from INS (first_event_label; stage 1 maps INS -> <DUP>)", len(dup_rows)])
        if annotated:
            n_mei = sum(1 for c in dup_rows if tags.get((c["first_event_chromosome"], int(c["first_event_start"]))))
            rows.append(["mei", name, "DUP label rows whose INS carries an MEI/repeat tag", n_mei])
        else:
            rows.append(["mei", name, "DUP label rows whose INS carries an MEI/repeat tag", NOT_ANNOTATED])

    with args.build_summary.open() as handle:
        summary = list(csv.DictReader(handle))
    for name in splits:
        part = [r for r in summary if donor_split.get(r["sample"]) == name]
        skipped = Counter(c for r in part for c in (r.get("chromosomes_skipped") or "").split(";") if c)
        rows += [
            ["build", name, "donors", len(part)],
            ["build", name, "rows", sum(int(r["rows"]) for r in part)],
            ["build", name, "DEL rows", sum(int(r["num_del"]) for r in part)],
            ["build", name, "DUP rows", sum(int(r["num_dup"]) for r in part)],
            ["build", name, "NO-CALL rows", sum(int(r["num_nocall"]) for r in part)],
            ["build", name, "empty rows", sum(int(r["num_empty"]) for r in part)],
            ["build", name, "trimmed rows", sum(int(r["num_trimmed"]) for r in part)],
            ["build", name, "DEL/DUP conflicts", sum(int(r["num_conflict"]) for r in part)],
            ["build", name, "skipped chromosomes (donors)", "; ".join(f"{c} ({n})" for c, n in sorted(skipped.items())) or "none"],
        ]

    if args.targets:
        intervals = [tuple(l.split("\t")[:3]) for l in args.targets.read_text().splitlines() if l.strip()]
        counts = Counter(intervals)
        repeated = {k: v for k, v in counts.items() if v > 1}
        rows += [["targets", "all", "target rows", len(intervals)],
                 ["targets", "all", "intervals appearing more than once", len(repeated)],
                 ["targets", "all", "rows in repeated intervals", sum(repeated.values())]]
    if args.chaisson_check:
        with args.chaisson_check.open() as handle:
            for r in csv.DictReader(handle):
                rows.append(["chaisson_check", "all", f"frac_equal {r['sample']}", r.get("frac_equal") or r.get("status", "")])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv, out_tex = args.out_dir / "hgsvc3_construction.csv", args.out_dir / "hgsvc3_construction.tex"
    with out_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["section", "split", "item", "value"])
        writer.writerows(rows)
    write_latex_table(out_tex, ["Section", "Split", "Item", "Value"],
                      [[r[0], r[1], r[2], f"{r[3]:,}" if isinstance(r[3], int) else r[3]] for r in rows],
                      caption="HGSVC3 release and benchmark construction counts.", label="tab:hgsvc3_construction", align="lllr")
    for r in rows:
        print(f"{r[0]:15s} {r[1]:28s} {r[2]}: {r[3]}")
    print(f"Wrote {out_csv} and {out_tex}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
