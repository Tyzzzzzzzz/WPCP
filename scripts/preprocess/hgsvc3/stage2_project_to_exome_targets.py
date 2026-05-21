#!/usr/bin/env python3
"""Project HGSVC3 per-sample SV intervals onto 1KG exome target BED rows.

Stage 2 creates exon-target-level label CSVs. It follows a first-overlap rule:
if a target overlaps multiple truth events, the first overlapping Stage 1 event
decides the output label. DEL/DUP conflicts are still recorded for auditing.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


DEFAULT_DATA_ROOT = Path(os.environ.get("WPCP_DATA_ROOT", "data"))
DEFAULT_HGSVC3_ROOT = Path(os.environ.get("WPCP_HGSVC3_ROOT", DEFAULT_DATA_ROOT / "reference" / "hgsvc3"))
DEFAULT_BED = DEFAULT_HGSVC3_ROOT / "20130108.exome.targets.1kg.bed"
DEFAULT_STAGE1_DIR = DEFAULT_HGSVC3_ROOT / "per_sample_cnv_labels_phase3_1kg_npy"
DEFAULT_OUT_DIR = DEFAULT_HGSVC3_ROOT / "per_sample_exon_labels_phase3_1kg_npy"

VALID_LABELS = {"<DEL>", "<DUP>"}


@dataclass(frozen=True)
class Target:
    index: int
    chrom: str
    start: int
    end: int


@dataclass(frozen=True)
class Event:
    chrom: str
    start: int
    end: int
    label: str
    order: int


def to_chr_name(value: object) -> str:
    token = str(value).strip()
    if token.lower().startswith("chr"):
        token = token[3:]
    token_upper = token.upper()
    if token_upper in {"X", "Y", "M", "MT"}:
        token = token_upper
    return f"chr{token}"


def chrom_sort_key(chrom: str) -> tuple[int, str]:
    token = chrom[3:] if chrom.lower().startswith("chr") else chrom
    token_upper = token.upper()
    if token.isdigit():
        return (int(token), "")
    special = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    return (special.get(token_upper, 100), token_upper)


def load_targets(bed_path: Path) -> tuple[list[Target], dict[str, list[Target]]]:
    targets: list[Target] = []
    by_chrom: dict[str, list[Target]] = defaultdict(list)

    with bed_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                raise ValueError(f"BED line {line_no} has fewer than 3 columns")
            chrom = to_chr_name(fields[0])
            start = int(fields[1])
            end = int(fields[2])
            if end <= start:
                raise ValueError(f"BED line {line_no} has invalid interval: {start}-{end}")
            target = Target(index=len(targets), chrom=chrom, start=start, end=end)
            targets.append(target)
            by_chrom[chrom].append(target)

    for chrom in by_chrom:
        by_chrom[chrom].sort(key=lambda target: (target.start, target.end, target.index))

    return targets, by_chrom


def load_events(csv_path: Path) -> dict[str, list[Event]]:
    events_by_chrom: dict[str, list[Event]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"chromosome", "exonstart", "exonend", "projected_cnv"}
        if set(reader.fieldnames or []) != required:
            raise ValueError(f"Unexpected header in {csv_path}: {reader.fieldnames}")

        for order, row in enumerate(reader):
            label = row["projected_cnv"]
            if label not in VALID_LABELS:
                raise ValueError(f"Unexpected Stage 1 label in {csv_path}: {label}")
            chrom = to_chr_name(row["chromosome"])
            start = int(row["exonstart"])
            end = int(row["exonend"])
            if end <= start:
                raise ValueError(f"Invalid Stage 1 interval in {csv_path}: {start}-{end}")
            events_by_chrom[chrom].append(Event(chrom, start, end, label, order))

    for chrom in events_by_chrom:
        events_by_chrom[chrom].sort(key=lambda event: (event.start, event.end, event.order))

    return events_by_chrom


def ordered_labels(events: list[Event]) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()
    for event in events:
        if event.label not in seen:
            labels.append(event.label)
            seen.add(event.label)
    return labels


def project_sample(
    sample: str,
    stage1_csv: Path,
    targets: list[Target],
    targets_by_chrom: dict[str, list[Target]],
    sample_out_csv: Path,
    overlap_writer: csv.writer,
    conflict_writer: csv.writer,
) -> dict[str, int]:
    events_by_chrom = load_events(stage1_csv)
    assigned = ["<NO-CALL>"] * len(targets)
    conflict_flags = [False] * len(targets)

    for chrom, chrom_targets in targets_by_chrom.items():
        events = events_by_chrom.get(chrom, [])
        if not events:
            continue

        active: list[Event] = []
        next_event = 0

        for target in chrom_targets:
            # Inclusive overlap: event_start <= target_end and
            # event_end >= target_start. Keep that behavior for consistency.
            while next_event < len(events) and events[next_event].start <= target.end:
                active.append(events[next_event])
                next_event += 1

            active = [event for event in active if event.end >= target.start]
            if not active:
                continue

            labels = ordered_labels(active)
            first_event = active[0]
            assigned[target.index] = first_event.label
            is_conflict = "<DEL>" in labels and "<DUP>" in labels
            conflict_flags[target.index] = is_conflict

            num_del = sum(1 for event in active if event.label == "<DEL>")
            num_dup = sum(1 for event in active if event.label == "<DUP>")
            overlap_labels = "|".join(labels)

            overlap_writer.writerow(
                [
                    sample,
                    target.chrom,
                    target.start,
                    target.end,
                    first_event.label,
                    len(active),
                    overlap_labels,
                    num_del,
                    num_dup,
                    first_event.chrom,
                    first_event.start,
                    first_event.end,
                    first_event.label,
                ]
            )

            if is_conflict:
                conflict_writer.writerow(
                    [
                        sample,
                        target.chrom,
                        target.start,
                        target.end,
                        first_event.label,
                        len(active),
                        overlap_labels,
                        num_del,
                        num_dup,
                    ]
                )

    counts = Counter(assigned)
    num_conflict = sum(1 for flag in conflict_flags if flag)

    with sample_out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["chromosome", "exonstart", "exonend", "projected_cnv"])
        for target, label in zip(targets, assigned):
            writer.writerow([target.chrom, target.start, target.end, label])

    return {
        "num_del": counts["<DEL>"],
        "num_dup": counts["<DUP>"],
        "num_nocall": counts["<NO-CALL>"],
        "num_conflict": num_conflict,
        "total": len(targets),
    }


def discover_stage1_csvs(stage1_dir: Path) -> list[Path]:
    csvs = [
        path
        for path in stage1_dir.glob("*.csv")
        if path.name not in {"summary.csv", "overlap_cases.csv", "conflict_cases.csv"}
    ]
    return sorted(csvs, key=lambda path: path.stem)


def convert(args: argparse.Namespace) -> None:
    targets, targets_by_chrom = load_targets(args.bed)
    stage1_csvs = discover_stage1_csvs(args.stage1_dir)

    if args.expected_samples is not None and len(stage1_csvs) != args.expected_samples:
        raise RuntimeError(
            f"Expected {args.expected_samples} Stage 1 sample CSVs, found {len(stage1_csvs)}"
        )
    if args.expected_targets is not None and len(targets) != args.expected_targets:
        raise RuntimeError(
            f"Expected {args.expected_targets} BED targets, found {len(targets)}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    overlap_path = args.out_dir / "overlap_cases.csv"
    conflict_path = args.out_dir / "conflict_cases.csv"
    summary_path = args.out_dir / "summary.csv"
    samples_path = args.out_dir / "matched_samples.txt"
    run_summary_path = args.out_dir / "run_summary.txt"

    samples = [path.stem for path in stage1_csvs]
    samples_path.write_text("\n".join(samples) + "\n", encoding="utf-8")

    summaries: list[tuple[str, dict[str, int]]] = []

    with overlap_path.open("w", encoding="utf-8", newline="") as overlap_handle, conflict_path.open(
        "w", encoding="utf-8", newline=""
    ) as conflict_handle:
        overlap_writer = csv.writer(overlap_handle)
        conflict_writer = csv.writer(conflict_handle)

        overlap_writer.writerow(
            [
                "sample",
                "chromosome",
                "exonstart",
                "exonend",
                "assigned_label",
                "overlap_event_count",
                "overlap_labels",
                "num_overlap_del",
                "num_overlap_dup",
                "first_event_chromosome",
                "first_event_start",
                "first_event_end",
                "first_event_label",
            ]
        )
        conflict_writer.writerow(
            [
                "sample",
                "chromosome",
                "exonstart",
                "exonend",
                "assigned_label",
                "overlap_event_count",
                "overlap_labels",
                "num_overlap_del",
                "num_overlap_dup",
            ]
        )

        for idx, stage1_csv in enumerate(stage1_csvs, start=1):
            sample = stage1_csv.stem
            print(f"[{idx}/{len(stage1_csvs)}] Projecting {sample}", flush=True)
            sample_out_csv = args.out_dir / f"{sample}.csv"
            sample_summary = project_sample(
                sample=sample,
                stage1_csv=stage1_csv,
                targets=targets,
                targets_by_chrom=targets_by_chrom,
                sample_out_csv=sample_out_csv,
                overlap_writer=overlap_writer,
                conflict_writer=conflict_writer,
            )
            summaries.append((sample, sample_summary))

    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "num_del", "num_dup", "num_nocall", "num_conflict", "total"])
        for sample, summary in summaries:
            writer.writerow(
                [
                    sample,
                    summary["num_del"],
                    summary["num_dup"],
                    summary["num_nocall"],
                    summary["num_conflict"],
                    summary["total"],
                ]
            )

    total_summary = Counter()
    for _, summary in summaries:
        total_summary.update(summary)

    run_summary_path.write_text(
        "\n".join(
            [
                f"bed={args.bed}",
                f"stage1_dir={args.stage1_dir}",
                f"out_dir={args.out_dir}",
                f"samples={len(stage1_csvs)}",
                f"targets={len(targets)}",
                f"total_del={total_summary['num_del']}",
                f"total_dup={total_summary['num_dup']}",
                f"total_nocall={total_summary['num_nocall']}",
                f"total_conflict={total_summary['num_conflict']}",
                f"total_rows={total_summary['total']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Wrote per-sample exon-label CSVs to: {args.out_dir}")
    print(f"Wrote summary: {summary_path}")
    print(f"Wrote overlap audit: {overlap_path}")
    print(f"Wrote conflict audit: {conflict_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Project HGSVC3 Stage 1 CNV intervals onto exome target BED rows."
    )
    parser.add_argument("--bed", type=Path, default=DEFAULT_BED)
    parser.add_argument("--stage1_dir", type=Path, default=DEFAULT_STAGE1_DIR)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--expected_samples", type=int, default=32)
    parser.add_argument("--expected_targets", type=int, default=193637)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
