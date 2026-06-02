#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


LABEL_TO_STANDARD = {
    "<NO-CALL>": "NO-CALL",
    "NO-CALL": "NO-CALL",
    "NOCALL": "NO-CALL",
    "0": "NO-CALL",
    0: "NO-CALL",
    "<DUP>": "DUP",
    "DUP": "DUP",
    "DUPLICATION": "DUP",
    "GAIN": "DUP",
    "AMP": "DUP",
    "1": "DUP",
    1: "DUP",
    "<DEL>": "DEL",
    "DEL": "DEL",
    "DELETION": "DEL",
    "LOSS": "DEL",
    "2": "DEL",
    2: "DEL",
}


@dataclass(frozen=True)
class RawTarget:
    chrom: int
    start: int
    end: int
    label: str


@dataclass(frozen=True)
class CnvCall:
    chrom: int
    start: int
    end: int
    label: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Project conventional CNV-tool calls onto the exact raw npy exon rows "
            "used by WPCP/ECOLE standard evaluation."
        )
    )
    parser.add_argument("--tool", required=True, choices=("exomedepth", "cnvkit", "generic"))
    parser.add_argument("--raw_data_dir", required=True, help="Folder containing *_labeled_data.npy test files.")
    parser.add_argument("--calls_dir", required=True, help="Folder containing per-sample CNV call files.")
    parser.add_argument("--output_dir", required=True, help="Output folder for standard prediction CSVs.")
    parser.add_argument(
        "--call_glob",
        default=None,
        help=(
            "Optional glob pattern inside calls_dir. Use {sample} as placeholder, "
            "for example '{sample}*.csv'. Default searches common csv/tsv/cns/txt extensions."
        ),
    )
    parser.add_argument(
        "--missing_call_file",
        choices=("error", "nocall"),
        default="error",
        help="Use nocall only when a missing tool output should mean no CNV calls.",
    )
    parser.add_argument(
        "--conflict_label",
        choices=("NO-CALL", "DEL", "DUP"),
        default="NO-CALL",
        help=(
            "Deprecated under the default first-overlap rule. Kept for compatibility "
            "with older commands."
        ),
    )
    parser.add_argument("--cnvkit_del_log2", type=float, default=-0.35)
    parser.add_argument("--cnvkit_dup_log2", type=float, default=0.35)
    parser.add_argument("--chrom_col", default=None, help="Generic override for chromosome column.")
    parser.add_argument("--start_col", default=None, help="Generic override for start column.")
    parser.add_argument("--end_col", default=None, help="Generic override for end column.")
    parser.add_argument("--type_col", default=None, help="Generic override for CNV type/label column.")
    parser.add_argument("--summary_csv", default=None, help="Optional per-sample projection summary CSV.")
    return parser.parse_args()


def chrom_to_int(value: object) -> int:
    token = str(value).strip()
    if token.lower().startswith("chr"):
        token = token[3:]
    token = token.upper()
    if token == "Y":
        return 23
    if token == "X":
        return 24
    return int(token)


def standard_label(value: object) -> str:
    if value in LABEL_TO_STANDARD:
        return LABEL_TO_STANDARD[value]
    token = str(value).strip().upper()
    if token in LABEL_TO_STANDARD:
        return LABEL_TO_STANDARD[token]
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if not pd.isna(numeric):
        numeric_int = int(numeric)
        if numeric_int in LABEL_TO_STANDARD:
            return LABEL_TO_STANDARD[numeric_int]
    raise ValueError(f"Unsupported label value: {value!r}")


def load_raw_targets(raw_path: Path) -> list[RawTarget]:
    rows = np.load(raw_path, allow_pickle=True)
    targets: list[RawTarget] = []
    for row in rows:
        targets.append(
            RawTarget(
                chrom=chrom_to_int(row[1]),
                start=int(row[2]),
                end=int(row[3]),
                label=standard_label(row[5]),
            )
        )
    return targets


def read_table(path: Path) -> pd.DataFrame:
    if path.stat().st_size == 0:
        return pd.DataFrame()
    suffix = path.suffix.lower()
    if suffix in {".tsv", ".cns", ".cnr", ".bed"}:
        return pd.read_csv(path, sep="\t", comment="#")
    if suffix == ".csv":
        return pd.read_csv(path, comment="#")
    return pd.read_csv(path, sep=None, engine="python", comment="#")


def find_column(df: pd.DataFrame, candidates: Iterable[str], explicit: str | None = None) -> str | None:
    if explicit is not None:
        if explicit not in df.columns:
            raise ValueError(f"Requested column {explicit!r} not found. Available: {list(df.columns)}")
        return explicit
    lowered = {str(col).lower(): str(col) for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def infer_interval_columns(df: pd.DataFrame, args: argparse.Namespace) -> tuple[str, str, str]:
    chrom_col = find_column(df, ("chr", "chrom", "chromosome", "seqnames"), args.chrom_col)
    start_col = find_column(df, ("start", "loc.start", "start.pos", "begin"), args.start_col)
    end_col = find_column(df, ("end", "loc.end", "end.pos", "stop"), args.end_col)
    missing = [
        name
        for name, value in (("chromosome", chrom_col), ("start", start_col), ("end", end_col))
        if value is None
    ]
    if missing:
        raise ValueError(f"Could not infer required columns {missing}. Available: {list(df.columns)}")
    return chrom_col, start_col, end_col


def labels_from_exomedepth(df: pd.DataFrame, args: argparse.Namespace) -> pd.Series:
    type_col = find_column(df, ("type", "cnv.type", "cnv", "call", "label"), args.type_col)
    if type_col is None:
        raise ValueError(f"Could not infer ExomeDepth type column. Available: {list(df.columns)}")
    return df[type_col].map(standard_label)


def labels_from_cnvkit(df: pd.DataFrame, args: argparse.Namespace) -> pd.Series:
    type_col = find_column(df, ("type", "cnv", "call", "label"), args.type_col)
    if type_col is not None:
        return df[type_col].map(standard_label)

    cn_col = find_column(df, ("cn", "copy_number", "copy.number"))
    if cn_col is not None:
        cn = pd.to_numeric(df[cn_col], errors="coerce")
        labels = pd.Series("NO-CALL", index=df.index, dtype=object)
        labels.loc[cn < 2] = "DEL"
        labels.loc[cn > 2] = "DUP"
        return labels

    log2_col = find_column(df, ("log2", "segmean", "segment_mean"))
    if log2_col is not None:
        log2 = pd.to_numeric(df[log2_col], errors="coerce")
        labels = pd.Series("NO-CALL", index=df.index, dtype=object)
        labels.loc[log2 <= args.cnvkit_del_log2] = "DEL"
        labels.loc[log2 >= args.cnvkit_dup_log2] = "DUP"
        return labels

    raise ValueError(
        "Could not infer CNVkit call labels. Expected a type/call column, cn column, or log2 column. "
        f"Available: {list(df.columns)}"
    )


def labels_from_generic(df: pd.DataFrame, args: argparse.Namespace) -> pd.Series:
    type_col = find_column(df, ("type", "cnv.type", "cnv", "call", "label"), args.type_col)
    if type_col is None:
        raise ValueError(
            "Generic projection requires --type_col or an inferable type/call/label column. "
            f"Available: {list(df.columns)}"
        )
    return df[type_col].map(standard_label)


def load_calls(path: Path, args: argparse.Namespace) -> list[CnvCall]:
    df = read_table(path)
    if df.empty:
        return []

    chrom_col, start_col, end_col = infer_interval_columns(df, args)
    if args.tool == "exomedepth":
        labels = labels_from_exomedepth(df, args)
    elif args.tool == "cnvkit":
        labels = labels_from_cnvkit(df, args)
    else:
        labels = labels_from_generic(df, args)

    calls: list[CnvCall] = []
    for row_idx, row in df.iterrows():
        label = str(labels.loc[row_idx])
        if label == "NO-CALL":
            continue
        start = int(row[start_col])
        end = int(row[end_col])
        if end <= start:
            continue
        calls.append(
            CnvCall(
                chrom=chrom_to_int(row[chrom_col]),
                start=start,
                end=end,
                label=label,
            )
        )
    return calls


def candidate_call_files(calls_dir: Path, sample: str, call_glob: str | None) -> list[Path]:
    if call_glob:
        return sorted(calls_dir.glob(call_glob.format(sample=sample)))
    patterns = [
        f"{sample}*.csv",
        f"{sample}*.tsv",
        f"{sample}*.cns",
        f"{sample}*.cnr",
        f"{sample}*.txt",
    ]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(calls_dir.glob(pattern))
    return sorted(set(files))


def find_call_file(calls_dir: Path, sample: str, args: argparse.Namespace) -> Path | None:
    files = candidate_call_files(calls_dir, sample, args.call_glob)
    if not files:
        return None
    if len(files) > 1:
        raise ValueError(
            f"Multiple call files found for sample {sample}. Use --call_glob to disambiguate: "
            + ", ".join(str(path) for path in files)
        )
    return files[0]


def overlap_bases(left_start: int, left_end: int, right_start: int, right_end: int) -> int:
    return max(0, min(left_end, right_end) - max(left_start, right_start))


def project_calls(targets: list[RawTarget], calls: list[CnvCall], conflict_label: str) -> tuple[list[str], int]:
    calls_by_chrom: dict[int, list[CnvCall]] = {}
    for call in calls:
        calls_by_chrom.setdefault(call.chrom, []).append(call)
    for chrom in calls_by_chrom:
        calls_by_chrom[chrom].sort(key=lambda call: (call.start, call.end))

    predictions: list[str] = []
    conflict_count = 0
    for target in targets:
        assigned_label = "NO-CALL"
        overlap_labels: set[str] = set()
        chrom_calls = calls_by_chrom.get(target.chrom, [])
        for call in chrom_calls:
            if call.end <= target.start:
                continue
            if call.start >= target.end:
                break
            overlap = overlap_bases(target.start, target.end, call.start, call.end)
            if overlap <= 0:
                continue

            if assigned_label == "NO-CALL":
                assigned_label = call.label
            overlap_labels.add(call.label)

        if "DEL" in overlap_labels and "DUP" in overlap_labels:
            conflict_count += 1
        predictions.append(assigned_label)
    return predictions, conflict_count


def sample_from_raw_path(raw_path: Path) -> str:
    match = re.match(r"(?P<sample>.+?)_labeled_data\.npy$", raw_path.name)
    if match is None:
        raise ValueError(f"Raw data file name does not match *_labeled_data.npy: {raw_path}")
    return match.group("sample")


def write_prediction_csv(path: Path, targets: list[RawTarget], predictions: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["chr", "start", "end", "predicted_label", "ground_truth_label"])
        for target, prediction in zip(targets, predictions):
            writer.writerow([target.chrom, target.start, target.end, prediction, target.label])


def main() -> None:
    args = parse_args()
    raw_data_dir = Path(args.raw_data_dir).resolve()
    calls_dir = Path(args.calls_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    summary_csv = Path(args.summary_csv).resolve() if args.summary_csv else output_dir / "projection_summary.csv"

    if not raw_data_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_data_dir}")
    if not calls_dir.is_dir():
        raise FileNotFoundError(f"Calls directory does not exist: {calls_dir}")

    summary_rows = []
    raw_paths = sorted(raw_data_dir.glob("*_labeled_data.npy"))
    if not raw_paths:
        raise FileNotFoundError(f"No *_labeled_data.npy files found under {raw_data_dir}")

    for raw_path in raw_paths:
        sample = sample_from_raw_path(raw_path)
        targets = load_raw_targets(raw_path)
        call_path = find_call_file(calls_dir, sample, args)
        if call_path is None:
            if args.missing_call_file == "error":
                raise FileNotFoundError(f"No CNV call file found for sample {sample} under {calls_dir}")
            calls: list[CnvCall] = []
            call_file_label = ""
        else:
            calls = load_calls(call_path, args)
            call_file_label = str(call_path)

        predictions, conflict_count = project_calls(targets, calls, args.conflict_label)
        output_path = output_dir / f"{raw_path.stem}.csv"
        write_prediction_csv(output_path, targets, predictions)

        pred_counts = pd.Series(predictions).value_counts().to_dict()
        summary_rows.append(
            {
                "sample": sample,
                "raw_rows": len(targets),
                "call_file": call_file_label,
                "call_rows_used": len(calls),
                "pred_nocall": int(pred_counts.get("NO-CALL", 0)),
                "pred_dup": int(pred_counts.get("DUP", 0)),
                "pred_del": int(pred_counts.get("DEL", 0)),
                "conflict_rows": conflict_count,
                "output_csv": str(output_path),
            }
        )
        print(
            f"{sample}: raw_rows={len(targets)} calls_used={len(calls)} "
            f"pred_del={pred_counts.get('DEL', 0)} pred_dup={pred_counts.get('DUP', 0)} "
            f"pred_nocall={pred_counts.get('NO-CALL', 0)} conflicts={conflict_count}"
        )

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    print(f"Saved projection summary: {summary_csv}")
    print(f"Saved standard predictions: {output_dir}")


if __name__ == "__main__":
    main()
