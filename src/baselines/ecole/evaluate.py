#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque

import numpy as np
import pandas as pd


LABEL_TO_ID = {
    "<NO-CALL>": 0,
    "NO-CALL": 0,
    "nocall": 0,
    "0": 0,
    0: 0,
    "<DUP>": 1,
    "DUP": 1,
    "dup": 1,
    "duplication": 1,
    "1": 1,
    1: 1,
    "<DEL>": 2,
    "DEL": 2,
    "del": 2,
    "deletion": 2,
    "2": 2,
    2: 2,
}

FILL_COLUMNS = [
    "ep",
    "sample",
    "raw_rows",
    "predicted_directly",
    "filled",
    "filled_true_del",
    "filled_true_dup",
    "filled_true_nocall",
    "filled_pred_del",
    "filled_pred_dup",
    "filled_pred_nocall",
    "unmatched_predictions",
]

COLUMNS = [
    "ep",
    "precision_del",
    "precision_dup",
    "precision_overall",
    "recall_del",
    "recall_dup",
    "recall_overall",
    "f1_del",
    "f1_dup",
    "f1_overall",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute ECOLE benchmark metrics from raw usable-RDS npy rows and "
            "prediction CSVs."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--outputs_root", help="Folder containing per-epoch prediction CSV folders (names ending in <N>ep).")
    source.add_argument("--predictions_dir", help="Score this one folder of prediction CSVs (no epoch folder needed).")
    parser.add_argument("--run_label", default="0", help="Value written to the ep column with --predictions_dir (default 0).")
    parser.add_argument("--raw_data_dir", required=True, help="Folder containing raw *_labeled_data.npy files.")
    parser.add_argument("--output_csv", required=True, help="Output plot-compatible metrics CSV.")
    parser.add_argument("--round", type=int, default=3, help="Decimal places for output metrics.")
    parser.add_argument(
        "--fill_summary_csv",
        default=None,
        help="Optional CSV with fill counts: one row per donor plus TOTAL (per evaluated folder). "
        "The metric CSV is the same with or without this option.",
    )
    return parser.parse_args()


def chr_to_int(value: object) -> int:
    token = str(value).strip()
    if token.lower().startswith("chr"):
        token = token[3:]
    token = token.upper()
    if token == "Y":
        return 23
    if token == "X":
        return 24
    return int(token)


def label_to_int(value: object) -> int:
    if value in LABEL_TO_ID:
        return LABEL_TO_ID[value]
    token = str(value).strip()
    if token in LABEL_TO_ID:
        return LABEL_TO_ID[token]
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        raise ValueError(f"Unsupported label value: {value!r}")
    numeric_int = int(numeric)
    if numeric_int not in (0, 1, 2):
        raise ValueError(f"Unsupported numeric label value: {value!r}")
    return numeric_int


def prediction_label_column(df: pd.DataFrame) -> str:
    if "predicted_label" in df.columns:
        return "predicted_label"
    raise ValueError("Prediction CSV is missing required column: predicted_label")


def ground_truth_label_column(df: pd.DataFrame) -> str:
    if "ground_truth_label" in df.columns:
        return "ground_truth_label"
    if "semi_ground_truth_label" in df.columns:
        return "semi_ground_truth_label"
    raise ValueError("Prediction CSV is missing ground_truth_label/semi_ground_truth_label")


def row_key(chr_value: object, start: object, end: object) -> tuple[int, int, int]:
    return chr_to_int(chr_value), int(start), int(end)


def load_raw_targets(raw_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = np.load(raw_path, allow_pickle=True)
    chr_values = np.asarray([chr_to_int(row[1]) for row in rows], dtype=np.int64)
    starts = np.asarray([int(row[2]) for row in rows], dtype=np.int64)
    ends = np.asarray([int(row[3]) for row in rows], dtype=np.int64)
    labels = np.asarray([label_to_int(row[5]) for row in rows], dtype=np.int64)
    return chr_values, starts, ends, labels


def load_prediction_rows(prediction_path: Path) -> pd.DataFrame:
    df = pd.read_csv(prediction_path)
    required = {"chr", "start", "end"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{prediction_path} is missing required columns: {sorted(missing)}")
    prediction_label_column(df)
    ground_truth_label_column(df)
    return df


def assign_exact_predictions(
    raw_chr: np.ndarray,
    raw_start: np.ndarray,
    raw_end: np.ndarray,
    prediction_df: pd.DataFrame,
) -> tuple[np.ndarray, int]:
    key_to_indices: dict[tuple[int, int, int], Deque[int]] = defaultdict(deque)
    for idx, (chr_id, start, end) in enumerate(zip(raw_chr, raw_start, raw_end)):
        key_to_indices[(int(chr_id), int(start), int(end))].append(idx)

    predictions = np.full(raw_chr.shape[0], -1, dtype=np.int64)
    unmatched_predictions = 0
    label_col = prediction_label_column(prediction_df)
    for row in prediction_df.itertuples(index=False):
        row_dict = row._asdict()
        key = row_key(row_dict["chr"], row_dict["start"], row_dict["end"])
        if key_to_indices[key]:
            predictions[key_to_indices[key].popleft()] = label_to_int(row_dict[label_col])
        else:
            unmatched_predictions += 1
    return predictions, unmatched_predictions


def fill_symmetric(predictions: np.ndarray, raw_chr: np.ndarray, raw_start: np.ndarray, raw_end: np.ndarray) -> np.ndarray:
    filled = predictions.copy()
    for chr_id in sorted(set(raw_chr.tolist())):
        chr_indices = np.where(raw_chr == chr_id)[0]
        order = np.lexsort((raw_end[chr_indices], raw_start[chr_indices]))
        sorted_indices = chr_indices[order]

        for pos, idx in enumerate(sorted_indices):
            if filled[idx] != -1:
                continue

            left_label = None
            left_dist = None
            for left_pos in range(pos - 1, -1, -1):
                candidate = sorted_indices[left_pos]
                if filled[candidate] != -1:
                    left_label = int(filled[candidate])
                    left_dist = pos - left_pos
                    break

            right_label = None
            right_dist = None
            for right_pos in range(pos + 1, len(sorted_indices)):
                candidate = sorted_indices[right_pos]
                if filled[candidate] != -1:
                    right_label = int(filled[candidate])
                    right_dist = right_pos - pos
                    break

            if left_label is None and right_label is None:
                filled[idx] = 0
            elif left_label is None:
                filled[idx] = right_label
            elif right_label is None:
                filled[idx] = left_label
            elif left_label == right_label:
                filled[idx] = left_label
            elif left_dist < right_dist:
                filled[idx] = left_label
            elif right_dist < left_dist:
                filled[idx] = right_label
            else:
                filled[idx] = 0
    return filled


def fill_ecole(predictions: np.ndarray, raw_chr: np.ndarray, raw_start: np.ndarray, raw_end: np.ndarray) -> np.ndarray:
    filled = predictions.copy()
    for chr_id in sorted(set(raw_chr.tolist())):
        chr_indices = np.where(raw_chr == chr_id)[0]
        order = np.lexsort((raw_end[chr_indices], raw_start[chr_indices]))
        sorted_indices = chr_indices[order]

        original = filled[sorted_indices].copy()
        chr_filled = np.zeros(original.shape[0], dtype=np.int64)
        for pos, value in enumerate(original):
            if value != -1:
                chr_filled[pos] = int(value)
                continue

            scores = [0.0, 0.0, 0.0]
            left_counter = 0
            left_pointer = pos
            while left_counter < 1 and left_pointer > 0:
                left_pointer -= 1
                if original[left_pointer] == -1:
                    continue
                left_counter += 1
                scores[int(original[left_pointer])] += float(abs(left_counter)) ** -2

            right_counter = 0
            right_pointer = pos
            while right_counter < 2 and right_pointer < len(original) - 1:
                right_pointer += 1
                if original[right_pointer] == -1:
                    continue
                right_counter += 1
                scores[int(original[right_pointer])] += float(abs(right_counter)) ** -2

            chr_filled[pos] = int(np.argmax(np.asarray(scores)))
        filled[sorted_indices] = chr_filled
    return filled


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_id: int) -> tuple[float, float, float]:
    tp = float(np.sum((y_true == class_id) & (y_pred == class_id)))
    fp = float(np.sum((y_true != class_id) & (y_pred == class_id)))
    fn = float(np.sum((y_true == class_id) & (y_pred != class_id)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def build_metric_row(epoch: int, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    precision_del, recall_del, f1_del = compute_binary_metrics(y_true, y_pred, 2)
    precision_dup, recall_dup, f1_dup = compute_binary_metrics(y_true, y_pred, 1)
    return {
        "ep": int(epoch) if isinstance(epoch, (int, np.integer)) else epoch,
        "precision_del": precision_del,
        "precision_dup": precision_dup,
        "precision_overall": (precision_del + precision_dup) / 2.0,
        "recall_del": recall_del,
        "recall_dup": recall_dup,
        "recall_overall": (recall_del + recall_dup) / 2.0,
        "f1_del": f1_del,
        "f1_dup": f1_dup,
        "f1_overall": (f1_del + f1_dup) / 2.0,
    }


def parse_epoch_dir_name(name: str) -> int | None:
    match = re.search(r"(?P<ep>\d+)ep$", name)
    if match is None:
        return None
    return int(match.group("ep"))


def discover_epoch_dirs(outputs_root: Path) -> list[tuple[int, Path]]:
    direct = []
    for child in sorted(outputs_root.iterdir(), key=lambda path: path.name):
        if child.is_dir():
            epoch = parse_epoch_dir_name(child.name)
            if epoch is not None:
                direct.append((epoch, child))
    if direct:
        return sorted(direct, key=lambda item: item[0])

    nested = []
    for config_dir in sorted((path for path in outputs_root.iterdir() if path.is_dir()), key=lambda path: path.name):
        for child in sorted(config_dir.iterdir(), key=lambda path: path.name):
            if child.is_dir():
                epoch = parse_epoch_dir_name(child.name)
                if epoch is not None:
                    nested.append((epoch, child))
    return sorted(nested, key=lambda item: item[0])


def fill_row(epoch, sample: str, raw_labels: np.ndarray, direct: np.ndarray, filled_pred: np.ndarray, unmatched: int) -> dict:
    """Fill counts for one donor: which targets were predicted directly and which were filled (and with what)."""
    was_filled = direct == -1
    true_f, pred_f = raw_labels[was_filled], filled_pred[was_filled]
    return {
        "ep": epoch,
        "sample": sample,
        "raw_rows": int(raw_labels.shape[0]),
        "predicted_directly": int(np.sum(~was_filled)),
        "filled": int(np.sum(was_filled)),
        "filled_true_del": int(np.sum(true_f == 2)),
        "filled_true_dup": int(np.sum(true_f == 1)),
        "filled_true_nocall": int(np.sum(true_f == 0)),
        "filled_pred_del": int(np.sum(pred_f == 2)),
        "filled_pred_dup": int(np.sum(pred_f == 1)),
        "filled_pred_nocall": int(np.sum(pred_f == 0)),
        "unmatched_predictions": int(unmatched),
    }


def compute_epoch_metrics(epoch: int, epoch_dir: Path, raw_data_dir: Path, fill_rows: list | None = None) -> tuple[dict[str, float | int], dict[str, int]]:
    y_true_parts = []
    y_pred_parts = []
    donor_fill_rows = []
    summary = {
        "raw_rows": 0,
        "prediction_rows": 0,
        "missing_filled_rows": 0,
        "unmatched_prediction_rows": 0,
    }

    for raw_path in sorted(raw_data_dir.glob("*_labeled_data.npy")):
        prediction_path = epoch_dir / f"{raw_path.stem}.csv"
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Prediction CSV not found for {raw_path.name}: {prediction_path}")

        raw_chr, raw_start, raw_end, raw_labels = load_raw_targets(raw_path)
        prediction_df = load_prediction_rows(prediction_path)
        direct_predictions, unmatched = assign_exact_predictions(raw_chr, raw_start, raw_end, prediction_df)
        missing_count = int(np.sum(direct_predictions == -1))
        filled_predictions = fill_ecole(direct_predictions, raw_chr, raw_start, raw_end)
        donor_fill_rows.append(
            fill_row(epoch, raw_path.name.replace("_labeled_data.npy", ""), raw_labels, direct_predictions, filled_predictions, unmatched)
        )

        y_true_parts.append(raw_labels)
        y_pred_parts.append(filled_predictions)
        summary["raw_rows"] += int(raw_labels.shape[0])
        summary["prediction_rows"] += int(len(prediction_df))
        summary["missing_filled_rows"] += missing_count
        summary["unmatched_prediction_rows"] += unmatched

    if not y_true_parts:
        raise FileNotFoundError(f"No *_labeled_data.npy files found under {raw_data_dir}")

    if fill_rows is not None:
        total = {key: sum(row[key] for row in donor_fill_rows) for key in FILL_COLUMNS[2:]}
        fill_rows.extend(donor_fill_rows + [{"ep": epoch, "sample": "TOTAL", **total}])

    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    return build_metric_row(epoch, y_true, y_pred), summary


def run_label_value(label: str):
    """--run_label as written to the ep column: an integer when it is one (so 0 stays 0), else the text."""
    text = str(label).strip()
    return int(text) if text.lstrip("-").isdigit() else text


def main() -> None:
    args = parse_args()
    raw_data_dir = Path(args.raw_data_dir).resolve()
    output_csv = Path(args.output_csv).resolve()
    if not raw_data_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_data_dir}")

    if args.predictions_dir is not None:
        predictions_dir = Path(args.predictions_dir).resolve()
        if not predictions_dir.is_dir():
            raise FileNotFoundError(f"Predictions folder does not exist: {predictions_dir}")
        epoch_dirs = [(run_label_value(args.run_label), predictions_dir)]
    else:
        outputs_root = Path(args.outputs_root).resolve()
        if not outputs_root.is_dir():
            raise FileNotFoundError(f"Outputs root does not exist: {outputs_root}")
        epoch_dirs = discover_epoch_dirs(outputs_root)
        if not epoch_dirs:
            raise FileNotFoundError(f"No epoch prediction folders found under {outputs_root}")

    rows = []
    fill_rows: list = []
    for epoch, epoch_dir in epoch_dirs:
        row, summary = compute_epoch_metrics(epoch, epoch_dir, raw_data_dir, fill_rows)
        rows.append(row)
        print(
            f"epoch={epoch} raw_rows={summary['raw_rows']} "
            f"prediction_rows={summary['prediction_rows']} "
            f"filled_missing={summary['missing_filled_rows']} "
            f"unmatched_predictions={summary['unmatched_prediction_rows']}"
        )

    df = pd.DataFrame(rows, columns=COLUMNS).sort_values("ep").reset_index(drop=True)
    df = df.round(args.round)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} ECOLE metric rows to: {output_csv}")
    if args.fill_summary_csv:
        fill_path = Path(args.fill_summary_csv).resolve()
        fill_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(fill_rows, columns=FILL_COLUMNS).to_csv(fill_path, index=False)
        print(f"Saved fill summary to: {fill_path}")


if __name__ == "__main__":
    main()
