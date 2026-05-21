#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

_cache_root = Path(os.environ.get("WPCP_CACHE_ROOT", Path.cwd() / ".cache")).resolve()
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = [
    ("precision_del", "Precision DEL"),
    ("precision_dup", "Precision DUP"),
    ("precision_overall", "Precision Overall"),
    ("recall_del", "Recall DEL"),
    ("recall_dup", "Recall DUP"),
    ("recall_overall", "Recall Overall"),
    ("f1_del", "F1 DEL"),
    ("f1_dup", "F1 DUP"),
    ("f1_overall", "F1 Overall"),
]

REQUIRED_COLUMNS = ["ep"] + [metric for metric, _ in METRICS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot a grouped bar chart comparing one selected epoch per model "
            "across the nine CNV metrics."
        )
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more metrics CSV paths.",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="Optional model labels. If provided, count must match --inputs.",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=20,
        help="One epoch to use for all inputs unless --epochs is provided. Default: 20.",
    )
    parser.add_argument(
        "--epochs",
        nargs="*",
        type=int,
        default=None,
        help="Optional epoch per input. Count must match --inputs.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output image path, e.g. figures/metric_bars.png.",
    )
    parser.add_argument("--title", default=None, help="Optional figure title.")
    parser.add_argument("--dpi", type=int, default=200, help="Saved figure DPI.")
    parser.add_argument(
        "--figsize",
        nargs=2,
        type=float,
        metavar=("WIDTH", "HEIGHT"),
        default=(16.0, 7.0),
        help="Figure size in inches. Default: 16 7.",
    )
    parser.add_argument(
        "--ylim",
        nargs=2,
        type=float,
        metavar=("YMIN", "YMAX"),
        default=(0.0, 1.0),
        help="Y-axis limits. Default: 0 1.",
    )
    parser.add_argument(
        "--ytick-step",
        type=float,
        default=None,
        help="Optional y-axis major tick spacing, e.g. 0.05 for more ticks.",
    )
    return parser.parse_args()


def load_epoch_row(csv_path: Path, epoch: int) -> pd.Series:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Metrics CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {', '.join(missing)}")

    df = df[REQUIRED_COLUMNS].copy()
    df["ep"] = pd.to_numeric(df["ep"], errors="coerce")
    for metric, _ in METRICS:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    df["ep"] = df["ep"].astype(int)
    row = df[df["ep"] == epoch]
    if row.empty:
        available = ", ".join(str(value) for value in sorted(df["ep"].unique()))
        raise ValueError(
            f"Epoch {epoch} was not found in {csv_path}. Available epochs: {available}"
        )
    return row.iloc[0]


def derive_default_labels(paths: list[Path]) -> list[str]:
    return [path.stem for path in paths]


def main() -> None:
    args = parse_args()

    input_paths = [Path(path) for path in args.inputs]
    labels = args.labels if args.labels else derive_default_labels(input_paths)
    epochs = args.epochs if args.epochs else [args.epoch] * len(input_paths)

    if len(labels) != len(input_paths):
        raise ValueError(
            f"Expected {len(input_paths)} labels, received {len(labels)}."
        )
    if len(epochs) != len(input_paths):
        raise ValueError(
            f"Expected {len(input_paths)} epochs, received {len(epochs)}."
        )

    rows = [
        (label, epoch, load_epoch_row(path, epoch))
        for path, label, epoch in zip(input_paths, labels, epochs)
    ]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_keys = [metric for metric, _ in METRICS]
    metric_labels = [label for _, label in METRICS]
    x = np.arange(len(metric_keys))
    n_models = len(rows)
    width = min(0.8 / max(n_models, 1), 0.22)

    # fig, ax = plt.subplots(figsize=tuple(args.figsize))
    # colors = list(plt.get_cmap("tab10").colors)
    # Larger / bold font settings
    TITLE_SIZE = 20
    LABEL_SIZE = 17
    TICK_SIZE = 14
    LEGEND_SIZE = 14

    plt.rcParams.update({
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
    })

    fig, ax = plt.subplots(figsize=tuple(args.figsize))
    colors = list(plt.get_cmap("tab10").colors)

    for idx, (label, epoch, row) in enumerate(rows):
        values = [float(row[metric]) for metric in metric_keys]
        offset = (idx - (n_models - 1) / 2) * width
        legend_label = f"{label}"
        ax.bar(
            x + offset,
            values,
            width=width,
            label=legend_label,
            color=colors[idx % len(colors)],
            alpha=0.9,
        )

    # ax.set_xticks(x)
    # ax.set_xticklabels(metric_labels, rotation=30, ha="right")
    # ax.set_ylabel("Metric")
    ax.set_xticks(x)
    ax.set_xticklabels(
        metric_labels,
        rotation=30,
        ha="right",
        fontsize=TICK_SIZE,
        fontweight="bold",
    )

    ax.set_ylabel("Metric", fontsize=LABEL_SIZE, fontweight="bold")

    ax.tick_params(axis="y", labelsize=TICK_SIZE)
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")








    ax.set_ylim(args.ylim[0], args.ylim[1])
    if args.ytick_step is not None:
        if args.ytick_step <= 0:
            raise ValueError("--ytick-step must be > 0 when provided.")
        ticks = np.arange(args.ylim[0], args.ylim[1] + args.ytick_step * 0.5, args.ytick_step)
        ax.set_yticks(ticks)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)




    # if args.title:
    #     ax.set_title(args.title)
    if args.title:
        ax.set_title(args.title, fontsize=TITLE_SIZE, fontweight="bold")


    #ax.legend(frameon=False, ncol=min(n_models, 4), loc="upper center", bbox_to_anchor=(0.5, 1.13))
    legend = ax.legend(
        frameon=False,
        ncol=min(n_models, 4),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        fontsize=LEGEND_SIZE,
    )

    for text in legend.get_texts():
        text.set_fontweight("bold")



    fig.tight_layout()
    fig.savefig(output_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved metric bar plot to: {output_path}")


if __name__ == "__main__":
    main()
