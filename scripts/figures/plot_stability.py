#!/usr/bin/env python3
"""Stability figure: macro F1 against x_chunk (1-5, at y_bins 30) and against y_bins (10, 20, 30, 64, none, at
x_chunk 3) on the validation donors. DEL and DUP F1 are thin lines; the default (3, 30) is marked.

  python scripts/figures/plot_stability.py --table tables/table_stability.csv --out figures/fig_stability
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_common import pd, plt, save  # noqa: E402

Y_ORDER = ["10", "20", "30", "64", "none"]


def parse(setting: str):
    m = re.match(r"x(\d+)_y(\w+)$", str(setting))
    return (int(m.group(1)), m.group(2)) if m else (None, None)


def panel(ax, xs, rows, xlabel, default_x):
    ax.plot(xs, rows["f1_overall"], "-o", color="#4C72B0", lw=2, label="macro F1")
    ax.plot(xs, rows["f1_del"], "-", color="#C44E52", lw=0.9, alpha=0.8, label="DEL F1")
    ax.plot(xs, rows["f1_dup"], "-", color="#55A868", lw=0.9, alpha=0.8, label="DUP F1")
    for x, v, lab in zip(xs, rows["f1_overall"], rows["label"]):
        if lab == default_x:
            ax.plot([x], [v], marker="*", ms=16, color="#DD8452", zorder=5, label="default (3, 30)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("F1 (validation donors)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stability figure (x_chunk and y_bins).")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output prefix (writes .pdf and .png)")
    args = parser.parse_args(argv)
    t = pd.read_csv(args.table, dtype={"setting": str})
    t[["x", "y"]] = t["setting"].apply(lambda s: pd.Series(parse(s)))
    xs = t[t.y == "30"].sort_values("x").assign(label=lambda d: d.x.astype(str))
    ys = t[t.x == 3].copy()
    ys = ys[ys.y.isin(Y_ORDER)].assign(order=lambda d: d.y.map(Y_ORDER.index)).sort_values("order").assign(label=lambda d: d.y)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panel(axes[0], list(xs.x), xs, "x_chunk (y_bins = 30)", "3")
    panel(axes[1], list(range(len(ys))), ys, "y_bins (x_chunk = 3)", "30")
    axes[1].set_xticks(list(range(len(ys))))
    axes[1].set_xticklabels(list(ys.y))
    fig.tight_layout()
    for path in save(fig, args.out):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
