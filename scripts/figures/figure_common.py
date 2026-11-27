"""Matplotlib setup and helpers shared by the revision figure scripts."""
from __future__ import annotations

import os
from pathlib import Path

_cache_root = Path(os.environ.get("WPCP_CACHE_ROOT", Path.cwd() / ".cache")).resolve()
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METRICS = [
    ("precision_del", "P DEL"), ("recall_del", "R DEL"), ("f1_del", "F1 DEL"),
    ("precision_dup", "P DUP"), ("recall_dup", "R DUP"), ("f1_dup", "F1 DUP"),
    ("precision_overall", "P macro"), ("recall_overall", "R macro"), ("f1_overall", "F1 macro"),
]
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]


def save(fig, out_prefix) -> list:
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = out_prefix.with_name(out_prefix.name + f".{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def grouped_bars(ax, table: pd.DataFrame, title: str, label_col: str = "method"):
    """Bars per method for the nine metrics, with ± SD error bars where an `<metric>_sd` value exists."""
    n_methods = len(table)
    width = 0.8 / max(n_methods, 1)
    x = np.arange(len(METRICS))
    for i, (_, row) in enumerate(table.iterrows()):
        values = [float(row[m]) for m, _ in METRICS]
        errs = []
        for m, _ in METRICS:
            sd = pd.to_numeric(pd.Series([row.get(m + "_sd", np.nan)]), errors="coerce").iloc[0]
            errs.append(float(sd) if pd.notna(sd) else 0.0)
        has_err = any(e > 0 for e in errs)
        ax.bar(x - 0.4 + width * (i + 0.5), values, width, label=str(row[label_col]), color=PALETTE[i % len(PALETTE)],
               yerr=errs if has_err else None, capsize=2 if has_err else 0, error_kw={"elinewidth": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in METRICS])
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=min(n_methods, 5), loc="upper left")
