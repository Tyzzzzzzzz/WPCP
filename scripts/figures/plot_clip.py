#!/usr/bin/env python3
"""Per-benchmark bar plots of WPCP against CLIP-pretrained WPCP, from table_clip.csv.

  python scripts/figures/plot_clip.py --table tables/table_clip.csv --out figures/fig_clip
      # -> fig_clip_chaisson.pdf/.png and fig_clip_hgsvc3.pdf/.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_common import grouped_bars, pd, plt, save  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CLIP figures (one per benchmark).")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output prefix; '_<benchmark>' is appended")
    args = parser.parse_args(argv)
    table = pd.read_csv(args.table)
    if table.empty:
        raise SystemExit(f"{args.table} has no rows")
    for benchmark, part in table.groupby("benchmark", sort=False):
        fig, ax = plt.subplots(figsize=(11, 4.2))
        grouped_bars(ax, part.reset_index(drop=True), f"{benchmark}: WPCP vs CLIP-pretrained WPCP")
        fig.tight_layout()
        for path in save(fig, args.out.with_name(f"{args.out.name}_{benchmark}")):
            print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
