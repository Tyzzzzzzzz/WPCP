#!/usr/bin/env python3
"""Fig. 3: two-panel bar chart (upper Chaisson, lower HGSVC3) from the aggregated tables.

  python scripts/figures/plot_benchmarks.py --chaisson tables/table_chaisson.csv --hgsvc3 tables/table_hgsvc3.csv \
      --out figures/fig3_benchmarks          # -> fig3_benchmarks.pdf / .png
Error bars show ± SD where the table has one (methods with several seeds).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_common import grouped_bars, pd, plt, save  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chaisson", type=Path, required=True)
    parser.add_argument("--hgsvc3", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output prefix (writes .pdf and .png)")
    args = parser.parse_args(argv)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5))
    grouped_bars(axes[0], pd.read_csv(args.chaisson), "Chaisson test set")
    grouped_bars(axes[1], pd.read_csv(args.hgsvc3), "HGSVC3 test set")
    fig.tight_layout()
    for path in save(fig, args.out):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
