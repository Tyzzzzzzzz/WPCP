#!/usr/bin/env python3
"""Build runs_manifest.csv for aggregate_results.py from the revision's run tags and folder layout.

Conventions (docs/reproduction_commands.md): models in $M/<tag>/, predictions in $P/<benchmark>/<tag>/,
metrics in $S/<benchmark>/<tag>.csv with the fill counts in $S/<benchmark>/<tag>.fill.csv; baselines as
$S/<benchmark>/{exomedepth,cnvkit}.csv. Only runs whose metrics CSV exists are listed (use --require_all to
stop on a missing run instead), so the same script serves the A9 smoke subsets.

  python scripts/analysis/make_runs_manifest.py --models $M --predictions $P --metrics $S --out runs_manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

COLUMNS = ["benchmark", "method", "group", "seed", "setting", "metrics_csv", "fill_csv", "timing_train_json", "timing_predict_json"]
ABLATION = {"nowindow": "WPCP − windowing", "linear": "WPCP − CNN tokenizer", "nostats": "WPCP − stats token", "ecolebase": "ECOLE-like base"}


def planned_runs():
    """(benchmark, tag, method, group, seed, setting, kind) for every planned run."""
    runs = []
    for x in range(1, 6):
        runs.append(("hgsvc3_val5", f"stab-x{x}-y30", "WPCP", "stability", 1, f"x{x}_y30", "wpcp"))
    for y in ("10", "20", "64", "none"):
        runs.append(("hgsvc3_val5", f"stab-x3-y{y}", "WPCP", "stability", 1, f"x3_y{y}", "wpcp"))
    for s in range(1, 6):
        runs.append(("hgsvc3", f"wpcp-hgsvc3-s{s}", "WPCP-HGSVC3", "seed", s, "x3_y30", "wpcp"))
        runs.append(("hgsvc3", f"ecoleft-hgsvc3-s{s}", "ECOLE-FT-HGSVC3", "seed", s, "", "ecole"))
    runs.append(("chaisson", "wpcp-expert-s1", "WPCP-EXPERT", "main", 1, "x3_y30", "wpcp"))
    runs.append(("chaisson", "clip-wpcp-expert-s1", "CLIP-WPCP-EXPERT", "clip", 1, "x3_y30", "wpcp"))
    runs.append(("hgsvc3", "clip-wpcp-hgsvc3-s1", "CLIP-WPCP-HGSVC3", "clip", 1, "x3_y30", "wpcp"))
    for key, name in ABLATION.items():
        runs.append(("hgsvc3", f"abl-{key}-s1", name, "ablation", 1, key, "wpcp"))
    for b in ("hgsvc3", "chaisson"):
        runs.append((b, "ecole-base", "ECOLE", "main", "", "", "published"))
        runs.append((b, "ecoleft-expert", "ECOLE-FT-EXPERT", "main" if b == "chaisson" else "extra", "", "", "published"))
        runs.append((b, "exomedepth", "ExomeDepth", "main", "", "", "baseline"))
        runs.append((b, "cnvkit", "CNVkit", "main", "", "", "baseline"))
    return runs


def first(paths):
    paths = sorted(paths)
    return str(paths[0]) if paths else ""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, required=True, help="$WPCP_MODEL_ROOT/revision")
    parser.add_argument("--predictions", type=Path, required=True, help="$WPCP_OUTPUT_ROOT/revision/predictions")
    parser.add_argument("--metrics", type=Path, required=True, help="$WPCP_OUTPUT_ROOT/revision/metrics")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require_all", action="store_true", help="Stop if any planned run has no metrics CSV.")
    args = parser.parse_args(argv)

    rows, missing = [], []
    for benchmark, tag, method, group, seed, setting, kind in planned_runs():
        metrics = args.metrics / benchmark / f"{tag}.csv"
        if not metrics.is_file():
            missing.append(f"{benchmark}/{tag}")
            continue
        fill = args.metrics / benchmark / f"{tag}.fill.csv"
        if kind == "wpcp":
            train = first((args.models / tag).glob("*/timing_train.json"))
        elif kind == "ecole":
            train = str(args.models / tag / "timing_train.json") if (args.models / tag / "timing_train.json").is_file() else ""
        else:
            train = ""
        pred = args.predictions / benchmark / tag / "timing_predict.json"
        rows.append({"benchmark": benchmark, "method": method, "group": group, "seed": seed, "setting": setting,
                     "metrics_csv": str(metrics), "fill_csv": str(fill) if fill.is_file() else "",
                     "timing_train_json": train, "timing_predict_json": str(pred) if pred.is_file() else ""})
    if missing and args.require_all:
        raise SystemExit("Runs without a metrics CSV:\n  " + "\n  ".join(missing))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {args.out}" + (f"; not found ({len(missing)}): {', '.join(missing)}" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
