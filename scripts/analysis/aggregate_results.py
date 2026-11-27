#!/usr/bin/env python3
"""Aggregate the scored runs of the revision into the paper's tables.

Input: runs_manifest.csv, one row per scored run, columns
  benchmark (chaisson | hgsvc3 | hgsvc3_val5), method (display name, e.g. WPCP-HGSVC3),
  group (main | seed | ablation | stability | clip), seed, setting (e.g. x3_y30, nowindow),
  metrics_csv, fill_csv, timing_train_json, timing_predict_json (empty if not applicable).

Outputs in --out_dir (CSV + LaTeX booktabs, 3 decimals, columns DEL P R F1 | DUP P R F1 | Macro P R F1):
  table_chaisson, table_hgsvc3 (methods with more than one seed as mean ± SD, sample SD ddof=1),
  table_per_seed, table_ablation (with "5-seed SD (WPCP-HGSVC3)" and "Δ macro F1 vs full"), table_stability,
  table_fill, table_timing, table_clip, and environment_check.csv (versions, GPU and driver of every run from
  its run_config.json; differing torch / CUDA / GPU / driver stop the script unless --allow_mixed_env).
A run listed in the manifest with a missing file is an error.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_common import fmt, write_latex_table  # noqa: E402

MANIFEST_COLUMNS = ["benchmark", "method", "group", "seed", "setting", "metrics_csv", "fill_csv", "timing_train_json", "timing_predict_json"]
FILE_COLUMNS = ["metrics_csv", "fill_csv", "timing_train_json", "timing_predict_json"]
METRICS = ["precision_del", "recall_del", "f1_del", "precision_dup", "recall_dup", "f1_dup", "precision_overall", "recall_overall", "f1_overall"]
METRIC_HEADER = ["DEL P", "DEL R", "DEL F1", "DUP P", "DUP R", "DUP F1", "Macro P", "Macro R", "Macro F1"]
TABLE_METHODS = {
    "chaisson": ["ExomeDepth", "CNVkit", "ECOLE", "ECOLE-FT-EXPERT", "WPCP-EXPERT"],
    "hgsvc3": ["ExomeDepth", "CNVkit", "ECOLE", "ECOLE-FT-HGSVC3", "WPCP-HGSVC3"],
}
SEED_METHODS = ["WPCP-HGSVC3", "ECOLE-FT-HGSVC3"]
FULL_MODEL = "WPCP-HGSVC3"
CLIP_BASE = {"chaisson": ("WPCP-EXPERT", None), "hgsvc3": ("WPCP-HGSVC3", 1)}
DEFAULT_SETTING = "x3_y30"
ENV_KEYS = ["torch", "cuda", "gpu", "driver"]


# ----------------------------------------------------------------------------- inputs
def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_cols = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"{path}: missing columns {missing_cols}")
    base = path.parent
    missing = []
    for i, row in df.iterrows():
        for col in FILE_COLUMNS:
            value = row[col].strip()
            if value:
                p = Path(value) if Path(value).is_absolute() else base / value
                df.at[i, col] = str(p)
                if not p.is_file():
                    missing.append(f"row {i + 2} ({row['method']}, {row['benchmark']}, seed {row['seed']}): {col} {p}")
    if missing:
        raise SystemExit("Files listed in the manifest are missing:\n  " + "\n  ".join(missing))
    if (df["metrics_csv"].str.strip() == "").any():
        raise SystemExit("Every manifest row needs a metrics_csv")
    df["seed_num"] = pd.to_numeric(df["seed"], errors="coerce")
    return df


def metric_row(path: str) -> Dict[str, float]:
    m = pd.read_csv(path)
    missing = [c for c in ["ep"] + METRICS if c not in m.columns]
    if missing:
        raise SystemExit(f"{path}: missing metric columns {missing}")
    ep = pd.to_numeric(m["ep"], errors="coerce")
    row = m.loc[ep.idxmax()] if ep.notna().any() else m.iloc[-1]
    return {k: float(row[k]) for k in METRICS}


def fill_total(path: str) -> Dict[str, int]:
    f = pd.read_csv(path)
    total = f[f["sample"].astype(str) == "TOTAL"]
    if total.empty:
        raise SystemExit(f"{path}: no TOTAL row")
    ep = pd.to_numeric(total["ep"], errors="coerce")
    row = total.loc[ep.idxmax()] if ep.notna().any() else total.iloc[-1]
    return {k: int(row[k]) for k in ("raw_rows", "predicted_directly", "filled", "filled_true_del", "filled_true_dup", "filled_true_nocall")}


def mean_sd(values: List[float]):
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), (float(arr.std(ddof=1)) if arr.size > 1 else float("nan"))


# ----------------------------------------------------------------------------- writers
def write_metric_table(out_dir: Path, name: str, records: List[dict], caption: str, extra_cols: List[str] = (),
                       first_col: str = "method"):
    cols = [first_col] + list(extra_cols) + ["n"] + [c for m in METRICS for c in (m, m + "_sd")]
    csv_path = out_dir / f"{name}.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in records:
            writer.writerow({c: (round(r[c], 6) if isinstance(r.get(c), float) and math.isfinite(r[c]) else ("" if isinstance(r.get(c), float) else r.get(c, "")))
                             for c in cols})
    body = []
    for r in records:
        cells = [r[first_col]] + [r.get(c, "") for c in extra_cols]
        for m in METRICS:
            v, sd = r.get(m), r.get(m + "_sd")
            cells.append(fmt(v) + (f" ± {sd:.3f}" if isinstance(sd, float) and math.isfinite(sd) else ""))
        body.append(cells)
    if not body:
        body = [["(no runs)"] + [""] * (len(extra_cols) + len(METRICS))]
    write_latex_table(out_dir / f"{name}.tex", [first_col.capitalize()] + [c.capitalize() for c in extra_cols] + METRIC_HEADER, body,
                      caption=caption, label=f"tab:{name}", align="l" * (1 + len(extra_cols)) + "r" * len(METRICS))
    return csv_path


def summarise_method(rows: pd.DataFrame, method: str) -> dict:
    metric_rows = [metric_row(p) for p in rows["metrics_csv"]]
    rec = {"method": method, "n": len(metric_rows)}
    for m in METRICS:
        mean, sd = mean_sd([r[m] for r in metric_rows])
        rec[m], rec[m + "_sd"] = mean, sd
    return rec


# ----------------------------------------------------------------------------- tables
def main_table(df, out_dir, benchmark):
    part = df[(df.benchmark == benchmark) & (df.group.isin(["main", "seed"]))]
    order = TABLE_METHODS[benchmark] + [m for m in OrderedDict.fromkeys(part.method) if m not in TABLE_METHODS[benchmark]]
    records = [summarise_method(part[part.method == m], m) for m in order if (part.method == m).any()]
    seeds = sorted({r["n"] for r in records if r["n"] > 1})
    caption = f"{benchmark.upper() if benchmark == 'hgsvc3' else benchmark.capitalize()} test set."
    if seeds:
        caption += f" Methods with several seeds: mean ± sample SD over n = {', '.join(map(str, seeds))} seeds."
    return write_metric_table(out_dir, f"table_{benchmark}", records, caption)


def per_seed_table(df, out_dir):
    part = df[(df.benchmark == "hgsvc3") & df.method.isin(SEED_METHODS)].sort_values(["method", "seed_num"])
    records = []
    for _, r in part.iterrows():
        rec = {"method": r.method, "seed": r.seed, "n": 1, **metric_row(r.metrics_csv)}
        records.append(rec)
    return write_metric_table(out_dir, "table_per_seed", records, "Every seed of WPCP-HGSVC3 and ECOLE-FT-HGSVC3 (HGSVC3 test set).",
                              extra_cols=["seed"])


def ablation_table(df, out_dir):
    seeds = df[(df.benchmark == "hgsvc3") & (df.method == FULL_MODEL)]
    full = seeds[seeds.seed_num == 1]
    records = []
    if not full.empty:
        full_row = metric_row(full.iloc[0].metrics_csv)
        records.append({"method": f"{FULL_MODEL} (full, seed 1)", "n": 1, **full_row, "delta_macro_f1": 0.0})
        for _, r in df[(df.group == "ablation") & (df.benchmark == "hgsvc3")].iterrows():
            row = metric_row(r.metrics_csv)
            label = r.method if not r.setting else f"{r.method} ({r.setting})"
            records.append({"method": label, "n": 1, **row, "delta_macro_f1": row["f1_overall"] - full_row["f1_overall"]})
        if len(seeds) > 1:
            sd_rec = {"method": f"{len(seeds)}-seed SD ({FULL_MODEL})", "n": len(seeds), "delta_macro_f1": float("nan")}
            rows = [metric_row(p) for p in seeds.metrics_csv]
            for m in METRICS:
                sd_rec[m] = float(np.std([r[m] for r in rows], ddof=1))
            records.append(sd_rec)
    cols = ["method", "n"] + METRICS + ["delta_macro_f1"]
    with (out_dir / "table_ablation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in records:
            writer.writerow({c: (round(r[c], 6) if isinstance(r.get(c), float) and math.isfinite(r[c]) else ("" if isinstance(r.get(c), float) else r.get(c, ""))) for c in cols})
    body = [[r["method"]] + [fmt(r[m]) for m in METRICS] + [("--" if not math.isfinite(r["delta_macro_f1"]) else f"{r['delta_macro_f1']:+.3f}")] for r in records]
    write_latex_table(out_dir / "table_ablation.tex", ["Model"] + METRIC_HEADER + ["Δ macro F1 vs full"], body or [["(no runs)"] + [""] * 10],
                      caption="Ablation on the HGSVC3 test set (seed 1); the last row is the SD of the full model over seeds.",
                      label="tab:table_ablation", align="l" + "r" * 10)


def _setting_key(setting: str):
    m = re.match(r"x(\d+)_y(\w+)", setting or "")
    if not m:
        return (9, 9, setting)
    x, y = int(m.group(1)), m.group(2)
    yv = 10**6 if y == "none" else int(y)
    return (0 if y == "30" else 1, x if y == "30" else yv, setting)


def stability_table(df, out_dir):
    part = df[(df.group == "stability")].copy()
    part["key"] = part.setting.map(_setting_key)
    part = part.sort_values("key")
    cols = ["setting", "default"] + METRICS + ["filled"]
    records = []
    for _, r in part.iterrows():
        row = metric_row(r.metrics_csv)
        filled = fill_total(r.fill_csv)["filled"] if r.fill_csv else ""
        records.append({"setting": r.setting, "default": "yes" if r.setting == DEFAULT_SETTING else "", **row, "filled": filled})
    with (out_dir / "table_stability.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in records:
            writer.writerow({c: (round(r[c], 6) if isinstance(r[c], float) else r[c]) for c in cols})
    body = [[r["setting"] + (" (default)" if r["default"] else "")] + [fmt(r[m]) for m in METRICS] + [fmt(r["filled"]) if r["filled"] != "" else "--"] for r in records]
    write_latex_table(out_dir / "table_stability.tex", ["Setting"] + METRIC_HEADER + ["Filled"], body or [["(no runs)"] + [""] * 10],
                      caption="Stability of x\\_chunk and y\\_bins on the HGSVC3 validation donors.", label="tab:table_stability", align="l" + "r" * 10)


def fill_table(df, out_dir):
    part = df[df.fill_csv.str.strip() != ""]
    cols = ["benchmark", "method", "seed", "setting", "raw_rows", "predicted_directly", "filled", "filled_true_del", "filled_true_dup"]
    records = []
    for _, r in part.iterrows():
        t = fill_total(r.fill_csv)
        records.append({"benchmark": r.benchmark, "method": r.method, "seed": r.seed, "setting": r.setting, **{k: t[k] for k in cols[4:]}})
    pd.DataFrame(records, columns=cols).to_csv(out_dir / "table_fill.csv", index=False)
    body = [[r["benchmark"], r["method"], r["seed"], *(fmt(r[k]) for k in cols[4:])] for r in records]
    write_latex_table(out_dir / "table_fill.tex", ["Benchmark", "Method", "Seed", "Targets", "Predicted directly", "Filled", "Filled true DEL", "Filled true DUP"],
                      body or [["(no runs)"] + [""] * 7], caption="Targets predicted directly and filled, per method and benchmark.",
                      label="tab:table_fill", align="lll" + "r" * 5)


def timing_table(df, out_dir):
    records, gpus = [], set()
    for method in SEED_METHODS:
        part = df[(df.benchmark == "hgsvc3") & (df.method == method)].sort_values("seed_num")
        train = []
        for p in part.timing_train_json:
            if p:
                t = json.loads(Path(p).read_text())
                train.append(float(t["total_seconds"]))
                gpus.add(t.get("gpu", ""))
        if train:
            mean, sd = mean_sd(train)
            records.append({"method": method, "quantity": "training seconds per run", "mean": mean, "sd": sd, "n": len(train)})
        pred_rows = part[part.timing_predict_json != ""]
        if not pred_rows.empty:
            first = pred_rows.iloc[0]  # seed 1 (or the first listed): seconds per exome over the test donors
            t = json.loads(Path(first.timing_predict_json).read_text())
            secs = [float(s["seconds"]) for s in t["per_sample"]]
            gpus.add(t.get("gpu", ""))
            mean, sd = mean_sd(secs)
            records.append({"method": method, "quantity": f"inference seconds per exome (seed {first.seed})", "mean": mean, "sd": sd, "n": len(secs)})
    gpu = "; ".join(sorted(g for g in gpus if g)) or "--"
    for r in records:
        r["gpu"] = gpu
    pd.DataFrame(records, columns=["method", "quantity", "mean", "sd", "n", "gpu"]).to_csv(out_dir / "table_timing.csv", index=False)
    body = [[r["method"], r["quantity"], f"{r['mean']:.1f}" + (f" ± {r['sd']:.1f}" if math.isfinite(r["sd"]) else ""), str(r["n"])] for r in records]
    write_latex_table(out_dir / "table_timing.tex", ["Method", "Quantity", "Seconds (mean ± SD)", "n"], body or [["(no runs)", "", "", ""]],
                      caption=f"Training and inference time on {gpu}.", label="tab:table_timing", align="llrr")


def clip_table(df, out_dir):
    records = []
    for _, r in df[df.group == "clip"].iterrows():
        base_method, base_seed = CLIP_BASE.get(r.benchmark, (None, None))
        base = df[(df.benchmark == r.benchmark) & (df.method == base_method) & (df.group != "clip")]
        if base_seed is not None:
            base = base[base.seed_num == base_seed]
        if not base.empty:
            records.append({"benchmark": r.benchmark, "method": base_method, "n": 1, **metric_row(base.iloc[0].metrics_csv)})
        records.append({"benchmark": r.benchmark, "method": r.method, "n": 1, **metric_row(r.metrics_csv)})
    cols = ["benchmark", "method", "n"] + METRICS
    pd.DataFrame(records, columns=cols).to_csv(out_dir / "table_clip.csv", index=False)
    body = [[r["benchmark"], r["method"]] + [fmt(r[m]) for m in METRICS] for r in records]
    write_latex_table(out_dir / "table_clip.tex", ["Benchmark", "Method"] + METRIC_HEADER, body or [["(no runs)"] + [""] * 10],
                      caption="WPCP and CLIP-pretrained WPCP (seed 1).", label="tab:table_clip", align="ll" + "r" * 9)


# ----------------------------------------------------------------------------- environment check
def environment_check(df, out_dir, allow_mixed: bool):
    rows, seen = [], set()
    for _, r in df.iterrows():
        for stage, col in (("train", "timing_train_json"), ("predict", "timing_predict_json")):
            if not r[col]:
                continue
            config = Path(r[col]).parent / "run_config.json"
            if config in seen:
                continue
            seen.add(config)
            if not config.is_file():
                raise SystemExit(f"run_config.json not found next to {r[col]} ({r.method}, {r.benchmark}, seed {r.seed})")
            info = json.loads(config.read_text()).get("run_info", {})
            rows.append({"benchmark": r.benchmark, "method": r.method, "seed": r.seed, "setting": r.setting, "stage": stage,
                         "run_config": str(config), **{k: info.get(k, "") for k in ["python", "torch", "numpy", "pandas", "cuda", "cudnn", "gpu", "driver", "conda_env", "git_commit", "hostname"]}})
    env = pd.DataFrame(rows)
    mixed_keys = []
    if not env.empty:
        for key in ENV_KEYS:
            if env[key].astype(str).nunique() > 1:
                mixed_keys.append(key)
        majority = {k: env[k].astype(str).mode().iloc[0] for k in ENV_KEYS}
        env["mixed"] = [int(any(str(row[k]) != majority[k] for k in ENV_KEYS)) for _, row in env.iterrows()]
    env.to_csv(out_dir / "environment_check.csv", index=False)
    if mixed_keys and not allow_mixed:
        values = {k: sorted(env[k].astype(str).unique()) for k in mixed_keys}
        raise SystemExit(f"Runs used different environments ({values}); see {out_dir / 'environment_check.csv'}. "
                         "Use --allow_mixed_env to continue (the rows are flagged).")
    return mixed_keys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate scored runs into the paper's tables.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--allow_mixed_env", action="store_true", help="Continue (and flag rows) if runs used different torch/CUDA/GPU/driver.")
    args = parser.parse_args(argv)
    df = load_manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mixed = environment_check(df, args.out_dir, args.allow_mixed_env)
    main_table(df, args.out_dir, "chaisson")
    main_table(df, args.out_dir, "hgsvc3")
    per_seed_table(df, args.out_dir)
    ablation_table(df, args.out_dir)
    stability_table(df, args.out_dir)
    fill_table(df, args.out_dir)
    timing_table(df, args.out_dir)
    clip_table(df, args.out_dir)
    print(f"Wrote tables and environment_check.csv to {args.out_dir}" + (f" (mixed environments flagged: {mixed})" if mixed else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
