#!/usr/bin/env python3
"""Reconcile ECOLE-FT-EXPERT's scores with the numbers published in the ECOLE paper (R2-M2).

The ECOLE paper (Mandiracioglu et al., Nat. Commun. 2024) reports 68.7% precision and 49.6% recall for
ECOLE-FT-EXPERT on the four Chaisson test donors (mean of DEL and DUP). This script re-scores the same
per-donor predictions (before filling) under protocol variants:

  V0  this paper's scoring: pooled over donors, exact (chr, start, end) match, fill_ecole (equals the run's metrics from evaluate_ecole.sh)
  V1  only targets predicted directly (filled targets not scored)
  V2  targets with empty read depth dropped from scoring
  V3  only targets whose non-zero read-depth length is < 1000
  V4  per-donor metrics averaged over donors (instead of pooled)
  V5  V2 + V3 + V4

Filling is always done on all targets (ECOLE's rule: 1 left + 2 right neighbours, weights 1/rank^2);
variants only change which targets are scored and how donors are combined.

Writes into --out_dir: ecole_reconciliation.csv / .tex (one row per variant + "Published (ECOLE paper)") and
ecole_reconciliation_closest.txt (the closest variant, and the label counts against the paper's 14,496 DEL /
2,624 DUP).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_common import fmt, load_evaluator, write_latex_table  # noqa: E402

PUBLISHED = {"precision_overall": 0.687, "recall_overall": 0.496}
PUBLISHED_COUNTS = {"del": 14496, "dup": 2624}
VARIANTS = [
    ("V0", "pooled, exact match, ECOLE fill (this paper)"),
    ("V1", "directly predicted targets only"),
    ("V2", "empty read depth dropped"),
    ("V3", "non-zero depth length < 1000 only"),
    ("V4", "per-donor mean (not pooled)"),
    ("V5", "V2 + V3 + V4"),
]
COLUMNS = ["variant", "description", "precision_del", "recall_del", "precision_dup", "recall_dup",
           "precision_overall", "recall_overall", "n_scored", "n_del", "n_dup"]


def load_donors(predictions_dir: Path, raw_data_dir: Path):
    ev = load_evaluator("ecole")
    donors = []
    for raw_path in sorted(raw_data_dir.glob("*_labeled_data.npy")):
        pred_path = predictions_dir / f"{raw_path.stem}.csv"
        if not pred_path.is_file():
            raise SystemExit(f"Prediction CSV not found for {raw_path.name}: {pred_path}")
        raw_chr, raw_start, raw_end, labels = ev.load_raw_targets(raw_path)
        direct, _ = ev.assign_exact_predictions(raw_chr, raw_start, raw_end, ev.load_prediction_rows(pred_path))
        filled = ev.fill_ecole(direct, raw_chr, raw_start, raw_end)
        depth = np.load(raw_path, allow_pickle=True)[:, 4]
        nonzero_len = np.asarray([int(np.count_nonzero(np.asarray(d, dtype=float))) for d in depth])
        length = np.asarray([len(d) for d in depth])
        donors.append({"sample": raw_path.name.replace("_labeled_data.npy", ""), "labels": labels, "direct": direct,
                       "filled": filled, "length": length, "nonzero_len": nonzero_len})
    if not donors:
        raise SystemExit(f"No *_labeled_data.npy files in {raw_data_dir}")
    return donors


def scores(y_true, y_pred):
    ev = load_evaluator("ecole")
    p_del, r_del, _ = ev.compute_binary_metrics(y_true, y_pred, 2)
    p_dup, r_dup, _ = ev.compute_binary_metrics(y_true, y_pred, 1)
    return {"precision_del": p_del, "recall_del": r_del, "precision_dup": p_dup, "recall_dup": r_dup,
            "precision_overall": (p_del + p_dup) / 2, "recall_overall": (r_del + r_dup) / 2}


def mask_for(donor, variant):
    m = np.ones(donor["labels"].shape[0], dtype=bool)
    if variant == "V1":
        m &= donor["direct"] != -1
    if variant in ("V2", "V5"):
        m &= donor["length"] > 0
    if variant in ("V3", "V5"):
        m &= donor["nonzero_len"] < 1000
    return m


def variant_row(donors, variant, description):
    masks = [mask_for(d, variant) for d in donors]
    y_true = np.concatenate([d["labels"][m] for d, m in zip(donors, masks)])
    y_pred = np.concatenate([d["filled"][m] for d, m in zip(donors, masks)])
    if variant in ("V4", "V5"):
        per = [scores(d["labels"][m], d["filled"][m]) for d, m in zip(donors, masks)]
        s = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    else:
        s = scores(y_true, y_pred)
    return {"variant": variant, "description": description, **s, "n_scored": int(y_true.shape[0]),
            "n_del": int(np.sum(y_true == 2)), "n_dup": int(np.sum(y_true == 1))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ECOLE-FT-EXPERT protocol reconciliation (V0-V5).")
    parser.add_argument("--predictions_dir", type=Path, required=True, help="Per-donor ECOLE prediction CSVs (before filling).")
    parser.add_argument("--raw_data_dir", type=Path, required=True, help="Raw test arrays (Chaisson test donors).")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output folder (created if missing).")
    args = parser.parse_args(argv)

    donors = load_donors(args.predictions_dir, args.raw_data_dir)
    rows = [variant_row(donors, v, d) for v, d in VARIANTS]
    published = {"variant": "Published", "description": "Published (ECOLE paper)", **{k: "" for k in COLUMNS[2:]}}
    published.update(PUBLISHED)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "ecole_reconciliation.csv"
    tex_path = args.out_dir / "ecole_reconciliation.tex"
    txt_path = args.out_dir / "ecole_reconciliation_closest.txt"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows + [published]:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    body = [[r["variant"], r["description"], *(fmt(r[k]) for k in COLUMNS[2:8]), fmt(r["n_scored"]), fmt(r["n_del"]), fmt(r["n_dup"])] for r in rows]
    body.append(["--", "Published (ECOLE paper)", "--", "--", "--", "--", fmt(PUBLISHED["precision_overall"]), fmt(PUBLISHED["recall_overall"]), "--", "--", "--"])
    write_latex_table(tex_path, ["Variant", "Protocol", "P DEL", "R DEL", "P DUP", "R DUP", "P overall", "R overall", "Targets", "DEL", "DUP"],
                      body, caption="ECOLE-FT-EXPERT on the Chaisson test donors under protocol variants.",
                      label="tab:ecole_reconciliation", align="llrrrrrrrrr")
    dist = {r["variant"]: math.hypot(r["precision_overall"] - PUBLISHED["precision_overall"], r["recall_overall"] - PUBLISHED["recall_overall"]) for r in rows}
    best = min(dist, key=dist.get)
    v0 = rows[0]
    lines = [
        f"Closest to the published numbers (P {PUBLISHED['precision_overall']:.3f}, R {PUBLISHED['recall_overall']:.3f}): "
        f"{best} ({dict(VARIANTS)[best]}), distance {dist[best]:.4f}",
        "Distances: " + ", ".join(f"{k} {v:.4f}" for k, v in dist.items()),
        f"Label counts on the test donors (all targets, V0): DEL {v0['n_del']:,} vs published {PUBLISHED_COUNTS['del']:,}; "
        f"DUP {v0['n_dup']:,} vs published {PUBLISHED_COUNTS['dup']:,}",
        f"Donors: {', '.join(d['sample'] for d in donors)}",
    ]
    txt_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {csv_path}, {tex_path}, {txt_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
