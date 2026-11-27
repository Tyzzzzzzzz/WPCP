"""Analysis, table and figure scripts (synthetic data only)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repo_utils import REPO_ROOT, load_module_from_path, v1_0_version_of

ANALYSIS = REPO_ROOT / "scripts" / "analysis"
FIGURES = REPO_ROOT / "scripts" / "figures"
METRICS = ["precision_del", "precision_dup", "precision_overall", "recall_del", "recall_dup", "recall_overall", "f1_del", "f1_dup", "f1_overall"]


def mod(name):
    return load_module_from_path(ANALYSIS / f"{name}.py", f"analysis_{name}")


def save_rows(path: Path, rows):
    arr = np.empty((len(rows), 6), dtype=object)
    for i, r in enumerate(rows):
        arr[i] = r
    np.save(path, arr)


# --------------------------------------------------------------------------------------------- 1
def test_1_label_counts_and_length_distribution(tmp_path):
    a, b = tmp_path / "train", tmp_path / "test"
    a.mkdir()
    b.mkdir()
    d = lambda n: np.ones(n)  # noqa: E731
    save_rows(a / "S1_labeled_data.npy", [["S1", "chr1", 0, 999, d(999), "<DEL>"], ["S1", "chr1", 0, 1000, d(1000), "<DEL>"],
                                          ["S1", "chr1", 0, 10, d(10), "<DUP>"], ["S1", "chr1", 0, 5, d(5), "<NO-CALL>"]])
    save_rows(a / "S2_labeled_data.npy", [["S2", "chr2", 0, 3000, d(3000), "<DEL>"], ["S2", "chr2", 0, 1, d(0), "<NO-CALL>"]])
    save_rows(b / "S3_labeled_data.npy", [["S3", "chr3", 0, 3001, d(3001), "<DEL>"], ["S3", "chr3", 0, 2999, d(2999), "<DUP>"],
                                          ["S3", "chr3", 0, 7, d(7), "<NO-CALL>"]])
    out = tmp_path / "counts.csv"
    assert mod("label_counts").main(["--set", f"train={a}", "--set", f"test={b}", "--out", str(out)]) == 0
    df = pd.read_csv(out)
    assert df.values.tolist() == [
        ["train", "S1", 4, 2, 1, 1], ["train", "S2", 2, 1, 0, 1], ["train", "TOTAL", 6, 3, 1, 2],
        ["test", "S3", 3, 1, 1, 1], ["test", "TOTAL", 3, 1, 1, 1],
    ]
    out2, tex = tmp_path / "t1.csv", tmp_path / "t1.tex"
    assert mod("length_distribution").main(["--dataset", f"Synth={a},{b}", "--out", str(out2), "--latex", str(tex)]) == 0
    t = pd.read_csv(out2)
    dup = t[t["class"] == "DUP"].iloc[0]
    dele = t[t["class"] == "DEL"].iloc[0]
    # DEL lengths 999, 1000, 3000, 3001: <1000 -> 1; <=3000 -> 3; gain 2
    assert [dele["Total"], dele["<1000 (n)"], dele["<1000 (%)"], dele["≤3000 (n)"], dele["≤3000 (%)"], dele["Gain (n)"], dele["Gain (%)"]] == \
        [4, 1, 25.0, 3, 75.0, 2, 50.0]
    # DUP lengths 10, 2999
    assert [dup["Total"], dup["<1000 (n)"], dup["≤3000 (n)"], dup["Gain (n)"], dup["Gain (%)"]] == [2, 1, 2, 1, 50.0]
    assert list(t["class"]) == ["DUP", "DEL"] and r"\toprule" in tex.read_text()


# --------------------------------------------------------------------------------------------- 2
LABEL_IDS = {"<NO-CALL>": 0, "<DUP>": 1, "<DEL>": 2}


def _fill_case(tmp_path):
    raw, preds = tmp_path / "raw", tmp_path / "out" / "20ep"
    raw.mkdir()
    preds.mkdir(parents=True)
    labels = ["<DEL>", "<DEL>", "<DUP>", "<NO-CALL>", "<NO-CALL>", "<DEL>"]
    rows = [["S1", "chr1", 100 * i, 100 * i + 50, np.ones(50), lab] for i, lab in enumerate(labels)]
    save_rows(raw / "S1_labeled_data.npy", rows)
    predicted = {0: 2, 1: 2, 3: 0, 5: 2}  # targets 2 and 4 are not predicted -> filled
    pd.DataFrame([{"chr": "chr1", "start": rows[i][2], "end": rows[i][3], "predicted_label": p, "semi_ground_truth_label": rows[i][5]}
                  for i, p in predicted.items()]).to_csv(preds / "S1_labeled_data.csv", index=False)
    complete = tmp_path / "complete" / "baseline_1ep"
    complete.mkdir(parents=True)
    pd.DataFrame([{"chr": "chr1", "start": r[2], "end": r[3], "predicted_label": "DEL", "ground_truth_label": r[5]} for r in rows]) \
        .to_csv(complete / "S1_labeled_data.csv", index=False)
    return raw, preds, complete


def _evaluate(script, args):
    res = subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    return res


@pytest.mark.parametrize("kind,expected_pred", [("wpcp", {"del": 0, "dup": 0, "nocall": 2}), ("ecole", {"del": 1, "dup": 0, "nocall": 1})])
def test_2_fill_counts_and_unchanged_metrics(kind, expected_pred, tmp_path):
    script = REPO_ROOT / ("src/wpcp/evaluate.py" if kind == "wpcp" else "src/baselines/ecole/evaluate.py")
    raw, preds, complete = _fill_case(tmp_path)
    plain, with_fill, fill = tmp_path / "plain.csv", tmp_path / "with.csv", tmp_path / "fill.csv"
    _evaluate(script, ["--outputs_root", str(preds.parent), "--raw_data_dir", str(raw), "--output_csv", str(plain)])
    _evaluate(script, ["--outputs_root", str(preds.parent), "--raw_data_dir", str(raw), "--output_csv", str(with_fill),
                       "--fill_summary_csv", str(fill)])
    assert plain.read_bytes() == with_fill.read_bytes()  # metric CSV is the same with or without the option
    f = pd.read_csv(fill)
    total = f[f["sample"] == "TOTAL"].iloc[0]
    assert (total.raw_rows, total.predicted_directly, total.filled) == (6, 4, 2)
    assert (total.filled_true_del, total.filled_true_dup, total.filled_true_nocall) == (0, 1, 1)
    assert (total.filled_pred_del, total.filled_pred_dup, total.filled_pred_nocall) == (expected_pred["del"], expected_pred["dup"], expected_pred["nocall"])
    assert total.unmatched_predictions == 0 and list(f["sample"]) == ["S1", "TOTAL"]
    # baseline-style complete predictions: nothing filled
    _evaluate(script, ["--outputs_root", str(complete.parent), "--raw_data_dir", str(raw), "--output_csv", str(tmp_path / "b.csv"),
                       "--fill_summary_csv", str(tmp_path / "bf.csv")])
    assert pd.read_csv(tmp_path / "bf.csv").filled.tolist() == [0, 0]
    # identical to the evaluator of v1.0, if available
    rel = "src/wpcp/evaluate.py" if kind == "wpcp" else "src/baselines/ecole/evaluate.py"
    v1_0 = v1_0_version_of(rel)
    if v1_0 is not None:
        v1_0_script = tmp_path / "v1_0_evaluate.py"
        v1_0_script.write_text(v1_0)
        _evaluate(v1_0_script, ["--outputs_root", str(preds.parent), "--raw_data_dir", str(raw), "--output_csv", str(tmp_path / "v1_0.csv")])
        assert (tmp_path / "v1_0.csv").read_bytes() == plain.read_bytes()


# --------------------------------------------------------------------------------------------- 3
def test_3_ecole_protocol_rescore(tmp_path):
    raw, preds = tmp_path / "raw", tmp_path / "pred"
    raw.mkdir()
    preds.mkdir()
    rng = np.random.default_rng(3)
    for sample, n, acc in (("S1", 300, 0.9), ("S2", 40, 0.3)):  # donors differ in size and accuracy
        rows, out = [], []
        for i in range(n):
            lab = ["<NO-CALL>", "<DUP>", "<DEL>"][int(rng.integers(0, 3))]
            length = int(rng.choice([0, 50, 1200]))
            depth = np.zeros(length) if length == 0 else rng.integers(1, 3, size=length).astype(float)
            rows.append([sample, "chr1", 1000 * i, 1000 * i + max(length, 1), depth, lab])
            if length and i % 9:
                pred = LABEL_IDS[lab] if rng.random() < acc else int(rng.integers(0, 3))
                out.append({"chr": "chr1", "start": 1000 * i, "end": 1000 * i + length, "predicted_label": pred, "semi_ground_truth_label": lab})
        save_rows(raw / f"{sample}_labeled_data.npy", rows)
        pd.DataFrame(out).to_csv(preds / f"{sample}_labeled_data.csv", index=False)
    assert mod("ecole_protocol_rescore").main(["--predictions_dir", str(preds), "--raw_data_dir", str(raw), "--out_dir", str(tmp_path / "x")]) == 0
    rec = pd.read_csv(tmp_path / "x" / "ecole_reconciliation.csv").set_index("variant")
    assert (tmp_path / "x" / "ecole_reconciliation.tex").is_file()
    ev = tmp_path / "ev.csv"
    _evaluate(REPO_ROOT / "src/baselines/ecole/evaluate.py", ["--predictions_dir", str(preds), "--raw_data_dir", str(raw), "--output_csv", str(ev)])
    row = pd.read_csv(ev).iloc[0]
    for m in ("precision_del", "recall_del", "precision_dup", "recall_dup", "precision_overall", "recall_overall"):
        assert abs(rec.loc["V0", m] - row[m]) < 6e-4, m  # evaluator rounds to 3 decimals
    assert abs(rec.loc["V4", "precision_overall"] - rec.loc["V0", "precision_overall"]) > 1e-3
    assert set(rec.index) == {"V0", "V1", "V2", "V3", "V4", "V5", "Published"}
    assert rec.loc["Published", "precision_overall"] == 0.687 and rec.loc["Published", "recall_overall"] == 0.496
    assert rec.loc["V2", "n_scored"] < rec.loc["V0", "n_scored"] and rec.loc["V3", "n_scored"] < rec.loc["V0", "n_scored"]
    txt = (tmp_path / "x" / "ecole_reconciliation_closest.txt").read_text()
    assert "Closest to the published numbers" in txt and "14,496" in txt


# --------------------------------------------------------------------------------------------- 4/5
def _run(base: Path, name: str, values: dict, gpu: str = "NVIDIA RTX 3090", train=True, predict=True, fill=True, per_sample=(10.0, 12.0)):
    folder = base / name
    (folder / "train").mkdir(parents=True)
    (folder / "pred").mkdir(parents=True)
    metrics = folder / "metrics.csv"
    row = {"ep": 20, **{m: values.get(m, 0.5) for m in METRICS}}
    pd.DataFrame([row]).to_csv(metrics, index=False)
    info = {"torch": "2.5.1", "cuda": "12.4", "gpu": gpu, "driver": "550.54", "python": "3.10.15", "numpy": "1.26.4"}
    out = {"metrics_csv": str(metrics), "fill_csv": "", "timing_train_json": "", "timing_predict_json": ""}
    if train:
        (folder / "train" / "run_config.json").write_text(json.dumps({"run_info": info}))
        (folder / "train" / "timing_train.json").write_text(json.dumps({"total_seconds": values.get("train_s", 100.0), "gpu": gpu}))
        out["timing_train_json"] = str(folder / "train" / "timing_train.json")
    if predict:
        (folder / "pred" / "run_config.json").write_text(json.dumps({"run_info": info}))
        (folder / "pred" / "timing_predict.json").write_text(json.dumps({"per_sample": [{"sample": f"S{i}", "seconds": s} for i, s in enumerate(per_sample)], "gpu": gpu}))
        out["timing_predict_json"] = str(folder / "pred" / "timing_predict.json")
    if fill:
        pd.DataFrame([{"ep": 20, "sample": "TOTAL", "raw_rows": 100, "predicted_directly": 90, "filled": 10, "filled_true_del": 2,
                       "filled_true_dup": 1, "filled_true_nocall": 7, "filled_pred_del": 0, "filled_pred_dup": 0, "filled_pred_nocall": 10,
                       "unmatched_predictions": 0}]).to_csv(folder / "fill.csv", index=False)
        out["fill_csv"] = str(folder / "fill.csv")
    return out


def _manifest(tmp_path: Path, gpu2: str = "NVIDIA RTX 3090"):
    base = tmp_path / "runs"
    rows = []
    add = lambda bench, method, group, seed, setting, run: rows.append({"benchmark": bench, "method": method, "group": group, "seed": seed, "setting": setting, **run})  # noqa: E731
    f1s = [0.60, 0.62, 0.64, 0.66, 0.68]
    for s, f1 in enumerate(f1s, start=1):
        add("hgsvc3", "WPCP-HGSVC3", "seed", s, "x3_y30", _run(base, f"wpcp_s{s}", {"f1_overall": f1, "train_s": 100.0 + s}, gpu=gpu2 if s == 5 else "NVIDIA RTX 3090"))
        add("hgsvc3", "ECOLE-FT-HGSVC3", "seed", s, "", _run(base, f"ecole_s{s}", {"f1_overall": 0.5 + 0.01 * s}))
    for m in ("ExomeDepth", "CNVkit"):
        for b in ("hgsvc3", "chaisson"):
            add(b, m, "main", "", "", _run(base, f"{m}_{b}", {"f1_overall": 0.2}, train=False, predict=False))
    for b, m in (("hgsvc3", "ECOLE"), ("chaisson", "ECOLE"), ("chaisson", "ECOLE-FT-EXPERT")):
        add(b, m, "main", "", "", _run(base, f"{m}_{b}", {"f1_overall": 0.4}, train=False))
    add("chaisson", "WPCP-EXPERT", "main", 1, "x3_y30", _run(base, "expert", {"f1_overall": 0.7}))
    for setting, f1 in (("nowindow", 0.55), ("linear", 0.58), ("nostats", 0.61), ("ecolebase", 0.45)):
        add("hgsvc3", f"WPCP {setting}", "ablation", 1, setting, _run(base, f"abl_{setting}", {"f1_overall": f1}))
    for setting in ("x1_y30", "x2_y30", "x3_y30", "x4_y30", "x5_y30", "x3_y10", "x3_y20", "x3_y64", "x3_ynone"):
        add("hgsvc3_val5", "WPCP", "stability", 1, setting, _run(base, f"stab_{setting}", {"f1_overall": 0.6}))
    add("chaisson", "CLIP-WPCP-EXPERT", "clip", 1, "", _run(base, "clip_c", {"f1_overall": 0.72}))
    add("hgsvc3", "CLIP-WPCP-HGSVC3", "clip", 1, "", _run(base, "clip_h", {"f1_overall": 0.63}))
    manifest = tmp_path / "runs_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def test_4_aggregation(tmp_path):
    agg = mod("aggregate_results")
    out = tmp_path / "tables"
    assert agg.main(["--manifest", str(_manifest(tmp_path)), "--out_dir", str(out)]) == 0
    h = pd.read_csv(out / "table_hgsvc3.csv").set_index("method")
    assert list(h.index) == ["ExomeDepth", "CNVkit", "ECOLE", "ECOLE-FT-HGSVC3", "WPCP-HGSVC3"]
    f1s = [0.60, 0.62, 0.64, 0.66, 0.68]
    assert h.loc["WPCP-HGSVC3", "n"] == 5
    assert abs(h.loc["WPCP-HGSVC3", "f1_overall"] - np.mean(f1s)) < 1e-9
    assert abs(h.loc["WPCP-HGSVC3", "f1_overall_sd"] - np.std(f1s, ddof=1)) < 1e-6
    assert "±" in (out / "table_hgsvc3.tex").read_text() or r"$\pm$" in (out / "table_hgsvc3.tex").read_text()
    ab = pd.read_csv(out / "table_ablation.csv").set_index("method")
    assert abs(ab.loc["WPCP nowindow (nowindow)", "delta_macro_f1"] - (0.55 - 0.60)) < 1e-9
    assert ab.index[-1] == "5-seed SD (WPCP-HGSVC3)" and abs(ab.iloc[-1]["f1_overall"] - np.std(f1s, ddof=1)) < 1e-6
    st = pd.read_csv(out / "table_stability.csv", dtype={"setting": str})
    assert list(st.setting) == ["x1_y30", "x2_y30", "x3_y30", "x4_y30", "x5_y30", "x3_y10", "x3_y20", "x3_y64", "x3_ynone"]
    assert st.loc[st.setting == "x3_y30", "default"].iloc[0] == "yes" and (st.filled == 10).all()
    clip = pd.read_csv(out / "table_clip.csv")
    assert list(clip.method) == ["WPCP-EXPERT", "CLIP-WPCP-EXPERT", "WPCP-HGSVC3", "CLIP-WPCP-HGSVC3"]
    assert abs(clip.loc[clip.method == "WPCP-HGSVC3", "f1_overall"].iloc[0] - 0.60) < 1e-9  # seed 1
    timing = pd.read_csv(out / "table_timing.csv")
    tr = timing[(timing.method == "WPCP-HGSVC3") & timing.quantity.str.startswith("training")].iloc[0]
    assert abs(tr["mean"] - 103.0) < 1e-9 and abs(tr["sd"] - np.std([101, 102, 103, 104, 105], ddof=1)) < 1e-9
    env = pd.read_csv(out / "environment_check.csv")
    assert set(env.gpu) == {"NVIDIA RTX 3090"} and (env.mixed == 0).all()
    for name in ("table_chaisson", "table_hgsvc3", "table_per_seed", "table_ablation", "table_stability", "table_fill", "table_timing", "table_clip"):
        assert (out / f"{name}.csv").is_file() and (out / f"{name}.tex").is_file(), name


def test_4b_mixed_gpu_and_missing_file(tmp_path):
    agg = mod("aggregate_results")
    manifest = _manifest(tmp_path, gpu2="NVIDIA A100")
    with pytest.raises(SystemExit, match="different environments"):
        agg.main(["--manifest", str(manifest), "--out_dir", str(tmp_path / "t1")])
    assert agg.main(["--manifest", str(manifest), "--out_dir", str(tmp_path / "t2"), "--allow_mixed_env"]) == 0
    env = pd.read_csv(tmp_path / "t2" / "environment_check.csv")
    assert env.loc[env.gpu == "NVIDIA A100", "mixed"].eq(1).all() and env.mixed.sum() >= 1
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    Path(df.loc[0, "metrics_csv"]).unlink()
    with pytest.raises(SystemExit, match="missing"):
        agg.main(["--manifest", str(manifest), "--out_dir", str(tmp_path / "t3"), "--allow_mixed_env"])


def test_5_plots(tmp_path):
    out = tmp_path / "tables"
    assert mod("aggregate_results").main(["--manifest", str(_manifest(tmp_path)), "--out_dir", str(out)]) == 0
    figs = tmp_path / "figs"
    cmds = [
        [str(FIGURES / "plot_benchmarks.py"), "--chaisson", str(out / "table_chaisson.csv"), "--hgsvc3", str(out / "table_hgsvc3.csv"), "--out", str(figs / "fig3_benchmarks")],
        [str(FIGURES / "plot_stability.py"), "--table", str(out / "table_stability.csv"), "--out", str(figs / "fig_stability")],
        [str(FIGURES / "plot_clip.py"), "--table", str(out / "table_clip.csv"), "--out", str(figs / "fig_clip")],
    ]
    for cmd in cmds:
        res = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, cwd=str(tmp_path))
        assert res.returncode == 0, res.stderr[-2000:]
    for stem in ("fig3_benchmarks", "fig_stability", "fig_clip_chaisson", "fig_clip_hgsvc3"):
        for ext in ("pdf", "png"):
            path = figs / f"{stem}.{ext}"
            assert path.is_file() and path.stat().st_size > 1000, path


# --------------------------------------------------------------------------------------------- extra: (e)
@pytest.mark.parametrize("with_mei", [False, True])
def test_6_hgsvc3_vcf_counts(tmp_path, with_mei):
    header = ["##fileformat=VCFv4.2", '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of SV">',
              '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="Length">']
    if with_mei:
        header.append('##INFO=<ID=MEI_TYPE,Number=1,Type=String,Description="Mobile element insertion type">')
    header.append("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\tC")
    mei = ";MEI_TYPE=ALU" if with_mei else ""
    records = [
        f"chr1\t100\tv1\tN\t<INS>\t.\tPASS\tSVTYPE=INS;SVLEN=300{mei}\tGT\t0|1\t0|0\t0|0",
        "chr1\t500\tv2\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;SVLEN=-80\tGT\t1|1\t0|0\t0|0",
        "chr2\t900\tv3\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;SVLEN=-2000\tGT\t0|0\t0|0\t1|0",  # carried only by C (not a donor)
        "chr2\t950\tv4\tN\t<INS>\t.\tPASS\tSVTYPE=INS;SVLEN=60\tGT\t0|0\t1|.\t0|0",
    ]
    vcf = tmp_path / "x.vcf"
    vcf.write_text("\n".join(header + records) + "\n")
    (tmp_path / "train.txt").write_text("A\n")
    (tmp_path / "test.txt").write_text("B\n")
    cols = ["sample", "chromosome", "exonstart", "exonend", "assigned_label", "overlap_event_count", "overlap_labels", "num_overlap_del",
            "num_overlap_dup", "first_event_chromosome", "first_event_start", "first_event_end", "first_event_label"]
    pd.DataFrame([["A", "chr1", 90, 120, "<DUP>", 1, "<DUP>", 0, 1, "chr1", 100, 101, "<DUP>"],
                  ["A", "chr1", 480, 520, "<DEL>", 1, "<DEL>", 1, 0, "chr1", 500, 580, "<DEL>"],
                  ["B", "chr2", 940, 960, "<DUP>", 1, "<DUP>", 0, 1, "chr2", 950, 951, "<DUP>"]], columns=cols).to_csv(tmp_path / "oc.csv", index=False)
    pd.DataFrame([["A", 10, 1, 1, 8, 2, 3, 0, 0, "chrY"], ["B", 9, 0, 1, 8, 1, 2, 1, 0, ""]],
                 columns=["sample", "rows", "num_del", "num_dup", "num_nocall", "num_empty", "num_trimmed", "num_conflict", "dropped_inv",
                          "chromosomes_skipped"]).to_csv(tmp_path / "summary.csv", index=False)
    (tmp_path / "targets.bed").write_text("chr1\t1\t5\nchr1\t1\t5\nchr2\t7\t9")
    assert mod("hgsvc3_vcf_counts").main(["--vcf", str(vcf), "--samples", str(tmp_path / "train.txt"), str(tmp_path / "test.txt"),
                                          "--overlap_cases", str(tmp_path / "oc.csv"), "--build_summary", str(tmp_path / "summary.csv"),
                                          "--targets", str(tmp_path / "targets.bed"), "--out_dir", str(tmp_path / "o")]) == 0
    out = pd.read_csv(tmp_path / "o" / "hgsvc3_construction.csv", dtype=str)
    get = lambda item, split="all": out[(out["item"] == item) & (out["split"] == split)]["value"].iloc[0]  # noqa: E731
    assert get("records SVTYPE=DEL") == "2" and get("records SVTYPE=INS") == "2" and get("records total") == "4"
    assert get("records carried by >=1 of the 2 donors, SVTYPE=DEL") == "1" and get("records carried by >=1 of the 2 donors, SVTYPE=INS") == "2"
    assert get("DUP label rows from INS (first_event_label; stage 1 maps INS -> <DUP>)", "train") == "1"
    assert get("donors", "train") == "1" and get("trimmed rows", "test") == "2" and get("skipped chromosomes (donors)", "train") == "chrY (1)"
    assert get("intervals appearing more than once") == "1" and get("rows in repeated intervals") == "2" and get("target rows") == "3"
    mei_value = get("DUP label rows whose INS carries an MEI/repeat tag", "train")
    assert mei_value == ("1" if with_mei else "not annotated in the release")
    assert (tmp_path / "o" / "hgsvc3_construction.tex").is_file()


def test_7_make_runs_manifest(tmp_path):
    M, P, S = tmp_path / "models", tmp_path / "pred", tmp_path / "metrics"
    (M / "wpcp-hgsvc3-s1" / "postchunk1000_3x30y").mkdir(parents=True)
    (M / "wpcp-hgsvc3-s1" / "postchunk1000_3x30y" / "timing_train.json").write_text("{}")
    (M / "ecoleft-hgsvc3-s1").mkdir(parents=True)
    (M / "ecoleft-hgsvc3-s1" / "timing_train.json").write_text("{}")
    for b, tag in (("hgsvc3", "wpcp-hgsvc3-s1"), ("hgsvc3", "ecoleft-hgsvc3-s1"), ("hgsvc3", "exomedepth"), ("hgsvc3_val5", "stab-x3-ynone")):
        (S / b).mkdir(parents=True, exist_ok=True)
        (S / b / f"{tag}.csv").write_text("ep\n")
        (P / b / tag).mkdir(parents=True)
        (P / b / tag / "timing_predict.json").write_text("{}")
    (S / "hgsvc3" / "wpcp-hgsvc3-s1.fill.csv").write_text("x\n")
    out = tmp_path / "m.csv"
    assert mod("make_runs_manifest").main(["--models", str(M), "--predictions", str(P), "--metrics", str(S), "--out", str(out)]) == 0
    df = pd.read_csv(out, dtype=str, keep_default_na=False).set_index("metrics_csv")
    assert len(df) == 4
    w = df.loc[str(S / "hgsvc3" / "wpcp-hgsvc3-s1.csv")]
    assert (w.method, w.group, w.seed, w.setting) == ("WPCP-HGSVC3", "seed", "1", "x3_y30")
    assert w.timing_train_json.endswith("postchunk1000_3x30y/timing_train.json") and w.fill_csv.endswith(".fill.csv")
    assert df.loc[str(S / "hgsvc3" / "ecoleft-hgsvc3-s1.csv")].timing_train_json.endswith("ecoleft-hgsvc3-s1/timing_train.json")
    assert df.loc[str(S / "hgsvc3" / "exomedepth.csv")].timing_train_json == ""
    assert df.loc[str(S / "hgsvc3_val5" / "stab-x3-ynone.csv")].setting == "x3_ynone"
    with pytest.raises(SystemExit, match="without a metrics CSV"):
        mod("make_runs_manifest").main(["--models", str(M), "--predictions", str(P), "--metrics", str(S), "--out", str(out), "--require_all"])
