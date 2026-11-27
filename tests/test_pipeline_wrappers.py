"""Prediction and evaluation wrappers, CLIP-initialised training defaults."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repo_utils import REPO_ROOT, load_module_from_path


@pytest.fixture()
def fake_python(tmp_path):
    fake = tmp_path / "fake_python"
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    return fake


def _args_after(lines, flag):
    return lines[lines.index(flag) + 1]


def test_1_predict_wrapper_uses_cnvcaller_for_clip_checkpoints(fake_python, tmp_path):
    base = dict(os.environ, PYTHON=str(fake_python), WPCP_DATA_ROOT=str(tmp_path), WPCP_OUTPUT_ROOT=str(tmp_path))
    for path in ("/m/clipped_postchunk1000_3x30y20ep.pt", "/m/clip_pretrained/hgsvc3/x.pt", "/m/no-pretrain_x20ep.pt"):
        res = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "test" / "predict_wpcp.sh")], env=dict(base, MODEL_PATH=path),
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        assert _args_after(res.stdout.splitlines(), "--model_variant") == "cnvcaller"
    res = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "test" / "predict_wpcp.sh")],
                         env=dict(base, MODEL_PATH="/m/clipped_x.pt", MODEL_VARIANT="wes_encoder"), capture_output=True, text=True)
    assert _args_after(res.stdout.splitlines(), "--model_variant") == "wes_encoder"  # user override kept


def _synthetic_predictions(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    labels = ["<NO-CALL>", "<DUP>", "<DEL>"]
    preds = tmp_path / "outputs" / "20ep"
    preds.mkdir(parents=True)
    for s in ("S1", "S2"):
        rows = np.empty((40, 6), dtype=object)
        out = []
        for i in range(40):
            lab = labels[rng.integers(0, 3)]
            rows[i] = [s, f"chr{1 + i % 3}", 1000 * i, 1000 * i + 100, rng.integers(1, 50, size=100).astype(float), lab]
            if i % 7:  # some targets are not predicted -> filled
                out.append({"chr": rows[i][1], "start": rows[i][2], "end": rows[i][3],
                            "predicted_label": int(rng.integers(0, 3)), "semi_ground_truth_label": lab})
        np.save(raw / f"{s}_labeled_data.npy", rows)
        pd.DataFrame(out).to_csv(preds / f"{s}_labeled_data.csv", index=False)
    return raw, preds


@pytest.mark.parametrize("evaluator", ["src/wpcp/evaluate.py", "src/baselines/ecole/evaluate.py"])
def test_2_predictions_dir_matches_outputs_root(evaluator, tmp_path):
    raw, preds = _synthetic_predictions(tmp_path)
    script = REPO_ROOT / evaluator
    a, b, c = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"
    for args, out in (([ "--outputs_root", str(preds.parent)], a), (["--predictions_dir", str(preds), "--run_label", "20"], b),
                      (["--predictions_dir", str(preds)], c)):
        res = subprocess.run([sys.executable, str(script), *args, "--raw_data_dir", str(raw), "--output_csv", str(out)],
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
    assert a.read_text() == b.read_text()
    df_c = pd.read_csv(c)
    assert df_c.ep.iloc[0] == 0
    pd.testing.assert_frame_equal(pd.read_csv(a).drop(columns="ep"), df_c.drop(columns="ep"))
    # the two sources are mutually exclusive
    res = subprocess.run([sys.executable, str(script), "--outputs_root", str(preds.parent), "--predictions_dir", str(preds),
                          "--raw_data_dir", str(raw), "--output_csv", str(c)], capture_output=True, text=True)
    assert res.returncode != 0


def test_2b_wrappers_pass_predictions_dir(fake_python, tmp_path):
    env = dict(os.environ, PYTHON=str(fake_python), WPCP_OUTPUT_ROOT=str(tmp_path), WPCP_DATA_ROOT=str(tmp_path),
               RAW_DATA_DIR="/raw", PREDICTIONS_DIR="/preds/x", RUN_LABEL="20")
    for wrapper in ("scripts/evaluate/evaluate_wpcp.sh", "scripts/evaluate/evaluate_ecole.sh", "scripts/baselines/evaluate_baseline_calls.sh"):
        lines = subprocess.run(["bash", str(REPO_ROOT / wrapper)], env=env, capture_output=True, text=True).stdout.splitlines()
        assert _args_after(lines, "--predictions_dir") == "/preds/x" and _args_after(lines, "--run_label") == "20", wrapper
        assert "--outputs_root" not in lines
    lines = subprocess.run(["bash", str(REPO_ROOT / "scripts/evaluate/evaluate_wpcp.sh")],
                           env={k: v for k, v in env.items() if k != "PREDICTIONS_DIR"}, capture_output=True, text=True).stdout.splitlines()
    assert "--outputs_root" in lines and "--predictions_dir" not in lines


def test_3_readme_names_hugging_face_dataset():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "tyzzzzzzzz/WPCP_Benchmark_Dataset" in readme
    assert "https://huggingface.co/datasets/tyzzzzzzzz/WPCP_Benchmark_Dataset" in readme


def test_4_clip_init_default_and_configs(fake_python, tmp_path):
    env = dict(os.environ, PYTHON=str(fake_python), WPCP_DATA_ROOT=str(tmp_path), WPCP_MODEL_ROOT=str(tmp_path / "models"),
               CLIP_EPOCH="3")
    env.pop("INIT_FROM", None)
    res = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "train" / "train_wpcp_clip_init.sh")], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert Path(_args_after(res.stdout.splitlines(), "--init_from")).resolve() == (REPO_ROOT / "checkpoints" / "clip_pretrain" / "epoch3.pt").resolve()
    lr = re.search(r'--lr "\$\{LEARNING_RATE:-([^}]+)\}"', (REPO_ROOT / "scripts" / "train" / "train_clip_pretrain.sh").read_text()).group(1)
    assert lr == "5e-5"

    def yaml(path):
        return dict(l.split(": ", 1) for l in path.read_text().splitlines() if ": " in l)
    h, c = yaml(REPO_ROOT / "configs" / "hgsvc3.yaml"), yaml(REPO_ROOT / "configs" / "chaisson.yaml")
    assert h["train_dataset"] == "finetune/hgsvc3_grch38/postchunk_3x30_1000_rawstats"
    assert h["test_dataset"] == "test/hgsvc3_grch38/raw_labeled_npy"
    assert c["train_dataset"] == "finetune/chaisson/postchunk_3x30_1000_rawstats"
    assert c["test_dataset"] == "test/chaisson/raw_labeled_npy"
    assert (REPO_ROOT / "checkpoints" / "ecole" / "README.md").read_text().startswith("# ECOLE Checkpoints")
