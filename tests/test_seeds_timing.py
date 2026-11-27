"""A4: seeds, deterministic inference (no Performer redraw), run_config/timing JSON files."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repo_utils import ECOLE_SRC, REPO_ROOT, WPCP_SRC, base_version_of

torch = pytest.importorskip("torch")

PREPROCESS = REPO_ROOT / "scripts" / "preprocess" / "postchunk" / "preprocess_raw_data_postchunk.py"
WPCP_CKPT = REPO_ROOT / "checkpoints" / "wpcp" / "nopretrained" / "chaisson" / "no-pretrain_postchunk1000_3x30y20ep.pt"
ECOLE_CKPT = REPO_ROOT / "checkpoints" / "ecole" / "ecole_base" / "ecole_model.pt"
LABELS = ["<NO-CALL>", "<DUP>", "<DEL>"]


def _raw_file(path: Path, sample: str, n_rows: int, max_len: int, seed: int):
    rng = np.random.default_rng(seed)
    out = np.empty((n_rows, 6), dtype=object)
    for i in range(n_rows):
        length = int(rng.integers(30, max_len + 1))
        chrom = f"chr{1 + i % 22}"
        start = 10_000 + 2_000 * i
        out[i] = [sample, chrom, start, start + length, rng.integers(1, 300, size=length).astype(np.float64), LABELS[i % 3]]
    np.save(path, out)
    return path


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("seeds")
    raw = root / "raw"
    raw.mkdir()
    for k, s in enumerate(("S1", "S2")):
        _raw_file(raw / f"{s}_labeled_data.npy", s, 12, 150, seed=k)
    res = subprocess.run([sys.executable, str(PREPROCESS), "-i", str(raw), "-o", str(root / "cache"), "--chunk_size", "3",
                          "--y_bins", "30", "--max_tokens", "50"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    big = root / "big"
    big.mkdir()
    _raw_file(big / "BIG_labeled_data.npy", "BIG", 1100, 150, seed=9)  # > 1000 targets: the old code would redraw
    return {"root": root, "raw": raw, "cache": root / "cache", "big": big / "BIG_labeled_data.npy"}


def _train(data, out: Path, seed):
    cmd = [sys.executable, str(WPCP_SRC / "train.py"), "-i", str(data["cache"]), "-o", str(out), "--input_format", "postchunk_cached",
           "--include_extreme", "--max_tokens", "50", "-cs", "3", "-yb", "30", "-bs", "4", "-e", "1", "-lr", "5e-5", "--num_workers", "0"]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    loss = re.search(r"Loss: ([0-9.eE+-]+|nan|inf)\(train\)", res.stdout).group(1)
    state = torch.load(next(out.glob("*1ep.pt")), map_location="cpu", weights_only=False)  # trusted: our own training outputs
    return loss, state, res.stdout


@pytest.fixture(scope="module")
def trained(data):
    runs = {}
    for name, seed in (("a", 7), ("b", 7), ("c", 8), ("drawn", None)):
        runs[name] = _train(data, data["root"] / f"train_{name}", seed) + (data["root"] / f"train_{name}",)
    return runs


def test_1_reproducible_training(trained):
    loss_a, state_a, _, _ = trained["a"]
    loss_b, state_b, _, _ = trained["b"]
    loss_c, state_c, _, _ = trained["c"]
    assert loss_a == loss_b
    assert state_a.keys() == state_b.keys()
    assert all(torch.equal(state_a[k], state_b[k]) for k in state_a)
    assert any(not torch.equal(state_a[k], state_c[k]) for k in state_a)
    # without --seed a seed is drawn, logged and saved
    _, _, stdout, out = trained["drawn"]
    logged = int(re.search(r"Seed: (\d+) \(drawn", stdout).group(1))
    assert json.loads((out / "run_config.json").read_text())["seed"] == logged


def test_2_ecole_noise_reproducible_with_workers(tmp_path):
    folder = tmp_path / "ecole"
    sys.path.insert(0, str(ECOLE_SRC))
    try:
        from ecole_inputs import build_ecole_input  # numpy only
    finally:
        sys.path.remove(str(ECOLE_SRC))
        sys.modules.pop("ecole_inputs", None)
    rng = np.random.default_rng(0)
    for k, cls in enumerate(("nocall", "duplication", "deletion")):
        (folder / cls).mkdir(parents=True)
        for i in range(4):
            np.save(folder / cls / f"S_datapoint_{k}{i}.npy", build_ecole_input(rng.integers(1, 200, size=40 + i), "chr2", 1000, 1040 + i))
    script = tmp_path / "noise_check.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(ECOLE_SRC)!r}); sys.path.append({str(REPO_ROOT / 'src')!r})
        import torch
        from torch.utils.data import DataLoader
        from ecole_epoch_common import EcoleFolderDataset
        from common.repro import dataloader_kwargs, set_seed

        def batches(seed):
            set_seed(seed)
            ds = EcoleFolderDataset({str(folder)!r}, noise_std=2.0)
            loader = DataLoader(ds, batch_size=3, shuffle=True, num_workers=2, **dataloader_kwargs(seed))
            return [(x.clone(), y.clone()) for x, y in loader]

        if __name__ == "__main__":
            a, b, c = batches(5), batches(5), batches(6)
            same = all(torch.equal(x1, x2) and torch.equal(y1, y2) for (x1, y1), (x2, y2) in zip(a, b)) and len(a) == len(b)
            diff = any(not torch.equal(x1, x2) for (x1, _), (x2, _) in zip(a, c))
            noisy = any(not torch.equal(x, x.round()) for x, _ in a)
            print("SAME" if same else "DIFFERENT", "SEED_CHANGES" if diff else "SEED_IGNORED", "NOISY" if noisy else "NO_NOISE")
    """))
    res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.split()[-3:] == ["SAME", "SEED_CHANGES", "NOISY"]


def _predict_wpcp(script_dir: Path, data, out: Path, extra=()):
    cmd = [sys.executable, str(script_dir / "predict.py"), "-i", str(data["big"]), "-m", str(WPCP_CKPT), "-o", str(out),
           "-cs", "3", "-yb", "30", "--preprocess_mode", "postchunk", "--max_tokens", "50", "--include_extreme",
           "--model_variant", "cnvcaller", "--batch_size", "1", "--num_workers", "0", *extra]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    return pd.read_csv(next(out.glob("*.csv"))), res.stdout


def _predict_ecole(script_dir: Path, data, out: Path, extra=()):
    cmd = [sys.executable, str(script_dir / "predict.py"), "--model", str(ECOLE_CKPT), "--input", str(data["big"]), "--output", str(out),
           "--stats_path", str(ECOLE_SRC / "ecole_stats.txt"), "--batch_size", "1", "--num_workers", "0", *extra]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    return pd.read_csv(next(out.glob("*.csv"))), res.stdout


@pytest.fixture(scope="module")
def predictions(data):
    root = data["root"]
    w1, log1 = _predict_wpcp(WPCP_SRC, data, root / "pred_w1")
    w2, _ = _predict_wpcp(WPCP_SRC, data, root / "pred_w2")
    e1, log_e = _predict_ecole(ECOLE_SRC, data, root / "pred_e1")
    e2, _ = _predict_ecole(ECOLE_SRC, data, root / "pred_e2")
    return {"w": (w1, w2, log1), "e": (e1, e2, log_e)}


def test_3_deterministic_prediction(predictions, data):
    w1, w2, log_w = predictions["w"]
    assert len(w1) == 1100
    pd.testing.assert_frame_equal(w1, w2)
    assert int(re.search(r"frozen in (\d+) attention modules", log_w).group(1)) > 0
    e1, e2, log_e = predictions["e"]
    assert len(e1) == 1100
    pd.testing.assert_frame_equal(e1, e2)
    assert int(re.search(r"frozen in (\d+) attention modules", log_e).group(1)) > 0
    for folder in ("pred_w1", "pred_e1"):
        assert json.loads((data["root"] / folder / "run_config.json").read_text())["performer_modules_frozen"] == 3


def _old_tree(tmp: Path, files, stub_local_attention: bool) -> Path:
    tmp.mkdir(parents=True)
    for rel in files:
        text = base_version_of(rel)
        if text is None:
            pytest.skip("pre-change code not available (no git history and WPCP_BASE_REPO not set)")
        (tmp / Path(rel).name).write_text(text)
    if stub_local_attention:
        shutil.copy(ECOLE_SRC / "local_attention.py", tmp / "local_attention.py")  # old WPCP code imports it unconditionally
    return tmp


def test_4_old_behaviour_documented(data, predictions, tmp_path, capsys):
    """Not pass/fail: documents whether the pre-change prediction code gave different outputs on repeated runs."""
    old_w = _old_tree(tmp_path / "old_wpcp", ["src/wpcp/predict.py", "src/wpcp/performer_pytorch.py", "src/wpcp/reversible.py"], True)
    a, _ = _predict_wpcp(old_w, data, tmp_path / "ow1")
    b, _ = _predict_wpcp(old_w, data, tmp_path / "ow2")
    old_e = _old_tree(tmp_path / "old_ecole", ["src/baselines/ecole/predict.py", "src/baselines/ecole/ecole_epoch_common.py",
                                                 "src/baselines/ecole/performer_pytorch.py", "src/baselines/ecole/reversible.py",
                                                 "src/baselines/ecole/local_attention.py"], False)
    c, _ = _predict_ecole(old_e, data, tmp_path / "oe1")
    d, _ = _predict_ecole(old_e, data, tmp_path / "oe2")
    w_diff = int((a.predicted_label != b.predicted_label).sum())
    e_diff = int((c.predicted_label != d.predicted_label).sum())
    w_new = int((a.predicted_label != predictions["w"][0].predicted_label).sum())
    e_new = int((c.predicted_label != predictions["e"][0].predicted_label).sum())
    # Labels can hide the effect, so also measure how much one redraw moves the logits of the shipped WPCP model.
    from repo_utils import import_isolated

    (predict_mod,) = import_isolated(WPCP_SRC, ["predict"])
    model, _ = predict_mod.load_model_for_inference(str(WPCP_CKPT), "cnvcaller", 1000, 1, 3, 192, 3, True, torch.device("cpu"))
    torch.manual_seed(0)
    tokens = torch.randint(0, 30, (64, 1, 1000)).float()
    tokens[:, :, 300:] = -1
    exon = torch.cat([tokens, torch.tensor([0, 0, 2_000_300.0, 2_000_000.0, 3.0]).repeat(64, 1).unsqueeze(1)], 2)
    stats = torch.tensor([10.0, 200.0, 80.0, 900.0]).repeat(64, 1)
    with torch.no_grad():
        before = model(exon, stats, model.build_attention_mask(exon))
        for module in model.modules():
            if type(module).__name__ == "FastAttention":
                module.calls_since_last_redraw = torch.tensor(10**6)  # next call redraws (old behaviour)
        after = model(exon, stats, model.build_attention_mask(exon))
    logit_diff = float((before - after).abs().max())
    report = (f"OLD-BEHAVIOUR: WPCP old run1 vs run2 differ on {w_diff}/1100 targets; ECOLE old run1 vs run2 differ on {e_diff}/1100; "
              f"old run1 vs new (frozen) differ: WPCP {w_new}, ECOLE {e_new}; "
              f"one redraw changes the shipped WPCP model's logits by up to {logit_diff:.3f}")
    (data["root"].parent / "old_behaviour.txt").write_text(report + "\n")
    with capsys.disabled():
        print("\n" + report)


def test_5_json_files(trained, predictions, data):
    out = trained["a"][3]
    config = json.loads((out / "run_config.json").read_text())
    for key in ("args", "seed", "run_info", "config_tag", "class_weights"):
        assert key in config
    for key in ("git_commit", "hostname", "conda_env", "python", "torch", "numpy", "pandas", "cuda", "cudnn", "gpu", "driver", "cpu"):
        assert key in config["run_info"]
    assert config["seed"] == 7
    timing = json.loads((out / "timing_train.json").read_text())
    assert len(timing["epoch_seconds"]) == 1 and timing["epoch_seconds"][0] > 0 and timing["total_seconds"] > 0
    assert timing["samples_per_epoch"] > 0 and timing["gpu"]
    for folder in ("pred_w1", "pred_e1"):
        tp = json.loads((data["root"] / folder / "timing_predict.json").read_text())
        for key in ("per_sample", "total_seconds", "batch_size", "num_workers", "gpu", "model"):
            assert key in tp
        assert tp["total_seconds"] > 0 and tp["per_sample"][0]["seconds"] > 0 and tp["per_sample"][0]["n_targets_predicted"] == 1100
        assert (data["root"] / folder / "run_config.json").is_file()
