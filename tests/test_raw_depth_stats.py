"""Stats token from raw read depth; postchunk cache layout (synthetic data only)."""
from __future__ import annotations

import importlib.util
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repo_utils import REPO_ROOT, WPCP_SRC, import_isolated

torch = pytest.importorskip("torch")

PREPROCESS = REPO_ROOT / "scripts" / "preprocess" / "postchunk" / "preprocess_raw_data_postchunk.py"


@pytest.fixture(scope="module")
def wpcp():
    features, train, predict = import_isolated(WPCP_SRC, ["features", "train", "predict"])
    return {"features": features, "train": train, "predict": predict}


def v1_0_transform_exon(raw_rds_list, y_bins, chunk_size):
    """transform_exon of v1.0 (reference)."""
    if not isinstance(raw_rds_list, (list, np.ndarray)) or len(raw_rds_list) == 0:
        return None

    signal = np.array(raw_rds_list, dtype=float)
    sig_min, sig_max = np.min(signal), np.max(signal)
    if sig_max == sig_min:
        quantized_signal = np.zeros_like(signal, dtype=float)
    else:
        bin_width = (sig_max - sig_min) / y_bins
        normalized_signal = (signal - sig_min) / bin_width
        quantized_signal = np.floor(normalized_signal)
        quantized_signal = np.clip(quantized_signal, 0, y_bins - 1)

    pooled_signal = [
        np.mean(chunk)
        for i in range(0, len(quantized_signal), chunk_size)
        for chunk in [quantized_signal[i:i + chunk_size]]
    ]
    return pooled_signal


# -----------------------------------------------------------------------------
# 0-2: imports, transform_exon equals v1.0, raw stats
# -----------------------------------------------------------------------------
def test_0_imports_without_local_attention_and_same_state_dict_keys(wpcp):
    assert importlib.util.find_spec("local_attention") is None, "this test needs an env without local-attention"
    model = wpcp["train"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=True)
    ckpts = sorted((REPO_ROOT / "checkpoints" / "wpcp" / "nopretrained").rglob("*.pt"))
    assert ckpts, "no shipped WPCP checkpoint to compare against"
    shipped = torch.load(ckpts[0], map_location="cpu", weights_only=False)  # trusted: repo checkpoints or our own training outputs
    shipped = wpcp["predict"].extract_generic_state_dict(shipped)
    assert list(model.state_dict().keys()) == list(shipped.keys())
    model_p = wpcp["predict"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=True)
    assert list(model_p.state_dict().keys()) == list(shipped.keys())
    # requesting local heads gives a clear error instead of a NameError
    (perf,) = import_isolated(WPCP_SRC, ["performer_pytorch"])
    with pytest.raises(ImportError, match="local-attention package is not installed"):
        perf.Performer(dim=192, depth=1, heads=8, local_attn_heads=2)


def test_1_transform_exon_bit_identical(wpcp):
    rng = np.random.default_rng(1)
    cases = [np.full(7, 42.0), np.array([5.0]), np.array([3.0, 3.0])]
    for n in (1, 2, 4, 5, 10, 31, 100, 299, 1000, 3001):
        cases.append(rng.integers(0, 400, size=n).astype(float))
        cases.append(rng.gamma(2.0, 30.0, size=n))
    for signal in cases:
        for y_bins in (10, 20, 30, 64):
            for chunk in (1, 2, 3, 4, 5):
                ref = v1_0_transform_exon(list(signal), y_bins, chunk)
                new = wpcp["features"].transform_exon(list(signal), y_bins, chunk)
                assert len(ref) == len(new)
                assert np.array_equal(np.asarray(ref, dtype=np.float64), np.asarray(new, dtype=np.float64))
    assert wpcp["features"].transform_exon([], 30, 3) is None


def test_2_raw_depth_stats_values(wpcp):
    f = wpcp["features"]
    x = [100, 110, 120, 130, 140, 150]
    assert np.allclose(f.raw_depth_stats(x), [100, 150, 125, 291.6667], atol=1e-3)
    half = [v * 0.5 for v in x]
    assert f.transform_exon(x, 30, 3) == f.transform_exon(half, 30, 3)  # tokens are scale-invariant
    assert np.allclose(f.raw_depth_stats(half), [50, 75, 62.5, 72.9167], atol=1e-3)
    assert f.raw_depth_stats(x).dtype == np.float32 and f.raw_depth_stats(x).shape == (4,)
    with pytest.raises(ValueError):
        f.raw_depth_stats([])


# -----------------------------------------------------------------------------
# 3-6: cache writer, dataset, train/test consistency, layout without stats
# -----------------------------------------------------------------------------
def _raw_rows(sample: str, rng: np.random.Generator):
    rows = []
    specs = [
        ("chr1", 1000, 300, "<DEL>"),
        ("chr1", 5000, 3001, "<DUP>"),      # 3001 positions -> 1001 tokens > 1000: skipped
        ("chr2", 7000, 0, "<NO-CALL>"),     # empty: skipped
        ("chr2", 9000, 1, "<NO-CALL>"),     # length 1
        ("chrX", 100, 250, "<DUP>"),
        ("chrY", 400, 50, "<NO-CALL>"),
        ("chr10", 2000, 2998, "<NO-CALL>"), # 1000 tokens exactly: kept
        ("chr10", 9000, 60, "<DEL>"),
    ]
    for i, (chrom, start, length, label) in enumerate(specs):
        depth = rng.integers(5, 400, size=length).astype(np.float64)
        if sample == "S2" and length:
            depth = depth * 0.5
        rows.append([sample, chrom, start + 10 * i, start + 10 * i + max(length, 1), depth, label])
    out = np.empty((len(rows), 6), dtype=object)
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            out[r, c] = v
    return out


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("rawstats")
    raw = root / "raw"
    raw.mkdir()
    rng = np.random.default_rng(7)
    for s in ("S1", "S2"):
        np.save(raw / f"{s}_labeled_data.npy", _raw_rows(s, rng))
    out = root / "cache"
    res = subprocess.run([sys.executable, str(PREPROCESS), "-i", str(raw), "-o", str(out),
                          "--chunk_size", "3", "--y_bins", "30", "--max_tokens", "1000"],
                         capture_output=True, text=True, cwd=str(root))
    assert res.returncode == 0, res.stderr
    return {"root": root, "raw": raw, "out": out}


def _chr_int(chrom: str) -> int:
    c = chrom[3:]
    return {"Y": 23, "X": 24}.get(c, None) or int(c)


def test_3_cache_writer(cache, wpcp):
    f = wpcp["features"]
    files = sorted(cache["out"].rglob("*.npy"))
    assert len(files) == 2 * 6  # 8 rows per sample, minus the too-long and the empty target
    summary = pd.read_csv(cache["out"] / "postchunk_summary.csv").iloc[0]
    assert summary.cache_format == "postchunk_rawstats_v2"
    assert summary.skipped_empty == 2 and summary.skipped_postchunk_too_long == 2 and summary.kept_total == 12
    for path in files:
        sample, idx = re.match(r"(S\d)_datapoint_(\d+)\.npy", path.name).groups()
        row = np.load(cache["raw"] / f"{sample}_labeled_data.npy", allow_pickle=True)[int(idx)]
        arr = np.load(path)
        assert arr.shape == (1, 1000 + 9) and arr.dtype == np.float32
        tokens = f.transform_exon(row[4], 30, 3)
        assert np.array_equal(arr[0, : len(tokens)], np.asarray(tokens, dtype=np.float32))
        assert np.all(arr[0, len(tokens):1000] == -1.0)
        assert np.array_equal(arr[0, 1000:1004], f.raw_depth_stats(row[4]))
        assert np.array_equal(arr[0, -5:], np.array([0, 0, row[3], row[2], _chr_int(row[1])], dtype=np.float32))
        folder = {"<DEL>": "deletion", "<DUP>": "duplication", "<NO-CALL>": "nocall"}[row[5]]
        assert path.parent.name == folder


def test_4_postchunk_dataset(cache, wpcp):
    ds = wpcp["train"].PostChunkCachedDataset(str(cache["out"]), max_tokens=1000, include_extreme=True)
    assert len(ds) == 12
    for i in range(len(ds)):
        (rds, extreme), label = ds[i]
        path = Path(ds.samples[i][0])
        raw_row = _raw_for_cache_file(cache, path)
        assert tuple(rds.shape) == (1, 1005)
        assert torch.equal(extreme, torch.from_numpy(wpcp["features"].raw_depth_stats(raw_row[4])))
        assert rds[0, -3].item() == raw_row[3] and rds[0, -2].item() == raw_row[2] and rds[0, -1].item() == _chr_int(raw_row[1])
    ds_no = wpcp["train"].PostChunkCachedDataset(str(cache["out"]), max_tokens=1000, include_extreme=False)
    assert torch.equal(ds_no[0][0][1], torch.zeros(4))


def _raw_for_cache_file(cache, path: Path):
    sample, idx = re.match(r"(S\d)_datapoint_(\d+)\.npy", path.name).groups()
    return np.load(cache["raw"] / f"{sample}_labeled_data.npy", allow_pickle=True)[int(idx)]


def test_5_train_test_consistency(cache, wpcp):
    ds = wpcp["train"].PostChunkCachedDataset(str(cache["out"]), max_tokens=1000, include_extreme=True)
    by_key = {}
    for i in range(len(ds)):
        path = Path(ds.samples[i][0])
        sample = path.name.split("_datapoint_")[0]
        raw_row = _raw_for_cache_file(cache, path)
        by_key[(sample, str(raw_row[1]), int(raw_row[2]), int(raw_row[3]))] = ds[i][0]
    n_checked = 0
    for sample in ("S1", "S2"):
        pred_ds = wpcp["predict"].RawPredictionDataset(
            str(cache["raw"] / f"{sample}_labeled_data.npy"), y_bins=30, chunk_size=3, include_extreme=True,
            preprocess_mode="postchunk", max_tokens=1000,
        )
        assert len(pred_ds) == 6
        for (rds_p, extreme_p), meta in pred_ds:
            rds_t, extreme_t = by_key[(sample, str(meta["chr"]), meta["start"], meta["end"])]
            assert torch.equal(rds_p, rds_t)
            assert torch.equal(extreme_p, extreme_t)
            n_checked += 1
    assert n_checked == 12


def test_6_layout_without_stats_raises(cache, wpcp, tmp_path):
    nostats_root = tmp_path / "nostats"
    for folder in ("nocall", "duplication", "deletion"):
        (nostats_root / folder).mkdir(parents=True)
    np.save(nostats_root / "deletion" / "S1_datapoint_0.npy", np.full((1, 1005), -1.0, dtype=np.float32))
    ds = wpcp["train"].PostChunkCachedDataset(str(nostats_root), max_tokens=1000, include_extreme=True)
    with pytest.raises(ValueError, match="Postchunk cache without raw-depth stats"):
        ds[0]


# -----------------------------------------------------------------------------
# 7: smoke test (train 1 epoch, predict)
# -----------------------------------------------------------------------------
def test_7_train_and_predict_smoke(cache, tmp_path):
    out = tmp_path / "model"
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "src" / "wpcp" / "train.py"), "-i", str(cache["out"]), "-o", str(out),
         "--input_format", "postchunk_cached", "--include_extreme", "--max_tokens", "1000", "-cs", "3", "-yb", "30",
         "-bs", "4", "-e", "1", "-lr", "5e-5", "--num_workers", "0"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    loss = float(re.search(r"Loss: ([0-9.eE+-]+|nan|inf)\(train\)", res.stdout).group(1))
    assert math.isfinite(loss)
    ckpts = sorted(out.glob("*1ep.pt"))
    assert len(ckpts) == 1

    pred_dir = tmp_path / "pred"
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "src" / "wpcp" / "predict.py"), "-i", str(cache["raw"] / "S1_labeled_data.npy"),
         "-m", str(ckpts[0]), "-o", str(pred_dir), "-cs", "3", "-yb", "30", "--preprocess_mode", "postchunk",
         "--include_extreme", "--model_variant", "cnvcaller", "--num_workers", "0"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    csvs = list(pred_dir.glob("*.csv"))
    assert len(csvs) == 1
    df = pd.read_csv(csvs[0])
    assert list(df.columns) == ["chr", "start", "end", "predicted_label", "semi_ground_truth_label"]
    assert len(df) == 6


# -----------------------------------------------------------------------------
# 8: one input path (postchunk) for training and prediction
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("script,flag,value", [("train.py", "--input_format", "postchunk_cached"),
                                               ("predict.py", "--preprocess_mode", "postchunk")])
def test_8_single_input_path(script, flag, value):
    res = subprocess.run([sys.executable, str(REPO_ROOT / "src" / "wpcp" / script), "--help"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    help_text = " ".join(res.stdout.split())
    assert f"{flag} {{{value}}}" in help_text  # the only accepted value
    assert "original_seq_len" not in help_text
    res = subprocess.run([sys.executable, str(REPO_ROOT / "src" / "wpcp" / script), flag, "other"], capture_output=True, text=True)
    assert res.returncode == 2 and "invalid choice" in res.stderr
