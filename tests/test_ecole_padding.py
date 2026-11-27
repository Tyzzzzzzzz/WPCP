"""ECOLE fine-tuning examples are front-padded exactly like ECOLE's prediction input."""
from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repo_utils import ECOLE_SRC, REPO_ROOT, import_isolated, v1_0_version_of

STAGE4 = REPO_ROOT / "scripts" / "preprocess" / "hgsvc3" / "stage4_split_preprocess_hgsvc3.py"
CHAISSON = REPO_ROOT / "scripts" / "preprocess" / "chaisson" / "preprocess_raw_data.py"


# --- v1.0 construction in EcoleRawPredictionDataset.__getitem__ (reference) ---
def v1_0_convert_chr_to_integer(chr_value):
    chr_str = str(chr_value)
    if chr_str.startswith("chr"):
        chr_str = chr_str[3:]
    if chr_str == "Y":
        return 23
    if chr_str == "X":
        return 24
    return int(chr_str)


def v1_0_pad_one_pre(sequence, maxlen=1005, value=-1.0):
    padded = np.full((maxlen,), value, dtype=np.float32)
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.shape[0] > maxlen:
        seq = seq[-maxlen:]
    padded[-seq.shape[0]:] = seq
    return padded


def v1_0_prediction_exon(row):
    chr_int = v1_0_convert_chr_to_integer(row[1])
    start = int(row[2])
    end = int(row[3])
    read_depth = list(row[4])
    read_depth.extend([0, 0, end, start, chr_int])
    return v1_0_pad_one_pre(read_depth)[None, :]


def ecole_inputs():
    (mod,) = import_isolated(ECOLE_SRC, ["ecole_inputs"])
    return mod


def test_1_build_ecole_input_matches_prediction_construction():
    mod = ecole_inputs()
    rng = np.random.default_rng(3)
    for length in (1, 500, 1000):
        for chrom in ("chr1", "chrX", "chrY", "1"):
            depth = rng.integers(0, 500, size=length).astype(np.float64)
            row = ["S", chrom, 1_234_567, 1_234_567 + length, depth, "<DEL>"]
            new = mod.build_ecole_input(depth, chrom, int(row[2]), int(row[3]))
            assert new.shape == (1, 1005) and new.dtype == np.float32
            assert np.array_equal(new, v1_0_prediction_exon(row))
            assert mod.is_front_padded(new)


def _rows(sample, rng):
    specs = [
        ("chr1", 100, 50, "<DEL>"), ("chr1", 900, 999, "<DUP>"), ("chr2", 40, 0, "<NO-CALL>"),
        ("chr2", 400, 1001, "<DEL>"), ("chrX", 77, 1000, "<NO-CALL>"), ("chrY", 5, 3, "<DUP>"),
        ("chr10", 60, 120, "<NO-CALL>"),
    ]
    out = np.empty((len(specs), 6), dtype=object)
    for i, (chrom, start, n, label) in enumerate(specs):
        out[i] = [sample, chrom, start * 1000, start * 1000 + max(n, 1), rng.integers(1, 300, size=n).astype(np.float64), label]
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("ecolepad")
    raw = root / "raw"
    raw.mkdir()
    rng = np.random.default_rng(5)
    for s in ("S1", "S2"):
        np.save(raw / f"{s}_labeled_data.npy", _rows(s, rng))
    (root / "ft.txt").write_text("S1\n")
    (root / "test.txt").write_text("# test donors\nS2\n")

    def run_without_torch(script, args):
        code = ("import sys, runpy; sys.modules['torch'] = None; "  # 'import torch' raises ImportError
                f"sys.argv = [{str(script)!r}] + {args!r}; runpy.run_path({str(script)!r}, run_name='__main__')")
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(root))
        assert res.returncode == 0, res.stderr[-3000:]

    stage4_args = ["--raw_dir", str(raw), "--finetune_samples", str(root / "ft.txt"), "--test_samples", str(root / "test.txt"),
                   "--finetune_output", str(root / "s4_ft"), "--test_output", str(root / "s4_test"), "--summary", str(root / "s4.csv")]
    run_without_torch(STAGE4, stage4_args)
    run_without_torch(CHAISSON, ["-i", str(raw), "-o", str(root / "chaisson")])
    return {"root": root, "raw": raw, "stage4_args": stage4_args}


def _saved_files(folder: Path):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.npy"))


def test_2_saved_files_equal_prediction_input(built):
    mod = ecole_inputs()
    (common,) = import_isolated(ECOLE_SRC, ["ecole_epoch_common"])
    root, raw = built["root"], built["raw"]
    summary = pd.read_csv(root / "s4.csv")
    assert set(summary.layout) == {"ecole_frontpad_v2"}
    n = 0
    for folder in (root / "s4_ft", root / "s4_test", root / "chaisson"):
        for path in folder.rglob("*.npy"):
            sample, idx = re.match(r"(S\d)_datapoint_(\d+)\.npy", path.name).groups()
            idx = int(idx)
            rows = np.load(raw / f"{sample}_labeled_data.npy", allow_pickle=True)
            row = rows[idx]
            saved = np.load(path)
            assert np.array_equal(saved, mod.build_ecole_input(row[4], row[1], row[2], row[3]))
            ds = common.EcoleRawPredictionDataset(raw / f"{sample}_labeled_data.npy")
            item = ds[ds.valid_indices.index(idx)]
            assert np.array_equal(saved, item["exon"].numpy())  # key train/test consistency check
            n += 1
    # 5 kept rows per donor (empty and >1000 skipped): stage 4 (S1 finetune + S2 test) + Chaisson builder (S1 + S2)
    assert n == 20
    assert len(_saved_files(root / "chaisson")) == 10


def test_3_same_files_as_v1_0_scripts_except_padding(built, tmp_path):
    v1_0_stage4 = v1_0_version_of("scripts/preprocess/hgsvc3/stage4_split_preprocess_hgsvc3.py")
    v1_0_chaisson = v1_0_version_of("scripts/preprocess/chaisson/preprocess_raw_data.py")
    if v1_0_stage4 is None or v1_0_chaisson is None:
        pytest.skip("v1.0 scripts not available (no git history and WPCP_V1_0_REPO not set)")
    (tmp_path / "v1_0_stage4.py").write_text(v1_0_stage4)
    (tmp_path / "v1_0_chaisson.py").write_text(v1_0_chaisson)
    root = built["root"]
    args = [a.replace(str(root / "s4_"), str(tmp_path / "v1_0_s4_")).replace(str(root / "s4.csv"), str(tmp_path / "v1_0_s4.csv"))
            for a in built["stage4_args"]]
    subprocess.run([sys.executable, str(tmp_path / "v1_0_stage4.py")] + args, check=True, capture_output=True)
    subprocess.run([sys.executable, str(tmp_path / "v1_0_chaisson.py"), "-i", str(built["raw"]), "-o", str(tmp_path / "v1_0_chaisson")],
                   check=True, capture_output=True)
    assert _saved_files(tmp_path / "v1_0_s4_ft") == _saved_files(root / "s4_ft")
    assert _saved_files(tmp_path / "v1_0_s4_test") == _saved_files(root / "s4_test")
    assert _saved_files(tmp_path / "v1_0_chaisson") == _saved_files(root / "chaisson")
    v1_0_summary = pd.read_csv(tmp_path / "v1_0_s4.csv")
    new_summary = pd.read_csv(root / "s4.csv").drop(columns=["layout"])
    pd.testing.assert_frame_equal(v1_0_summary.fillna(""), new_summary.fillna(""))
    # the layout inside the files differs: the v1.0 files are end-padded
    v1_0_file = tmp_path / "v1_0_s4_ft" / "deletion" / "S1_datapoint_0.npy"  # 50 depth values
    assert not ecole_inputs().is_front_padded(np.load(v1_0_file))
    assert ecole_inputs().is_front_padded(np.load(root / "s4_ft" / "deletion" / "S1_datapoint_0.npy"))


def test_4_folder_dataset_layout_check(built, tmp_path):
    (common,) = import_isolated(ECOLE_SRC, ["ecole_epoch_common"])
    ds = common.EcoleFolderDataset(built["root"] / "s4_ft", noise_std=0.0)
    assert len(ds) == 5
    for i in range(len(ds)):
        exon, label = ds[i]
        assert tuple(exon.shape) == (1, 1005)
        assert np.array_equal(exon.numpy(), np.load(ds.samples[i][0]))
    endpadded = tmp_path / "endpadded" / "deletion"
    endpadded.mkdir(parents=True)
    arr = np.full((1, 1005), -1.0, dtype=np.float32)
    arr[0, :10] = 50.0
    arr[0, 1000:] = [0, 0, 2000, 1000, 1]
    np.save(endpadded / "S1_datapoint_0.npy", arr)
    with pytest.raises(ValueError, match="end-padded ECOLE training file"):
        common.EcoleFolderDataset(tmp_path / "endpadded")[0]


def test_5_ecole_train_and_predict_smoke(built, tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "ecole_ft"
    res = subprocess.run(
        [sys.executable, str(ECOLE_SRC / "train_ecole_ft.py"), "--input", str(built["root"] / "s4_ft"), "--output", str(out),
         "--base_model", str(REPO_ROOT / "checkpoints" / "ecole" / "ecole_base" / "ecole_model.pt"),
         "--stats_path", str(ECOLE_SRC / "ecole_stats.txt"), "--epochs", "1", "--learning_rate", "5e-5",
         "--batch_size", "4", "--num_workers", "0"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    loss = float(re.search(r"loss=([0-9.eE+-]+|nan|inf)", res.stdout).group(1))
    assert math.isfinite(loss)
    ckpt = out / "ecole_finetuned_1ep.pt"
    assert ckpt.is_file()
    pred = tmp_path / "pred"
    res = subprocess.run(
        [sys.executable, str(ECOLE_SRC / "predict.py"), "--model", str(ckpt), "--input", str(built["raw"] / "S2_labeled_data.npy"),
         "--output", str(pred), "--stats_path", str(ECOLE_SRC / "ecole_stats.txt"), "--num_workers", "0"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    csvs = list(pred.rglob("*.csv"))
    assert len(csvs) == 1
    df = pd.read_csv(csvs[0])
    assert list(df.columns) == ["chr", "start", "end", "predicted_label", "semi_ground_truth_label"]
