"""Model switches (tokenizer, ECOLE input, y_bins none); the default model equals the v1.0 model."""
from __future__ import annotations

import io
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repo_utils import REPO_ROOT, WPCP_SRC, import_isolated

torch = pytest.importorskip("torch")
nn = torch.nn

PREPROCESS = REPO_ROOT / "scripts" / "preprocess" / "postchunk" / "preprocess_raw_data_postchunk.py"
ECOLE_MEAN, ECOLE_STD = 109.22905835358287, 101.90851300487935

# ---------------------------------------------------------------------------------------------
# Reference: the v1.0 model code, embedded so the test runs without git (PositionalEmbedding and
# CNVcaller of src/wpcp/train.py in v1.0), v1.0's transform_exon, and a postchunk_rawstats_v2 cache row.
# ---------------------------------------------------------------------------------------------
REF_MODEL_SRC = r'''
class PositionalEmbedding(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        inv_freq = 1.0 / (1000000000 ** (torch.arange(0, channels, 2).float() / channels))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, tensor, chrms, strt, ends):
        sequence_length_with_token = tensor.shape[1]
        pos = torch.stack([
            torch.linspace(s.item(), e.item(), sequence_length_with_token, device=tensor.device)
            for s, e in zip(strt, ends)
        ])
        sin_inp = torch.einsum("bi,j->bij", pos, self.inv_freq)
        emb = torch.cat((sin_inp.sin(), sin_inp.cos()), dim=-1)
        return emb


class CNVcaller(nn.Module):
    """
    Original CNVcaller training architecture.

    This is the ONLY architecture instantiated by this script in all three cases:
    - scratch
    - same_arch fine-tune
    - clip-to-CNVcaller fine-tune
    """

    def __init__(self, sequence_length, patch_size, depth, embed_dim, num_class, include_extreme, channels=1):
        super().__init__()
        self.sequence_length = sequence_length
        self.include_extreme = include_extreme

        self.pos_emb = PositionalEmbedding(embed_dim)

        self.rds_embedding_cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(in_channels=128, out_channels=embed_dim, kernel_size=1),
        )

        if self.include_extreme:
            self.extreme_to_embedding = nn.Linear(4, embed_dim)

        self.chromosome_token = nn.Parameter(torch.randn(1, 24, embed_dim))
        self.to_cls_token = nn.Identity()
        self.attention = Performer(dim=embed_dim, depth=depth, heads=8)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        self.mlp_head2 = nn.Linear(embed_dim, num_class)

    def build_attention_mask(self, rds_tensors: torch.Tensor) -> torch.Tensor:
        rds_mask = (rds_tensors[:, 0, :self.sequence_length] != -1.0)
        batch_size = rds_tensors.size(0)
        device = rds_tensors.device

        if self.include_extreme:
            special_tokens_mask = torch.ones(batch_size, 2, dtype=torch.bool, device=device)
            return torch.cat([special_tokens_mask, rds_mask], dim=1)

        special_token_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=device)
        return torch.cat([special_token_mask, rds_mask], dim=1)

    def forward_from_processed_signal(self, exon_signal, chrs, strt, ends, extreme_features, mask):
        rds_mask = exon_signal[:, 0, :] != -1.0
        cleaned_exon_signal = torch.where(
            rds_mask.unsqueeze(1),
            exon_signal,
            torch.zeros_like(exon_signal),
        )

        x_rds_embedded = self.rds_embedding_cnn(cleaned_exon_signal)
        x_rds = x_rds_embedded.transpose(1, 2)
        x_rds = x_rds * rds_mask.unsqueeze(-1).to(dtype=x_rds.dtype)

        chr_indices = (chrs.round().long() - 1).clamp(0, self.chromosome_token.size(1) - 1)
        crs = self.chromosome_token[0, chr_indices, :].unsqueeze(1)

        if self.include_extreme:
            x_extreme = self.extreme_to_embedding(extreme_features).unsqueeze(1)
            x = torch.cat((crs, x_extreme, x_rds), dim=1)
        else:
            x = torch.cat((crs, x_rds), dim=1)

        x = x + self.pos_emb(x, chrs, strt.unsqueeze(1), ends.unsqueeze(1))
        x = x * mask.unsqueeze(-1).to(dtype=x.dtype)
        x = self.attention(x, mask=mask)
        x = self.to_cls_token(x[:, 0])
        y = self.mlp_head(x)
        z = self.mlp_head2(y)
        return z

    def forward(self, exon, extreme_features, mask):
        chrs = exon[:, 0, -1]
        strt = exon[:, 0, -2]
        ends = exon[:, 0, -3]

        exon_signal = exon[:, :, :self.sequence_length]
        return self.forward_from_processed_signal(exon_signal, chrs, strt, ends, extreme_features, mask)
'''


def ref_model_namespace():
    (perf,) = import_isolated(WPCP_SRC, ["performer_pytorch"])
    ns = {"torch": torch, "nn": nn, "Performer": perf.Performer}
    exec(REF_MODEL_SRC, ns)
    return ns


def ref_transform_exon(raw_rds_list, y_bins, chunk_size):
    if not isinstance(raw_rds_list, (list, np.ndarray)) or len(raw_rds_list) == 0:
        return None
    signal = np.asarray(raw_rds_list, dtype=float)
    sig_min, sig_max = np.min(signal), np.max(signal)
    if sig_max == sig_min:
        quantized_signal = np.zeros_like(signal, dtype=float)
    else:
        bin_width = (sig_max - sig_min) / y_bins
        normalized_signal = (signal - sig_min) / bin_width
        quantized_signal = np.floor(normalized_signal)
        quantized_signal = np.clip(quantized_signal, 0, y_bins - 1)
    return [float(np.mean(chunk)) for i in range(0, len(quantized_signal), chunk_size)
            for chunk in [quantized_signal[i:i + chunk_size]]]


def ref_cache_row(rds, start, end, chr_int, y_bins, chunk_size, max_tokens):
    tokens = np.asarray(ref_transform_exon(rds, y_bins, chunk_size), dtype=np.float32)
    padded = np.full(max_tokens, -1.0, dtype=np.float32)
    padded[: len(tokens)] = tokens
    x = np.asarray(rds, dtype=np.float64)
    stats = np.array([x.min(), x.max(), x.mean(), x.var()], dtype=np.float64).astype(np.float32)
    meta = np.array([0, 0, float(end), float(start), float(chr_int)], dtype=np.float32)
    return np.concatenate([padded, stats, meta])[np.newaxis, :]


@pytest.fixture(scope="module")
def mods():
    model, features, train, predict = import_isolated(WPCP_SRC, ["model", "features", "train", "predict"])
    return {"model": model, "features": features, "train": train, "predict": predict}


LABELS = ["<NO-CALL>", "<DUP>", "<DEL>"]


def _write_raw(folder: Path, sample: str, seed: int, n: int = 12):
    rng = np.random.default_rng(seed)
    out = np.empty((n, 6), dtype=object)
    lengths = [40, 150, 999, 1000, 1001, 1500, 2999, 3001, 7, 300, 600, 64][:n]
    for i, length in enumerate(lengths):
        start = 50_000 + 5_000 * i
        out[i] = [sample, f"chr{1 + i % 22}" if i % 5 else "chrX", start, start + length,
                  rng.integers(1, 400, size=length).astype(np.float64), LABELS[i % 3]]
    np.save(folder / f"{sample}_labeled_data.npy", out)


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("switches")
    folder = root / "raw_labeled_npy"
    folder.mkdir()
    _write_raw(folder, "S1", 1)
    _write_raw(folder, "S2", 2)
    return {"root": root, "raw": folder}


def build_cache(raw, input_repr="window", cs=3, yb="30", out=None):
    cmd = [sys.executable, str(PREPROCESS), "-i", str(raw["raw"]), "--chunk_size", str(cs), "--y_bins", str(yb),
           "--max_tokens", "1000", "--input_repr", input_repr]
    if out is not None:
        cmd += ["-o", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    name = "ecolepos_1000_rawstats" if input_repr == "ecole" else f"postchunk_{cs}x{yb}_1000_rawstats"
    return out or (raw["raw"].parent / name)


def _batch(n=3, length=1000, valid=(300, 1000, 17), scale=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, scale, (n, 1, length), generator=g).float()
    for i, v in enumerate(valid[:n]):
        x[i, 0, v:] = -1.0
    meta = torch.tensor([[0.0, 0.0, 2_000_500.0 + 10 * i, 2_000_000.0 + 10 * i, float(1 + i)] for i in range(n)]).unsqueeze(1)
    exon = torch.cat([x, meta], dim=2)
    stats = torch.rand(n, 4, generator=g) * 100
    return exon, stats


# --------------------------------------------- 1 ---------------------------------------------
def test_1a_default_cache_byte_identical(raw, mods):
    out = build_cache(raw)  # default name next to the input
    assert out.name == "postchunk_3x30_1000_rawstats"
    files = sorted(out.rglob("*.npy"))
    assert files
    for path in files:
        sample, idx = re.match(r"(S\d)_datapoint_(\d+)\.npy", path.name).groups()
        row = np.load(raw["raw"] / f"{sample}_labeled_data.npy", allow_pickle=True)[int(idx)]
        chr_int = 24 if row[1] == "chrX" else int(row[1][3:])
        buf = io.BytesIO()
        np.save(buf, ref_cache_row(row[4], row[2], row[3], chr_int, 30, 3, 1000))
        assert path.read_bytes() == buf.getvalue(), path.name


def test_1b_v1_0_checkpoints_load_strict_and_outputs_identical(mods, tmp_path):
    ns = ref_model_namespace()
    for include_extreme in (True, False):
        torch.manual_seed(0)
        ref = ns["CNVcaller"](1000, 1, 3, 192, 3, include_extreme=include_extreme).eval()
        torch.manual_seed(0)
        new = mods["model"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=include_extreme).eval()
        ref_sd, new_sd = ref.state_dict(), new.state_dict()
        assert list(ref_sd.keys()) == list(new_sd.keys())
        assert all(torch.equal(ref_sd[k], new_sd[k]) for k in ref_sd)  # same initial weights for the same seed
        torch.save(ref_sd, tmp_path / "ref.pt")
        reloaded = mods["model"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=include_extreme)
        reloaded.load_state_dict(torch.load(tmp_path / "ref.pt", weights_only=False), strict=True)  # trusted: test output
        exon, stats = _batch()
        with torch.no_grad():
            a = ref(exon, stats, ref.build_attention_mask(exon))
            b = new(exon, stats, new.build_attention_mask(exon))
        assert torch.equal(a, b)
    for ckpt in sorted((REPO_ROOT / "checkpoints" / "wpcp").rglob("*.pt")):
        sd = mods["predict"].extract_generic_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))  # trusted: repo checkpoint
        mods["model"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=True).load_state_dict(sd, strict=True)


# --------------------------------------------- 2 ---------------------------------------------
def test_2_y_bins_none(mods):
    f = mods["features"]
    x = list(range(1, 9))
    assert f.transform_exon(x, 2, 4) == [0.0, 1.0]
    assert np.allclose(f.transform_exon(x, None, 4), [6.2143, 22.7857], atol=1e-4)
    assert f.NONE_SCALE == 29 and f.transform_exon([5, 5, 5], None, 2) == [0.0, 0.0]
    assert f.parse_y_bins("none") is None and f.parse_y_bins("64") == 64 and f.y_bins_label(None) == "none"
    rng = np.random.default_rng(4)
    for n in (1, 5, 101, 1000):
        sig = rng.integers(0, 300, size=n).astype(float)
        for yb in (10, 20, 30, 64):
            for cs in (1, 3, 5):
                assert f.transform_exon(sig, yb, cs) == ref_transform_exon(sig, yb, cs)


# --------------------------------------------- 3 ---------------------------------------------
def _capture_embedding_input(model):
    seen = {}
    target = model.rds_embedding_cnn if model.tokenizer == "cnn" else model.rds_embedding_linear
    handle = target.register_forward_pre_hook(lambda mod, inp: seen.__setitem__("x", inp[0].detach().clone()))
    return seen, handle


def test_3_ecole_input(raw, mods, tmp_path):
    out = build_cache(raw, input_repr="ecole")
    assert out.name == "ecolepos_1000_rawstats"
    summary = pd.read_csv(out / "postchunk_summary.csv").iloc[0]
    assert summary.input_repr == "ecole" and summary.chunk_size == 1 and summary.y_bins == "raw"
    kept = sorted(out.rglob("*.npy"))
    for path in kept:
        sample, idx = re.match(r"(S\d)_datapoint_(\d+)\.npy", path.name).groups()
        row = np.load(raw["raw"] / f"{sample}_labeled_data.npy", allow_pickle=True)[int(idx)]
        assert len(row[4]) <= 1000
        arr = np.load(path)
        assert np.array_equal(arr[0, : len(row[4])], row[4].astype(np.float32))
    assert summary.skipped_postchunk_too_long == 2 * 4  # lengths 1001, 1500, 2999, 3001
    ds = mods["predict"].RawPredictionDataset(str(raw["raw"] / "S1_labeled_data.npy"), y_bins=None, chunk_size=1,
                                              include_extreme=True, preprocess_mode="postchunk", max_tokens=1000, input_repr="ecole")
    assert len(ds) == 8 and ds.stats["skipped_raw_too_long"] == 4
    # train/test consistency for the ECOLE input as well
    tr = mods["train"].PostChunkCachedDataset(str(out), max_tokens=1000, include_extreme=True)
    by_key = {}
    for i in range(len(tr)):
        (rds, st), _ = tr[i]
        sample = Path(tr.samples[i][0]).name.split("_datapoint_")[0]
        by_key[(sample, int(rds[0, -2].item()), int(rds[0, -3].item()))] = (rds, st)
    for (rds, st), meta in ds:
        a, b = by_key[("S1", meta["start"], meta["end"])]
        assert torch.equal(rds, a) and torch.equal(st, b)

    model = mods["model"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=True, input_norm=(ECOLE_MEAN, ECOLE_STD)).eval()
    exon, stats = _batch(scale=400)
    raw_signal = exon[:, :, :1000]
    mask = model.build_attention_mask(exon)
    assert torch.equal(mask[:, 2:], raw_signal[:, 0, :] != -1.0)  # built from the raw padding
    seen, handle = _capture_embedding_input(model)
    with torch.no_grad():
        logits = model(exon, stats, mask)
    handle.remove()
    valid = raw_signal != -1.0
    assert torch.allclose(seen["x"][valid], (raw_signal[valid] - ECOLE_MEAN) / ECOLE_STD)
    assert torch.all(seen["x"][~valid] == 0)  # padded positions stay zero after normalisation
    # same weights without input_norm, fed the pre-normalised input (padding kept at -1): identical logits
    plain = mods["model"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=True).eval()
    plain.load_state_dict(model.state_dict())
    pre = exon.clone()
    pre[:, :, :1000] = torch.where(valid, (raw_signal - ECOLE_MEAN) / ECOLE_STD, raw_signal)
    with torch.no_grad():
        assert torch.allclose(plain(pre, stats, plain.build_attention_mask(pre)), logits, atol=1e-5)
    assert np.allclose(mods["features"].load_ecole_stats(), (ECOLE_MEAN, ECOLE_STD))


# --------------------------------------------- 4 ---------------------------------------------
def test_4_linear_tokenizer(mods):
    model = mods["model"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=True, tokenizer="linear").eval()
    keys = model.state_dict().keys()
    assert "rds_embedding_linear.weight" in keys and not any(k.startswith("rds_embedding_cnn.") for k in keys)
    assert tuple(model.rds_embedding_linear.weight.shape) == (192, 1)
    exon, stats = _batch()
    seen, handle = _capture_embedding_input(model)
    with torch.no_grad():
        logits = model(exon, stats, model.build_attention_mask(exon))
    handle.remove()
    assert tuple(logits.shape) == (3, 3) and torch.isfinite(logits).all()
    assert tuple(seen["x"].shape) == (3, 1000, 1)
    valid = exon[:, 0, :1000] != -1.0
    assert torch.all(seen["x"][..., 0][~valid] == 0)
    with pytest.raises(ValueError):
        mods["model"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=True, tokenizer="rnn")


# --------------------------------------------- 5 ---------------------------------------------
RUNS = {
    # name: (input_repr, cs, yb, tokenizer, include_extreme, expected tag suffix)
    "full": ("window", 3, "30", "cnn", True, "postchunk1000_3x30y"),
    "nowindow": ("ecole", 3, "30", "cnn", True, "postchunk1000_3x30y_ecoleinput"),
    "linear": ("window", 3, "30", "linear", True, "postchunk1000_3x30y_lin"),
    "nostats": ("window", 3, "30", "cnn", False, "postchunk1000_3x30y_nostats"),
    "ecolebase": ("ecole", 3, "30", "linear", False, "postchunk1000_3x30y_lin_ecoleinput_nostats"),
    "x1": ("window", 1, "30", "cnn", True, "postchunk1000_1x30y"),
    "x5": ("window", 5, "30", "cnn", True, "postchunk1000_5x30y"),
    "y10": ("window", 3, "10", "cnn", True, "postchunk1000_3x10y"),
    "y64": ("window", 3, "64", "cnn", True, "postchunk1000_3x64y"),
    "ynone": ("window", 3, "none", "cnn", True, "postchunk1000_3xnoney"),
}


def _switch_args(input_repr, tokenizer, include_extreme):
    args = ["--input_repr", input_repr, "--tokenizer", tokenizer]
    return args + (["--include_extreme"] if include_extreme else [])


@pytest.fixture(scope="module")
def trained_runs(raw):
    caches, results = {}, {}
    for name, (repr_, cs, yb, tok, stats, tag) in RUNS.items():
        key = ("ecole",) if repr_ == "ecole" else (cs, yb)
        if key not in caches:
            caches[key] = build_cache(raw, input_repr=repr_, cs=cs, yb=yb)
        out = raw["root"] / "models" / name
        res = subprocess.run(
            [sys.executable, str(WPCP_SRC / "train.py"), "-i", str(caches[key]), "-o", str(out), "--input_format", "postchunk_cached",
             "--max_tokens", "1000", "-cs", str(cs), "-yb", yb, "-bs", "4", "-e", "1", "-lr", "5e-5", "--num_workers", "0",
             "--seed", "1", *_switch_args(repr_, tok, stats)],
            capture_output=True, text=True,
        )
        assert res.returncode == 0, f"{name}: " + res.stdout[-1500:] + res.stderr[-1500:]
        loss = float(re.search(r"Loss: ([0-9.eE+-]+|nan|inf)\(train\)", res.stdout).group(1))
        results[name] = {"out": out, "loss": loss, "ckpt": next(out.glob("*1ep.pt")), "tag": tag}
    return results


def _predict(raw, run, out, repr_, cs, yb, tok, stats, extra=()):
    return subprocess.run(
        [sys.executable, str(WPCP_SRC / "predict.py"), "-i", str(raw["raw"] / "S2_labeled_data.npy"), "-m", str(run["ckpt"]),
         "-o", str(out), "-cs", str(cs), "-yb", yb, "--preprocess_mode", "postchunk", "--max_tokens", "1000",
         "--model_variant", "cnvcaller", "--num_workers", "0", *_switch_args(repr_, tok, stats), *extra],
        capture_output=True, text=True,
    )


@pytest.mark.parametrize("name", list(RUNS))
def test_5_training_and_prediction(name, trained_runs, raw, tmp_path):
    repr_, cs, yb, tok, stats, tag = RUNS[name]
    run = trained_runs[name]
    assert math.isfinite(run["loss"])
    assert run["ckpt"].name == f"no-pretrain_{tag}1ep.pt"
    config = json.loads((run["out"] / "run_config.json").read_text())
    assert config["model_settings"] == {"tokenizer": tok, "input_repr": repr_, "y_bins": yb, "chunk_size": cs, "include_extreme": stats}
    res = _predict(raw, run, tmp_path / "pred", repr_, cs, yb, tok, stats)
    assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-1500:]
    df = pd.read_csv(next((tmp_path / "pred").glob("*.csv")))
    assert list(df.columns) == ["chr", "start", "end", "predicted_label", "semi_ground_truth_label"]
    assert len(df) > 0


# --------------------------------------------- 6 ---------------------------------------------
def test_6_mismatch_guard(trained_runs, raw, tmp_path):
    run = trained_runs["full"]
    res = _predict(raw, run, tmp_path / "a", "window", 3, "30", "cnn", False)  # trained with stats
    assert res.returncode != 0 and "do not match" in res.stderr + res.stdout and "include_extreme" in res.stderr + res.stdout
    res = _predict(raw, run, tmp_path / "b", "window", 3, "64", "cnn", True)
    assert res.returncode != 0 and "y_bins" in res.stderr + res.stdout
    # ECOLE input: chunk_size / y_bins are not compared
    eco = trained_runs["nowindow"]
    assert _predict(raw, eco, tmp_path / "c", "ecole", 1, "none", "cnn", True).returncode == 0
    # without run_config.json the tokenizer is read from the checkpoint keys
    lone = tmp_path / "lone"
    lone.mkdir()
    shutil.copy(trained_runs["linear"]["ckpt"], lone / "model.pt")
    res = _predict(raw, {"ckpt": lone / "model.pt"}, tmp_path / "d", "window", 3, "30", "cnn", True)
    assert res.returncode != 0 and "linear tokenizer" in res.stderr + res.stdout
