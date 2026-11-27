#!/usr/bin/env python3
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from torch.utils.data import Dataset

from performer_pytorch import Performer


EXON_SIZE = 1000
PADDED_SIZE = 1005
MASK_SIZE = 1006
PATCH_SIZE = 1
NO_LAYERS = 3
FEATURE_SIZE = 192
NUM_CLASS = 3

CLASS_TO_ID = {
    "nocall": 0,
    "duplication": 1,
    "deletion": 2,
}

LABEL_TO_ID = {
    "<NO-CALL>": 0,
    "NO-CALL": 0,
    "nocall": 0,
    "0": 0,
    "<DUP>": 1,
    "DUP": 1,
    "duplication": 1,
    "dup": 1,
    "1": 1,
    "<DEL>": 2,
    "DEL": 2,
    "deletion": 2,
    "del": 2,
    "2": 2,
}


def message(text: str) -> None:
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}]\tECOLE:\t{text}", flush=True)


def convert_chr_to_integer(chr_value: object) -> int:
    chr_str = str(chr_value)
    if chr_str.startswith("chr"):
        chr_str = chr_str[3:]
    if chr_str == "Y":
        return 23
    if chr_str == "X":
        return 24
    return int(chr_str)


def chr_to_string(chr_value: object) -> str:
    chr_int = convert_chr_to_integer(chr_value)
    if chr_int == 23:
        return "chrY"
    if chr_int == 24:
        return "chrX"
    return f"chr{chr_int}"


def parse_label(label_value: object) -> int:
    label = str(label_value)
    if label not in LABEL_TO_ID:
        raise ValueError(f"Unsupported label: {label}")
    return LABEL_TO_ID[label]


def load_stats(stats_path: Path) -> Tuple[float, float]:
    with stats_path.open("r", encoding="utf-8") as handle:
        line = handle.readline().strip()
    mean_str, std_str = [item.strip() for item in line.split(",")]
    return float(mean_str), float(std_str)


def pad_one_pre(sequence: Sequence[float], maxlen: int = PADDED_SIZE, value: float = -1.0) -> np.ndarray:
    padded = np.full((maxlen,), value, dtype=np.float32)
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.shape[0] > maxlen:
        seq = seq[-maxlen:]
    padded[-seq.shape[0] :] = seq
    return padded


class PositionalEmbedding(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        inv_freq = 1.0 / (1000000000 ** (torch.arange(0, channels, 2).float() / channels))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, tensor: torch.Tensor, chrms: torch.Tensor, strt: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
        size = EXON_SIZE + 1
        batch_size = tensor.shape[0]

        pos = torch.linspace(strt[0, 0].item(), ends[0, 0].item(), size, device=tensor.device).type(self.inv_freq.type())
        sin_inp = torch.einsum("i,j->ij", pos, self.inv_freq)
        emb = torch.cat((sin_inp.sin(), sin_inp.cos()), dim=-1)[None, :, :]

        for i in range(1, batch_size):
            pos = torch.linspace(
                strt[i, 0].item(),
                ends[i, 0].item(),
                size,
                device=tensor.device,
            ).type(self.inv_freq.type())
            sin_inp = torch.einsum("i,j->ij", pos, self.inv_freq)
            emb_i = torch.cat((sin_inp.sin(), sin_inp.cos()), dim=-1)[None, :, :]
            emb = torch.cat((emb, emb_i), 0)
        return emb


class CNVcaller(nn.Module):
    def __init__(self, exon_size: int = EXON_SIZE, patch_size: int = PATCH_SIZE, depth: int = NO_LAYERS, embed_dim: int = FEATURE_SIZE, num_class: int = NUM_CLASS, channels: int = 1):
        super().__init__()
        assert exon_size % patch_size == 0, "Exon size must be divisible by patch size."
        patch_dim = channels * patch_size
        self.patch_size = patch_size
        self.exon_size = exon_size
        self.pos_emb = PositionalEmbedding(embed_dim)
        self.patch_to_embedding = nn.Linear(patch_dim, embed_dim)
        self.chromosome_token = nn.Parameter(torch.randn(1, 24, embed_dim))
        self.to_cls_token = nn.Identity()
        self.attention = Performer(dim=embed_dim, depth=depth, heads=8)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        self.mlp_head2 = nn.Linear(embed_dim, num_class)

    def forward(self, exon: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        chrs = exon[:, :, -1]
        strt = exon[:, :, -2]
        ends = exon[:, :, -3]

        exon = torch.index_select(exon, 2, torch.arange(self.exon_size, device=exon.device))
        mask = torch.index_select(mask, 1, torch.arange(self.exon_size + 1, device=exon.device))

        x = rearrange(exon, "b c (h p1) -> b h (p1 c)", p1=self.patch_size)
        x = self.patch_to_embedding(x)

        chr_indices = (chrs[:, 0].round().long() - 1).clamp(0, self.chromosome_token.size(1) - 1)
        chromosome_tokens = self.chromosome_token[0, chr_indices, :].unsqueeze(1)

        x = torch.cat((chromosome_tokens, x), dim=1)
        x = x + self.pos_emb(x, chrs, strt, ends)
        x = self.attention(x, input_mask=mask)
        x = self.to_cls_token(x[:, 0])
        x = self.mlp_head(x)
        return self.mlp_head2(x)


def build_model(model_path: Path, device: torch.device) -> CNVcaller:
    model = CNVcaller()
    state_dict = torch.load(model_path, map_location=device, weights_only=False)  # trusted: repo checkpoints or our own training outputs
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)
    model.eval()
    return model.to(device)


def make_dataloader_kwargs(batch_size: int, num_workers: int, shuffle: bool, use_cuda: bool) -> Dict[str, object]:
    kwargs: Dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": use_cuda,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return kwargs


class EcoleFolderDataset(Dataset):
    def __init__(self, root_dir: Path, noise_std: float = 2.0):
        self.root_dir = Path(root_dir)
        self.noise_std = float(noise_std)
        self.samples = self._build_samples()
        if not self.samples:
            raise FileNotFoundError(f"No .npy/.npz samples found under {self.root_dir}")

    def _build_samples(self) -> List[Tuple[Path, int]]:
        samples: List[Tuple[Path, int]] = []
        for class_name, class_id in CLASS_TO_ID.items():
            class_dir = self.root_dir / class_name
            if not class_dir.is_dir():
                continue
            for path in sorted(class_dir.glob("*.npy")):
                samples.append((path, class_id))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        exon = np.load(path, allow_pickle=True).astype(np.float32, copy=True)
        if exon.shape != (1, PADDED_SIZE):
            exon = exon.reshape(1, PADDED_SIZE).astype(np.float32, copy=False)

        if self.noise_std > 0:
            valid_mask = exon[:, :EXON_SIZE] != -1.0
            noise = np.random.normal(0.0, self.noise_std, size=(1, EXON_SIZE)).astype(np.float32)
            exon[:, :EXON_SIZE] = np.where(valid_mask, exon[:, :EXON_SIZE] + noise, exon[:, :EXON_SIZE])

        return torch.from_numpy(exon), label


class EcoleRawPredictionDataset(Dataset):
    def __init__(self, npy_file_path: Path):
        self.npy_file_path = Path(npy_file_path)
        self.rows = np.load(self.npy_file_path, allow_pickle=True)
        self.valid_indices = self._find_valid_indices()

    def _find_valid_indices(self) -> List[int]:
        valid_indices: List[int] = []
        for index, row in enumerate(self.rows):
            read_depth = list(row[4])
            if len(read_depth) + 5 >= MASK_SIZE:
                continue
            valid_indices.append(index)
        return valid_indices

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.rows[self.valid_indices[index]]
        sample = str(row[0])
        chr_value = row[1]
        chr_int = convert_chr_to_integer(chr_value)
        chr_string = chr_to_string(chr_value)
        start = int(row[2])
        end = int(row[3])
        label_text = str(row[5])
        label_id = parse_label(label_text)

        read_depth = list(row[4])
        read_depth.extend([0, 0, end, start, chr_int])
        exon = pad_one_pre(read_depth)[None, :]

        return {
            "exon": torch.from_numpy(exon),
            "label": label_id,
            "label_text": label_text,
            "sample": sample,
            "chr": chr_string,
            "start": start,
            "end": end,
        }


def prepare_model_batch(exons: torch.Tensor, mean_value: float, std_value: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    exons = exons.to(device, dtype=torch.float32, non_blocking=True)
    mask = torch.logical_not(exons == -1.0).squeeze(1)
    exons[:, :, :EXON_SIZE] -= mean_value
    exons[:, :, :EXON_SIZE] /= std_value

    real_mask = torch.ones(exons.size(0), MASK_SIZE, dtype=torch.bool, device=device)
    real_mask[:, 1:] = mask
    return exons, real_mask


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_id: int) -> Tuple[float, float, float]:
    tp = float(np.sum((y_true == class_id) & (y_pred == class_id)))
    fp = float(np.sum((y_true != class_id) & (y_pred == class_id)))
    fn = float(np.sum((y_true == class_id) & (y_pred != class_id)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def build_metric_row(epoch: int, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float | int]:
    precision_del, recall_del, f1_del = compute_binary_metrics(y_true, y_pred, 2)
    precision_dup, recall_dup, f1_dup = compute_binary_metrics(y_true, y_pred, 1)
    return {
        "ep": int(epoch),
        "precision_del": precision_del,
        "precision_dup": precision_dup,
        "precision_overall": (precision_del + precision_dup) / 2.0,
        "recall_del": recall_del,
        "recall_dup": recall_dup,
        "recall_overall": (recall_del + recall_dup) / 2.0,
        "f1_del": f1_del,
        "f1_dup": f1_dup,
        "f1_overall": (f1_del + f1_dup) / 2.0,
    }


def parse_epoch_dir_name(name: str) -> int | None:
    if not name.endswith("ep"):
        return None
    value = name[:-2]
    if not value.isdigit():
        return None
    return int(value)


def discover_epoch_dirs(outputs_root: Path) -> List[Tuple[int, Path]]:
    epoch_dirs: List[Tuple[int, Path]] = []
    for child in sorted(Path(outputs_root).iterdir(), key=lambda item: item.name):
        if not child.is_dir():
            continue
        epoch = parse_epoch_dir_name(child.name)
        if epoch is not None:
            epoch_dirs.append((epoch, child))
    return sorted(epoch_dirs, key=lambda item: item[0])


def ensure_paths_exist(paths: Iterable[Path]) -> None:
    for path in paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"Required path does not exist: {path}")
