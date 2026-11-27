"""ECOLE input construction (numpy only, so the preprocessing scripts run without torch).

ECOLE takes a fixed input of shape (1, 1005): up to 1,000 raw read-depth values, then the five metadata
values [0, 0, end, start, chr_int] (chrY = 23, chrX = 24), front-padded with -1, exactly as ECOLE's
official code builds it for training (create_dataset.py) and prediction (ECOLE_call.py) with keras
``pad_sequences`` (default ``padding="pre"``):

    [ -1 ... -1 | depth (<= 1000 values) | 0, 0, end, start, chr_int ]

``build_ecole_input`` is the one builder used by the ECOLE fine-tuning data builders and by
``EcoleRawPredictionDataset``, so training examples are bit-identical to the prediction input.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

EXON_SIZE = 1000
PADDED_SIZE = 1005


def convert_chr_to_integer(chr_value: object) -> int:
    chr_str = str(chr_value)
    if chr_str.startswith("chr"):
        chr_str = chr_str[3:]
    if chr_str == "Y":
        return 23
    if chr_str == "X":
        return 24
    return int(chr_str)


def pad_one_pre(sequence: Sequence[float], maxlen: int = PADDED_SIZE, value: float = -1.0) -> np.ndarray:
    padded = np.full((maxlen,), value, dtype=np.float32)
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.shape[0] > maxlen:
        seq = seq[-maxlen:]
    padded[-seq.shape[0] :] = seq
    return padded


def build_ecole_input(read_depth, chr_value, start, end) -> np.ndarray:
    """Return the (1, 1005) float32 ECOLE input: depth + [0, 0, end, start, chr_int], front-padded with -1."""
    return pad_one_pre(list(read_depth) + [0, 0, end, start, convert_chr_to_integer(chr_value)])[None, :]


def is_front_padded(exon: np.ndarray) -> bool:
    """True if, among the first EXON_SIZE positions, the -1 values form a prefix (ECOLE layout)."""
    pad = np.asarray(exon, dtype=np.float32).reshape(-1)[:EXON_SIZE] == -1.0
    n_pad = int(pad.sum())
    return bool(pad[:n_pad].all() and not pad[n_pad:].any())
