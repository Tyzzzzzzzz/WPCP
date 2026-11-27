"""Shared feature code for WPCP training, preprocessing and prediction.

Only numpy is imported, so the preprocessing script runs without torch.

- ``transform_exon``: per-target min-max quantisation to ``y_bins`` and averaging over ``chunk_size``
  points (the tokens). Moved here unchanged from the three former copies; ``y_bins=None`` ("none") scales
  continuously to [0, NONE_SCALE] instead of rounding to integer bins.
- ``ecole_positions``: ECOLE's input representation (raw per-position depth, at most 1000 positions).
- ``raw_depth_stats``: the distributional token ``[min, max, mean, var]`` of the raw read depth of a
  target (``np.var`` with ddof=0), computed in float64 and returned as float32, with no other
  transformation. The cache writer and ``predict.py`` both use it, so their values are bit-identical.
- Cache layout (``cache_format = postchunk_rawstats_v2``), one row of width ``max_tokens + 9``::

      [ tokens padded with -1 to max_tokens | raw_min, raw_max, raw_mean, raw_var | 0, 0, end, start, chr_int ]

  The metadata stays in the last 5 positions, so model code reading ``exon[:, 0, -1/-2/-3]`` is unchanged.
  The old layout (width ``max_tokens + 5``, no stats) is rejected with a clear error.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np

STATS_LEN = 4
META_LEN = 5
CACHE_FORMAT = "postchunk_rawstats_v2"

# y_bins "none": continuous min-max scaling to [0, NONE_SCALE]. NONE_SCALE matches the default y_bins - 1
# (30 - 1), so only the rounding to integer bins is removed.
NONE_SCALE = 29

INPUT_REPRS = ("window", "ecole")
ECOLE_MAX_POSITIONS = 1000
ECOLE_STATS_PATH = Path(__file__).resolve().parents[1] / "baselines" / "ecole" / "ecole_stats.txt"


def parse_y_bins(value: Union[str, int, None]) -> Optional[int]:
    """CLI helper: an integer number of bins, or "none" (continuous scaling) -> None."""
    if value is None:
        return None
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("y_bins must be > 0")
        return value
    text = str(value).strip().lower()
    if text in ("none", "null"):
        return None
    bins = int(text)
    if bins <= 0:
        raise ValueError("y_bins must be > 0")
    return bins


def y_bins_label(y_bins: Optional[int]) -> str:
    """How y_bins is written in tags, folder names and summaries: the integer, or "none"."""
    return "none" if y_bins is None else str(int(y_bins))


def load_ecole_stats(path: Optional[Path] = None) -> Tuple[float, float]:
    """ECOLE's global read-depth (mean, std) from src/baselines/ecole/ecole_stats.txt."""
    text = Path(path or ECOLE_STATS_PATH).read_text(encoding="utf-8").splitlines()[0]
    mean_str, std_str = [item.strip() for item in text.split(",")]
    return float(mean_str), float(std_str)


def transform_exon(raw_rds_list, y_bins: Optional[int], chunk_size: int) -> Optional[list]:
    if not isinstance(raw_rds_list, (list, np.ndarray)) or len(raw_rds_list) == 0:
        return None

    signal = np.asarray(raw_rds_list, dtype=float)
    sig_min, sig_max = np.min(signal), np.max(signal)
    if sig_max == sig_min:
        quantized_signal = np.zeros_like(signal, dtype=float)
    elif y_bins is None:
        quantized_signal = NONE_SCALE * (signal - sig_min) / (sig_max - sig_min)
    else:
        bin_width = (sig_max - sig_min) / y_bins
        normalized_signal = (signal - sig_min) / bin_width
        quantized_signal = np.floor(normalized_signal)
        quantized_signal = np.clip(quantized_signal, 0, y_bins - 1)

    return [
        float(np.mean(chunk))
        for i in range(0, len(quantized_signal), chunk_size)
        for chunk in [quantized_signal[i : i + chunk_size]]
    ]


def ecole_positions(raw_rds_list, max_positions: int = ECOLE_MAX_POSITIONS) -> Optional[np.ndarray]:
    """ECOLE's input representation: the raw per-position depth unchanged (float32), or None if longer than
    max_positions. Normalisation with ECOLE's global statistics happens inside the model (input_norm)."""
    signal = np.asarray(raw_rds_list, dtype=np.float32).reshape(-1)
    if signal.shape[0] > max_positions:
        return None
    return signal


def raw_depth_stats(raw_rds_list) -> np.ndarray:
    """``[min, max, mean, var]`` (ddof=0) of the raw depth; float64 arithmetic, float32 result, shape (4,)."""
    signal = np.asarray(raw_rds_list, dtype=np.float64).reshape(-1)
    if signal.size == 0:
        raise ValueError("raw_depth_stats needs a non-empty read-depth array")
    stats = np.array([np.min(signal), np.max(signal), np.mean(signal), np.var(signal)], dtype=np.float64)
    return stats.astype(np.float32)


def pack_cached_example(tokens: Sequence[float], stats: Sequence[float], start, end, chr_int, max_tokens: int) -> np.ndarray:
    """One cached training example, shape ``(1, max_tokens + 9)``, float32."""
    tokens_arr = np.asarray(tokens, dtype=np.float32).reshape(-1)
    if tokens_arr.shape[0] > max_tokens:
        raise ValueError(f"{tokens_arr.shape[0]} tokens exceed max_tokens={max_tokens}")
    stats_arr = np.asarray(stats, dtype=np.float32).reshape(-1)
    if stats_arr.shape[0] != STATS_LEN:
        raise ValueError(f"stats must have {STATS_LEN} values, got {stats_arr.shape[0]}")
    padded = np.full(max_tokens, -1.0, dtype=np.float32)
    padded[: tokens_arr.shape[0]] = tokens_arr
    metadata = np.array([0, 0, float(end), float(start), float(chr_int)], dtype=np.float32)
    return np.concatenate([padded, stats_arr, metadata])[np.newaxis, :]


def unpack_cached_example(arr, max_tokens: int, source: str = "") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(padded_tokens, stats, metadata)`` from a cached example of width ``max_tokens + 9``."""
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    width = data.shape[-1]
    where = f": {source}" if source else ""
    if width == max_tokens + META_LEN:
        raise ValueError(
            f"Old postchunk cache without raw-depth stats (width {width} = max_tokens + {META_LEN}){where}. "
            "Rebuild it with scripts/preprocess/postchunk/preprocess_raw_data_postchunk.py "
            f"(cache_format {CACHE_FORMAT}, width max_tokens + {STATS_LEN + META_LEN})."
        )
    if width != max_tokens + STATS_LEN + META_LEN:
        raise ValueError(
            f"Postchunk cached item has width {width}, expected {max_tokens + STATS_LEN + META_LEN} "
            f"(max_tokens={max_tokens} + {STATS_LEN} stats + {META_LEN} metadata){where}"
        )
    row = data[0]
    return row[:max_tokens], row[max_tokens : max_tokens + STATS_LEN], row[-META_LEN:]
