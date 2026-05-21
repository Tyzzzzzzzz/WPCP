import hashlib
import json
import logging
import os
import random
import shutil
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


PAIRED_OMICS_RETRIEVAL_SEED = 0
PAIRED_OMICS_SAMPLE_CACHE_VERSION = 1
PAIRED_OMICS_SAMPLE_CACHE_MAX_OPEN_PER_WORKER = 128


@dataclass(frozen=True)
class PositionEntry:
    row_index: int
    chrom: str
    start: int
    end: int
    wes_length: int
    wgs_length: int
    is_valid: bool

    @property
    def key(self) -> Tuple[str, int, int]:
        return self.chrom, self.start, self.end


@dataclass(frozen=True)
class PositionBatchRef:
    row_index: int
    position_key: Tuple[str, int, int]
    sample_ids: Tuple[str, ...]


@dataclass
class PairedOmicsSplitMetadata:
    sample_ids: List[str]
    positions: List[PositionEntry]
    num_positions: int
    eligible_position_count: int
    dropped_position_count: int
    sample_batches_per_position: int
    num_pairs: int
    num_batches: int
    selected_batch_refs: Optional[List[PositionBatchRef]] = None


@dataclass
class PairedOmicsSampleCacheHeader:
    sample_id: str
    chroms: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    wes_lengths: np.ndarray
    wgs_lengths: np.ndarray


@dataclass
class PairedOmicsSampleCachePayload:
    header: PairedOmicsSampleCacheHeader
    wes_offsets: np.ndarray
    wgs_offsets: np.ndarray
    wes_values: np.ndarray
    wgs_values: np.ndarray


def _stable_sample_key(sample_id: str) -> Tuple[str, str]:
    digest = hashlib.md5(sample_id.encode("utf-8")).hexdigest()
    return digest, sample_id


def split_paired_omics_sample_ids(sample_ids: Sequence[str], val_ratio: float) -> Tuple[List[str], List[str]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"paired omics val ratio must be in (0, 1), got {val_ratio}.")

    unique_sample_ids = sorted({str(sample_id) for sample_id in sample_ids}, key=_stable_sample_key)
    if len(unique_sample_ids) < 2:
        raise ValueError("paired omics requires at least two overlapping sample IDs to build train/val splits.")

    val_count = max(1, int(round(len(unique_sample_ids) * val_ratio)))
    val_count = min(val_count, len(unique_sample_ids) - 1)
    train_count = len(unique_sample_ids) - val_count
    return unique_sample_ids[:train_count], unique_sample_ids[train_count:]


def load_overlap_sample_ids(pairs_json_path: str) -> List[str]:
    with open(pairs_json_path, "r", encoding="utf-8") as handle:
        pairs = json.load(handle)

    if "in both" not in pairs:
        raise KeyError(f'Expected key "in both" in {pairs_json_path}.')

    sample_ids = [str(sample_id) for sample_id in pairs["in both"]]
    if not sample_ids:
        raise ValueError(f'No overlapping sample IDs found in {pairs_json_path}.')
    return sample_ids


def pack_omics_region(depth_values: Sequence[float], max_len: int, y_bins: int) -> np.ndarray:
    signal = np.asarray(depth_values, dtype=np.float32)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("depth signal must be a non-empty 1D sequence.")
    if signal.size > max_len:
        raise ValueError(f"depth signal length {signal.size} exceeds max_len {max_len}.")
    if y_bins <= 0:
        raise ValueError(f"y_bins must be positive, got {y_bins}.")

    sig_min = float(signal.min())
    sig_max = float(signal.max())
    sig_mean = float(signal.mean())
    sig_var = float(signal.var())

    if sig_max == sig_min:
        quantized = np.zeros_like(signal, dtype=np.float32)
    else:
        normalized = (signal - sig_min) / (sig_max - sig_min)
        quantized = np.floor(normalized * y_bins)
        quantized = np.clip(quantized, 0, y_bins - 1).astype(np.float32)

    packed = np.full(max_len + 4, -1.0, dtype=np.float32)
    packed[:signal.size] = quantized
    packed[max_len:] = np.asarray([sig_min, sig_max, sig_mean, sig_var], dtype=np.float32)
    return packed


def _row_to_tuple(row: np.ndarray) -> Tuple[str, str, int, int, Sequence[float]]:
    if isinstance(row, np.ndarray):
        row = row.tolist()
    if len(row) != 5:
        raise ValueError(f"Expected row format [sample_id, chr, start, end, depth_list], got length {len(row)}.")

    row_sample_id = str(row[0])
    chrom = str(row[1])
    start = int(row[2])
    end = int(row[3])
    depth_values = row[4]
    return row_sample_id, chrom, start, end, depth_values


def _load_sample_arrays(sample_id: str, wes_root: str, wgs_root: str) -> Tuple[np.ndarray, np.ndarray]:
    wes_path = Path(wes_root) / f"{sample_id}.npy"
    wgs_path = Path(wgs_root) / f"{sample_id}.npy"
    if not wes_path.is_file():
        raise FileNotFoundError(f"Missing WES sample file: {wes_path}")
    if not wgs_path.is_file():
        raise FileNotFoundError(f"Missing WGS sample file: {wgs_path}")

    wes_rows = np.load(wes_path, allow_pickle=True)
    wgs_rows = np.load(wgs_path, allow_pickle=True)
    if len(wes_rows) != len(wgs_rows):
        raise AssertionError(
            f"Sample {sample_id} row count mismatch: WES has {len(wes_rows)}, WGS has {len(wgs_rows)}."
        )
    return wes_rows, wgs_rows


def _paired_omics_sample_cache_paths(sample_cache_root: str, sample_id: str) -> Dict[str, Path]:
    safe_sample_id = sample_id.replace(os.sep, "_")
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:16]
    cache_dir = Path(sample_cache_root) / f"{digest}_{safe_sample_id}"
    return {
        "dir": cache_dir,
        "manifest": cache_dir / "manifest.json",
        "chroms": cache_dir / "chroms.npy",
        "starts": cache_dir / "starts.npy",
        "ends": cache_dir / "ends.npy",
        "wes_lengths": cache_dir / "wes_lengths.npy",
        "wgs_lengths": cache_dir / "wgs_lengths.npy",
        "wes_offsets": cache_dir / "wes_offsets.npy",
        "wgs_offsets": cache_dir / "wgs_offsets.npy",
        "wes_values": cache_dir / "wes_values.npy",
        "wgs_values": cache_dir / "wgs_values.npy",
    }


def _paired_omics_sample_cache_files_exist(cache_paths: Dict[str, Path]) -> bool:
    required_keys = (
        "manifest",
        "chroms",
        "starts",
        "ends",
        "wes_lengths",
        "wgs_lengths",
        "wes_offsets",
        "wgs_offsets",
        "wes_values",
        "wgs_values",
    )
    return all(cache_paths[key].is_file() for key in required_keys)


def _load_paired_omics_sample_cache_manifest(cache_paths: Dict[str, Path]) -> Dict[str, object]:
    with open(cache_paths["manifest"], "r", encoding="utf-8") as handle:
        return json.load(handle)


def _paired_omics_sample_cache_is_current(
    sample_id: str,
    wes_root: str,
    wgs_root: str,
    sample_cache_root: str,
) -> bool:
    cache_paths = _paired_omics_sample_cache_paths(sample_cache_root, sample_id)
    if not _paired_omics_sample_cache_files_exist(cache_paths):
        return False

    try:
        manifest = _load_paired_omics_sample_cache_manifest(cache_paths)
    except (OSError, json.JSONDecodeError):
        return False

    if manifest.get("version") != PAIRED_OMICS_SAMPLE_CACHE_VERSION:
        return False
    if manifest.get("sample_id") != sample_id:
        return False

    source_specs = (
        ("wes", Path(wes_root) / f"{sample_id}.npy"),
        ("wgs", Path(wgs_root) / f"{sample_id}.npy"),
    )
    for prefix, source_path in source_specs:
        manifest_path = manifest.get(f"{prefix}_source_path")
        if manifest_path and os.path.realpath(str(source_path)) != manifest_path:
            return False
        if source_path.is_file():
            stat_result = source_path.stat()
            if manifest.get(f"{prefix}_source_size") != stat_result.st_size:
                return False
            if manifest.get(f"{prefix}_source_mtime_ns") != stat_result.st_mtime_ns:
                return False

    return True


def _load_paired_omics_sample_cache_header(
    sample_id: str,
    sample_cache_root: str,
    mmap_mode: Optional[str] = None,
) -> PairedOmicsSampleCacheHeader:
    cache_paths = _paired_omics_sample_cache_paths(sample_cache_root, sample_id)
    if not _paired_omics_sample_cache_files_exist(cache_paths):
        raise FileNotFoundError(f"Missing paired_omics sample cache for {sample_id}: {cache_paths['dir']}")

    manifest = _load_paired_omics_sample_cache_manifest(cache_paths)
    if manifest.get("version") != PAIRED_OMICS_SAMPLE_CACHE_VERSION or manifest.get("sample_id") != sample_id:
        raise ValueError(f"Invalid paired_omics sample cache manifest for {sample_id}: {cache_paths['manifest']}")

    load_kwargs = {"allow_pickle": False}
    if mmap_mode is not None:
        load_kwargs["mmap_mode"] = mmap_mode

    return PairedOmicsSampleCacheHeader(
        sample_id=sample_id,
        chroms=np.load(cache_paths["chroms"], **load_kwargs),
        starts=np.load(cache_paths["starts"], **load_kwargs),
        ends=np.load(cache_paths["ends"], **load_kwargs),
        wes_lengths=np.load(cache_paths["wes_lengths"], **load_kwargs),
        wgs_lengths=np.load(cache_paths["wgs_lengths"], **load_kwargs),
    )


def _write_paired_omics_sample_cache(
    sample_id: str,
    wes_root: str,
    wgs_root: str,
    wes_rows: np.ndarray,
    wgs_rows: np.ndarray,
    sample_cache_root: str,
) -> PairedOmicsSampleCacheHeader:
    cache_paths = _paired_omics_sample_cache_paths(sample_cache_root, sample_id)
    cache_paths["dir"].parent.mkdir(parents=True, exist_ok=True)

    chroms: List[str] = []
    starts: List[int] = []
    ends: List[int] = []
    wes_lengths: List[int] = []
    wgs_lengths: List[int] = []
    wes_offsets = [0]
    wgs_offsets = [0]
    wes_values: List[np.ndarray] = []
    wgs_values: List[np.ndarray] = []

    for row_index, (wes_row, wgs_row) in enumerate(zip(wes_rows, wgs_rows)):
        position_key, wes_depth, wgs_depth = _validate_row(sample_id, row_index, wes_row, wgs_row)
        chroms.append(position_key[0])
        starts.append(position_key[1])
        ends.append(position_key[2])

        wes_length = int(wes_depth.size)
        wgs_length = int(wgs_depth.size)
        wes_lengths.append(wes_length)
        wgs_lengths.append(wgs_length)
        wes_offsets.append(wes_offsets[-1] + wes_length)
        wgs_offsets.append(wgs_offsets[-1] + wgs_length)
        wes_values.append(wes_depth.astype(np.float32, copy=False))
        wgs_values.append(wgs_depth.astype(np.float32, copy=False))

    chroms_array = np.asarray(chroms)
    starts_array = np.asarray(starts, dtype=np.int64)
    ends_array = np.asarray(ends, dtype=np.int64)
    wes_lengths_array = np.asarray(wes_lengths, dtype=np.int32)
    wgs_lengths_array = np.asarray(wgs_lengths, dtype=np.int32)
    wes_offsets_array = np.asarray(wes_offsets, dtype=np.int64)
    wgs_offsets_array = np.asarray(wgs_offsets, dtype=np.int64)
    wes_values_array = np.concatenate(wes_values).astype(np.float32, copy=False) if wes_values else np.empty(0, dtype=np.float32)
    wgs_values_array = np.concatenate(wgs_values).astype(np.float32, copy=False) if wgs_values else np.empty(0, dtype=np.float32)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"{cache_paths['dir'].name}.tmp-", dir=str(cache_paths["dir"].parent)))
    try:
        np.save(tmp_dir / "chroms.npy", chroms_array, allow_pickle=False)
        np.save(tmp_dir / "starts.npy", starts_array, allow_pickle=False)
        np.save(tmp_dir / "ends.npy", ends_array, allow_pickle=False)
        np.save(tmp_dir / "wes_lengths.npy", wes_lengths_array, allow_pickle=False)
        np.save(tmp_dir / "wgs_lengths.npy", wgs_lengths_array, allow_pickle=False)
        np.save(tmp_dir / "wes_offsets.npy", wes_offsets_array, allow_pickle=False)
        np.save(tmp_dir / "wgs_offsets.npy", wgs_offsets_array, allow_pickle=False)
        np.save(tmp_dir / "wes_values.npy", wes_values_array, allow_pickle=False)
        np.save(tmp_dir / "wgs_values.npy", wgs_values_array, allow_pickle=False)

        wes_source_path = Path(wes_root) / f"{sample_id}.npy"
        wgs_source_path = Path(wgs_root) / f"{sample_id}.npy"
        manifest = {
            "version": PAIRED_OMICS_SAMPLE_CACHE_VERSION,
            "sample_id": sample_id,
            "num_rows": len(chroms_array),
            "wes_source_path": os.path.realpath(str(wes_source_path)),
            "wes_source_size": wes_source_path.stat().st_size,
            "wes_source_mtime_ns": wes_source_path.stat().st_mtime_ns,
            "wgs_source_path": os.path.realpath(str(wgs_source_path)),
            "wgs_source_size": wgs_source_path.stat().st_size,
            "wgs_source_mtime_ns": wgs_source_path.stat().st_mtime_ns,
        }
        with open(tmp_dir / "manifest.json", "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, sort_keys=True)

        if cache_paths["dir"].exists():
            shutil.rmtree(tmp_dir)
        else:
            os.rename(tmp_dir, cache_paths["dir"])
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    return PairedOmicsSampleCacheHeader(
        sample_id=sample_id,
        chroms=chroms_array,
        starts=starts_array,
        ends=ends_array,
        wes_lengths=wes_lengths_array,
        wgs_lengths=wgs_lengths_array,
    )


def _get_or_build_paired_omics_sample_cache_header(
    sample_id: str,
    wes_root: str,
    wgs_root: str,
    sample_cache_root: str,
) -> PairedOmicsSampleCacheHeader:
    if _paired_omics_sample_cache_is_current(
        sample_id=sample_id,
        wes_root=wes_root,
        wgs_root=wgs_root,
        sample_cache_root=sample_cache_root,
    ):
        return _load_paired_omics_sample_cache_header(sample_id, sample_cache_root)

    wes_rows, wgs_rows = _load_sample_arrays(sample_id, wes_root, wgs_root)
    return _write_paired_omics_sample_cache(
        sample_id=sample_id,
        wes_root=wes_root,
        wgs_root=wgs_root,
        wes_rows=wes_rows,
        wgs_rows=wgs_rows,
        sample_cache_root=sample_cache_root,
    )


def _load_paired_omics_sample_cache_payload(
    sample_id: str,
    sample_cache_root: str,
) -> PairedOmicsSampleCachePayload:
    cache_paths = _paired_omics_sample_cache_paths(sample_cache_root, sample_id)
    # Keep small header arrays in memory so each cached payload only holds the
    # two large depth-value memmaps open.
    header = _load_paired_omics_sample_cache_header(sample_id, sample_cache_root)
    load_kwargs = {"allow_pickle": False, "mmap_mode": "r"}
    return PairedOmicsSampleCachePayload(
        header=header,
        wes_offsets=np.load(cache_paths["wes_offsets"], allow_pickle=False),
        wgs_offsets=np.load(cache_paths["wgs_offsets"], allow_pickle=False),
        wes_values=np.load(cache_paths["wes_values"], **load_kwargs),
        wgs_values=np.load(cache_paths["wgs_values"], **load_kwargs),
    )


def _close_memmap_array(array: np.ndarray) -> None:
    if not isinstance(array, np.memmap):
        return
    mmap_handle = getattr(array, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()


def _close_paired_omics_sample_cache_payload(payload: PairedOmicsSampleCachePayload) -> None:
    _close_memmap_array(payload.wes_values)
    _close_memmap_array(payload.wgs_values)


def ensure_paired_omics_sample_cache(
    sample_ids: Sequence[str],
    wes_root: str,
    wgs_root: str,
    sample_cache_root: Optional[str],
) -> None:
    if not sample_cache_root:
        return

    for sample_id in sorted({str(sample_id) for sample_id in sample_ids}):
        if _paired_omics_sample_cache_is_current(sample_id, wes_root, wgs_root, sample_cache_root):
            continue
        _get_or_build_paired_omics_sample_cache_header(
            sample_id=sample_id,
            wes_root=wes_root,
            wgs_root=wgs_root,
            sample_cache_root=sample_cache_root,
        )


def paired_omics_sample_caches_ready(sample_ids: Sequence[str], sample_cache_root: Optional[str]) -> bool:
    if not sample_cache_root:
        return True

    for sample_id in sorted({str(sample_id) for sample_id in sample_ids}):
        cache_paths = _paired_omics_sample_cache_paths(sample_cache_root, sample_id)
        if not _paired_omics_sample_cache_files_exist(cache_paths):
            return False
        try:
            manifest = _load_paired_omics_sample_cache_manifest(cache_paths)
        except (OSError, json.JSONDecodeError):
            return False
        if manifest.get("version") != PAIRED_OMICS_SAMPLE_CACHE_VERSION or manifest.get("sample_id") != sample_id:
            return False

    return True


def _validate_row(
    sample_id: str,
    row_index: int,
    wes_row: np.ndarray,
    wgs_row: np.ndarray,
) -> Tuple[Tuple[str, int, int], np.ndarray, np.ndarray]:
    wes_sample_id, wes_chr, wes_start, wes_end, wes_depth = _row_to_tuple(wes_row)
    wgs_sample_id, wgs_chr, wgs_start, wgs_end, wgs_depth = _row_to_tuple(wgs_row)

    if wes_sample_id != sample_id or wgs_sample_id != sample_id:
        raise AssertionError(
            f"Sample file {sample_id} contains mismatched row sample IDs at row {row_index}: "
            f"WES={wes_sample_id}, WGS={wgs_sample_id}."
        )
    if (wes_chr, wes_start, wes_end) != (wgs_chr, wgs_start, wgs_end):
        raise AssertionError(
            f"Sample {sample_id} row {row_index} coordinate mismatch: "
            f"WES={(wes_chr, wes_start, wes_end)} vs WGS={(wgs_chr, wgs_start, wgs_end)}."
        )

    wes_depth = np.asarray(wes_depth, dtype=np.float32)
    wgs_depth = np.asarray(wgs_depth, dtype=np.float32)
    if wes_depth.ndim != 1 or wgs_depth.ndim != 1:
        raise ValueError(f"Sample {sample_id} row {row_index} depth values must be 1D sequences.")

    return (wes_chr, wes_start, wes_end), wes_depth, wgs_depth


def _chunk_sample_ids(sample_ids: Sequence[str], batch_size: int) -> List[Tuple[str, ...]]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    return [
        tuple(sample_ids[index:index + batch_size])
        for index in range(0, len(sample_ids), batch_size)
        if len(sample_ids[index:index + batch_size]) == batch_size
    ]


def _build_reference_positions(
    sample_id: str,
    wes_rows: np.ndarray,
    wgs_rows: np.ndarray,
    max_len: int,
) -> List[PositionEntry]:
    positions: List[PositionEntry] = []
    seen_keys: Dict[Tuple[str, int, int], int] = {}

    for row_index, (wes_row, wgs_row) in enumerate(zip(wes_rows, wgs_rows)):
        position_key, wes_depth, wgs_depth = _validate_row(sample_id, row_index, wes_row, wgs_row)
        if position_key in seen_keys:
            raise AssertionError(
                f"Reference sample {sample_id} contains duplicate position key {position_key} at "
                f"rows {seen_keys[position_key]} and {row_index}."
            )
        seen_keys[position_key] = row_index

        wes_length = int(wes_depth.size)
        wgs_length = int(wgs_depth.size)
        is_valid = (
            wes_length > 0
            and wgs_length > 0
            and wes_length <= max_len
            and wgs_length <= max_len
        )
        positions.append(
            PositionEntry(
                row_index=row_index,
                chrom=position_key[0],
                start=position_key[1],
                end=position_key[2],
                wes_length=wes_length,
                wgs_length=wgs_length,
                is_valid=is_valid,
            )
        )

    return positions


def _validate_sample_against_reference(
    sample_id: str,
    wes_rows: np.ndarray,
    wgs_rows: np.ndarray,
    reference_sample_id: str,
    reference_positions: Sequence[PositionEntry],
) -> None:
    if len(wes_rows) != len(reference_positions):
        raise AssertionError(
            f"Sample {sample_id} row count mismatch against reference {reference_sample_id}: "
            f"{len(wes_rows)} vs {len(reference_positions)}."
        )

    for row_index, ((wes_row, wgs_row), reference_position) in enumerate(zip(zip(wes_rows, wgs_rows), reference_positions)):
        position_key, wes_depth, wgs_depth = _validate_row(sample_id, row_index, wes_row, wgs_row)
        if position_key != reference_position.key:
            raise AssertionError(
                f"Sample {sample_id} row {row_index} position mismatch against reference {reference_sample_id}: "
                f"expected {reference_position.key}, got {position_key}."
            )

        wes_length = int(wes_depth.size)
        wgs_length = int(wgs_depth.size)
        if wes_length != reference_position.wes_length:
            raise AssertionError(
                f"WES length mismatch at position {position_key}: reference sample {reference_sample_id} has "
                f"{reference_position.wes_length}, sample {sample_id} has {wes_length}."
            )
        if wgs_length != reference_position.wgs_length:
            raise AssertionError(
                f"WGS length mismatch at position {position_key}: reference sample {reference_sample_id} has "
                f"{reference_position.wgs_length}, sample {sample_id} has {wgs_length}."
            )


def _build_reference_positions_from_header(
    sample_header: PairedOmicsSampleCacheHeader,
    max_len: int,
) -> List[PositionEntry]:
    positions: List[PositionEntry] = []
    seen_keys: Dict[Tuple[str, int, int], int] = {}

    for row_index in range(len(sample_header.chroms)):
        position_key = (
            str(sample_header.chroms[row_index]),
            int(sample_header.starts[row_index]),
            int(sample_header.ends[row_index]),
        )
        if position_key in seen_keys:
            raise AssertionError(
                f"Reference sample {sample_header.sample_id} contains duplicate position key {position_key} at "
                f"rows {seen_keys[position_key]} and {row_index}."
            )
        seen_keys[position_key] = row_index

        wes_length = int(sample_header.wes_lengths[row_index])
        wgs_length = int(sample_header.wgs_lengths[row_index])
        is_valid = (
            wes_length > 0
            and wgs_length > 0
            and wes_length <= max_len
            and wgs_length <= max_len
        )
        positions.append(
            PositionEntry(
                row_index=row_index,
                chrom=position_key[0],
                start=position_key[1],
                end=position_key[2],
                wes_length=wes_length,
                wgs_length=wgs_length,
                is_valid=is_valid,
            )
        )

    return positions


def _validate_sample_header_against_reference(
    sample_id: str,
    sample_header: PairedOmicsSampleCacheHeader,
    reference_sample_id: str,
    reference_positions: Sequence[PositionEntry],
) -> None:
    if len(sample_header.chroms) != len(reference_positions):
        raise AssertionError(
            f"Sample {sample_id} row count mismatch against reference {reference_sample_id}: "
            f"{len(sample_header.chroms)} vs {len(reference_positions)}."
        )

    for row_index, reference_position in enumerate(reference_positions):
        position_key = (
            str(sample_header.chroms[row_index]),
            int(sample_header.starts[row_index]),
            int(sample_header.ends[row_index]),
        )
        if position_key != reference_position.key:
            raise AssertionError(
                f"Sample {sample_id} row {row_index} position mismatch against reference {reference_sample_id}: "
                f"expected {reference_position.key}, got {position_key}."
            )

        wes_length = int(sample_header.wes_lengths[row_index])
        wgs_length = int(sample_header.wgs_lengths[row_index])
        if wes_length != reference_position.wes_length:
            raise AssertionError(
                f"WES length mismatch at position {position_key}: reference sample {reference_sample_id} has "
                f"{reference_position.wes_length}, sample {sample_id} has {wes_length}."
            )
        if wgs_length != reference_position.wgs_length:
            raise AssertionError(
                f"WGS length mismatch at position {position_key}: reference sample {reference_sample_id} has "
                f"{reference_position.wgs_length}, sample {sample_id} has {wgs_length}."
            )


def _select_validation_batch_refs(
    eligible_positions: Sequence[PositionEntry],
    sample_chunks: Sequence[Tuple[str, ...]],
    retrieval_size: int,
) -> List[PositionBatchRef]:
    if retrieval_size <= 0:
        return []

    total_batch_count = len(eligible_positions) * len(sample_chunks)
    if total_batch_count == 0:
        return []

    target_batch_count = retrieval_size // len(sample_chunks[0]) if sample_chunks else 0
    if target_batch_count <= 0:
        target_batch_count = 1
    target_batch_count = min(target_batch_count, total_batch_count)

    rng = random.Random(PAIRED_OMICS_RETRIEVAL_SEED)
    selected_batch_refs: List[PositionBatchRef] = []
    seen_batches = 0

    for position in eligible_positions:
        for sample_chunk in sample_chunks:
            batch_ref = PositionBatchRef(
                row_index=position.row_index,
                position_key=position.key,
                sample_ids=sample_chunk,
            )
            seen_batches += 1
            if len(selected_batch_refs) < target_batch_count:
                selected_batch_refs.append(batch_ref)
            else:
                replace_index = rng.randrange(seen_batches)
                if replace_index < target_batch_count:
                    selected_batch_refs[replace_index] = batch_ref

    return sorted(selected_batch_refs, key=lambda ref: (ref.row_index, ref.sample_ids))


def _scan_split_metadata(
    sample_ids: Sequence[str],
    wes_root: str,
    wgs_root: str,
    max_len: int,
    batch_size: int,
    sample_cache_root: Optional[str] = None,
    retrieval_size: Optional[int] = None,
) -> PairedOmicsSplitMetadata:
    if not sample_ids:
        raise ValueError("paired omics split cannot be empty.")

    reference_sample_id = sample_ids[0]
    if sample_cache_root:
        reference_header = _get_or_build_paired_omics_sample_cache_header(
            sample_id=reference_sample_id,
            wes_root=wes_root,
            wgs_root=wgs_root,
            sample_cache_root=sample_cache_root,
        )
        reference_positions = _build_reference_positions_from_header(reference_header, max_len=max_len)
    else:
        reference_wes_rows, reference_wgs_rows = _load_sample_arrays(reference_sample_id, wes_root, wgs_root)
        reference_positions = _build_reference_positions(
            sample_id=reference_sample_id,
            wes_rows=reference_wes_rows,
            wgs_rows=reference_wgs_rows,
            max_len=max_len,
        )

    for sample_id in sample_ids[1:]:
        if sample_cache_root:
            sample_header = _get_or_build_paired_omics_sample_cache_header(
                sample_id=sample_id,
                wes_root=wes_root,
                wgs_root=wgs_root,
                sample_cache_root=sample_cache_root,
            )
            _validate_sample_header_against_reference(
                sample_id=sample_id,
                sample_header=sample_header,
                reference_sample_id=reference_sample_id,
                reference_positions=reference_positions,
            )
        else:
            wes_rows, wgs_rows = _load_sample_arrays(sample_id, wes_root, wgs_root)
            _validate_sample_against_reference(
                sample_id=sample_id,
                wes_rows=wes_rows,
                wgs_rows=wgs_rows,
                reference_sample_id=reference_sample_id,
                reference_positions=reference_positions,
            )

    valid_positions = [position for position in reference_positions if position.is_valid]
    if not valid_positions:
        raise ValueError("paired omics split contains no valid positions after max_len filtering.")

    sample_chunks = _chunk_sample_ids(sample_ids, batch_size=batch_size)
    if not sample_chunks:
        raise ValueError(
            f"paired omics split has {len(sample_ids)} samples, which is smaller than batch_size {batch_size}; "
            "no complete same-position batches can be formed."
        )

    eligible_positions = valid_positions
    selected_batch_refs = None
    if retrieval_size is not None:
        selected_batch_refs = _select_validation_batch_refs(
            eligible_positions=eligible_positions,
            sample_chunks=sample_chunks,
            retrieval_size=retrieval_size,
        )

    sample_batches_per_position = len(sample_chunks)
    num_batches = len(eligible_positions) * sample_batches_per_position
    num_pairs = num_batches * batch_size

    return PairedOmicsSplitMetadata(
        sample_ids=list(sample_ids),
        positions=eligible_positions,
        num_positions=len(valid_positions),
        eligible_position_count=len(eligible_positions),
        dropped_position_count=len(valid_positions) - len(eligible_positions),
        sample_batches_per_position=sample_batches_per_position,
        num_pairs=num_pairs,
        num_batches=num_batches,
        selected_batch_refs=selected_batch_refs,
    )


def build_paired_omics_split_metadata(
    pairs_json_path: str,
    wes_root: str,
    wgs_root: str,
    max_len: int,
    y_bins: int,
    val_ratio: float,
    val_retrieval_size: int,
    batch_size: int,
    sample_cache_root: Optional[str] = None,
) -> Dict[str, PairedOmicsSplitMetadata]:
    del y_bins

    sample_ids = load_overlap_sample_ids(pairs_json_path)
    train_ids, val_ids = split_paired_omics_sample_ids(sample_ids, val_ratio=val_ratio)

    train_metadata = _scan_split_metadata(
        sample_ids=train_ids,
        wes_root=wes_root,
        wgs_root=wgs_root,
        max_len=max_len,
        batch_size=batch_size,
        sample_cache_root=sample_cache_root,
    )
    val_metadata = _scan_split_metadata(
        sample_ids=val_ids,
        wes_root=wes_root,
        wgs_root=wgs_root,
        max_len=max_len,
        batch_size=batch_size,
        sample_cache_root=sample_cache_root,
        retrieval_size=val_retrieval_size,
    )
    return {"train": train_metadata, "val": val_metadata}


class PairedOmicsIterableDataset(IterableDataset):
    def __init__(
        self,
        sample_ids: Sequence[str],
        positions: Sequence[PositionEntry],
        batch_size: int,
        wes_root: str,
        wgs_root: str,
        max_len: int,
        y_bins: int,
        is_train: bool,
        seed: int = 0,
        shared_epoch=None,
        rank: int = 0,
        world_size: int = 1,
        selected_batch_refs: Optional[Sequence[PositionBatchRef]] = None,
        sample_cache_root: Optional[str] = None,
        sample_cache_max_open: int = PAIRED_OMICS_SAMPLE_CACHE_MAX_OPEN_PER_WORKER,
        resume_epoch: Optional[int] = None,
        start_batch: int = 0,
    ):
        super().__init__()
        self.sample_ids = list(sample_ids)
        self.positions = list(positions)
        self.batch_size = int(batch_size)
        self.wes_root = wes_root
        self.wgs_root = wgs_root
        self.max_len = max_len
        self.y_bins = y_bins
        self.is_train = is_train
        self.seed = seed
        self.shared_epoch = shared_epoch
        self.rank = rank
        self.world_size = world_size
        self.selected_batch_refs = list(selected_batch_refs) if selected_batch_refs is not None else None
        self.sample_cache_root = sample_cache_root
        self.sample_cache_max_open = max(1, int(sample_cache_max_open))
        self.resume_epoch = None if resume_epoch is None else int(resume_epoch)
        self.start_batch = max(0, int(start_batch))
        self._sample_cache_payloads: OrderedDict[str, PairedOmicsSampleCachePayload] = OrderedDict()
        self._raw_sample_rows: OrderedDict[str, Tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def _get_epoch(self) -> int:
        if self.shared_epoch is not None:
            return int(self.shared_epoch.get_value())
        return 0

    def _sample_chunks(self) -> List[Tuple[str, ...]]:
        sample_ids = list(self.sample_ids)
        if self.is_train:
            rng = random.Random(self.seed + self._get_epoch())
            rng.shuffle(sample_ids)
        return _chunk_sample_ids(sample_ids, batch_size=self.batch_size)

    def _rank_positions(self) -> List[PositionEntry]:
        positions = list(self.positions)
        if self.is_train:
            rng = random.Random(self.seed + self._get_epoch())
            rng.shuffle(positions)
        if self.world_size > 1:
            positions = positions[self.rank::self.world_size]
        return positions

    def _worker_positions(self, positions: Sequence[PositionEntry]) -> List[PositionEntry]:
        worker_info = get_worker_info()
        if worker_info is None:
            return list(positions)
        return list(positions[worker_info.id::worker_info.num_workers])

    def _worker_batch_refs(self, batch_refs: Sequence[PositionBatchRef]) -> List[PositionBatchRef]:
        worker_info = get_worker_info()
        if worker_info is None:
            return list(batch_refs)
        return list(batch_refs[worker_info.id::worker_info.num_workers])

    def _get_sample_cache_payload(self, sample_id: str) -> PairedOmicsSampleCachePayload:
        payload = self._sample_cache_payloads.pop(sample_id, None)
        if payload is None:
            if not self.sample_cache_root:
                raise FileNotFoundError(f"sample_cache_root is required to load paired_omics sample cache for {sample_id}.")
            payload = _load_paired_omics_sample_cache_payload(sample_id, self.sample_cache_root)
        self._sample_cache_payloads[sample_id] = payload
        while len(self._sample_cache_payloads) > self.sample_cache_max_open:
            _, evicted_payload = self._sample_cache_payloads.popitem(last=False)
            _close_paired_omics_sample_cache_payload(evicted_payload)
        return payload

    def _get_raw_sample_rows(self, sample_id: str) -> Tuple[np.ndarray, np.ndarray]:
        rows = self._raw_sample_rows.pop(sample_id, None)
        if rows is None:
            rows = _load_sample_arrays(sample_id, self.wes_root, self.wgs_root)
        self._raw_sample_rows[sample_id] = rows
        while len(self._raw_sample_rows) > self.sample_cache_max_open:
            self._raw_sample_rows.popitem(last=False)
        return rows

    def _load_chunk_rows(
        self,
        sample_chunk: Sequence[str],
        row_index: int,
        expected_position_key: Tuple[str, int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        wes_tensors: List[torch.Tensor] = []
        wgs_tensors: List[torch.Tensor] = []

        for sample_id in sample_chunk:
            if self.sample_cache_root:
                payload = self._get_sample_cache_payload(sample_id)
                position_key = (
                    str(payload.header.chroms[row_index]),
                    int(payload.header.starts[row_index]),
                    int(payload.header.ends[row_index]),
                )
                wes_start = int(payload.wes_offsets[row_index])
                wes_end = int(payload.wes_offsets[row_index + 1])
                wgs_start = int(payload.wgs_offsets[row_index])
                wgs_end = int(payload.wgs_offsets[row_index + 1])
                wes_depth = np.asarray(payload.wes_values[wes_start:wes_end], dtype=np.float32)
                wgs_depth = np.asarray(payload.wgs_values[wgs_start:wgs_end], dtype=np.float32)
            else:
                wes_rows, wgs_rows = self._get_raw_sample_rows(sample_id)
                wes_row = wes_rows[row_index]
                wgs_row = wgs_rows[row_index]
                position_key, wes_depth, wgs_depth = _validate_row(sample_id, row_index, wes_row, wgs_row)
            if position_key != expected_position_key:
                raise AssertionError(
                    f"Expected position {expected_position_key} at row {row_index} for sample {sample_id}, got {position_key}."
                )
            if wes_depth.size > self.max_len or wgs_depth.size > self.max_len:
                raise AssertionError(
                    f"Position {expected_position_key} unexpectedly exceeds max_len {self.max_len} "
                    f"for sample {sample_id}: WES={wes_depth.size}, WGS={wgs_depth.size}."
                )
            wes_tensors.append(torch.from_numpy(pack_omics_region(wes_depth, max_len=self.max_len, y_bins=self.y_bins)))
            wgs_tensors.append(torch.from_numpy(pack_omics_region(wgs_depth, max_len=self.max_len, y_bins=self.y_bins)))

        return torch.stack(wes_tensors, dim=0), torch.stack(wgs_tensors, dim=0)

    def __iter__(self):
        try:
            resume_batch = self.start_batch if self.resume_epoch == self._get_epoch() else 0
            if self.selected_batch_refs is not None:
                batch_refs = self._worker_batch_refs(self.selected_batch_refs)
                if resume_batch:
                    batch_refs = batch_refs[resume_batch:]
                for batch_ref in batch_refs:
                    yield self._load_chunk_rows(
                        sample_chunk=batch_ref.sample_ids,
                        row_index=batch_ref.row_index,
                        expected_position_key=batch_ref.position_key,
                    )
                return

            positions = self._worker_positions(self._rank_positions())
            sample_chunks = self._sample_chunks()
            if resume_batch and positions:
                start_chunk_index, start_position_index = divmod(resume_batch, len(positions))
                sample_chunks = sample_chunks[start_chunk_index:]
            else:
                start_position_index = 0

            for chunk_index, sample_chunk in enumerate(sample_chunks):
                chunk_positions = positions[start_position_index:] if chunk_index == 0 else positions
                for position in chunk_positions:
                    yield self._load_chunk_rows(
                        sample_chunk=sample_chunk,
                        row_index=position.row_index,
                        expected_position_key=position.key,
                    )
        finally:
            for payload in self._sample_cache_payloads.values():
                _close_paired_omics_sample_cache_payload(payload)
            self._sample_cache_payloads.clear()


def create_paired_omics_dataloader(
    args,
    shared_epoch,
    metadata: PairedOmicsSplitMetadata,
    is_train: bool,
):
    dataset = PairedOmicsIterableDataset(
        sample_ids=metadata.sample_ids,
        positions=metadata.positions,
        batch_size=args.batch_size,
        wes_root=args.paired_omics_wes_root,
        wgs_root=args.paired_omics_wgs_root,
        max_len=args.paired_omics_max_len,
        y_bins=args.paired_omics_y_bins,
        is_train=is_train,
        seed=args.seed,
        shared_epoch=shared_epoch,
        rank=args.rank,
        world_size=args.world_size if is_train else 1,
        selected_batch_refs=metadata.selected_batch_refs if not is_train else None,
        sample_cache_root=getattr(args, "_paired_omics_sample_cache_root", None),
        resume_epoch=getattr(args, "_paired_omics_resume_epoch", None) if is_train else None,
        start_batch=getattr(args, "_paired_omics_start_batch", 0) if is_train else 0,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    if is_train:
        rank_position_count = len(dataset._rank_positions())
        num_batches = rank_position_count * metadata.sample_batches_per_position
        num_samples = metadata.num_pairs
    else:
        if metadata.selected_batch_refs is not None:
            num_batches = len(metadata.selected_batch_refs)
            num_samples = num_batches * args.batch_size
        else:
            num_batches = metadata.num_batches
            num_samples = metadata.num_pairs

    logging.info(
        "paired_omics %s split: sample_ids=%d legal_positions=%d eligible_positions=%d "
        "dropped_positions=%d effective_pairs=%d effective_batches=%d",
        "train" if is_train else "val",
        len(metadata.sample_ids),
        metadata.num_positions,
        metadata.eligible_position_count,
        metadata.dropped_position_count,
        num_samples,
        num_batches,
    )

    dataloader.num_samples = num_samples
    dataloader.num_batches = num_batches
    dataloader.resume_batch_offset = getattr(args, "_paired_omics_start_batch", 0) if is_train else 0
    return dataloader
