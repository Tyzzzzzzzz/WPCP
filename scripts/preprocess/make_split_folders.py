#!/usr/bin/env python3
"""Build a folder that holds only the listed donors' ``<sample>_labeled_data.npy`` files.

Every pipeline step works on folders of raw arrays, so a donor list (train/test split, validation
split) is applied by building such a folder. Files are symlinked (default) or copied, and a
``split_manifest.txt`` records the source folder, the sample list and its sha256, the mode and the date.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Sequence

MANIFEST_NAME = "split_manifest.txt"


def read_sample_list(path: Path) -> List[str]:
    samples: List[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        item = line.split("#", 1)[0].strip()
        if item:
            samples.append(item)
    if len(samples) != len(set(samples)):
        raise SystemExit(f"Duplicate sample IDs in {path}")
    return samples


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_split_folder(raw_dir: Path, samples_file: Path, out_dir: Path, mode: str = "symlink", force: bool = False) -> List[Path]:
    raw_dir = Path(raw_dir).resolve()
    out_dir = Path(out_dir)
    samples = read_sample_list(samples_file)
    if not samples:
        raise SystemExit(f"No samples listed in {samples_file}")

    sources = {s: raw_dir / f"{s}_labeled_data.npy" for s in samples}
    missing = [s for s, p in sources.items() if not p.is_file()]
    if missing:
        raise SystemExit(f"Missing arrays in {raw_dir} for: {', '.join(missing)}")

    if out_dir.exists():
        existing = [p for p in out_dir.iterdir() if p.name != MANIFEST_NAME]
        if existing and not force:
            raise SystemExit(f"{out_dir} already contains {len(existing)} file(s); use --force to replace them")
        for path in existing:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for sample, src in sources.items():
        dst = out_dir / src.name
        if mode == "symlink":
            os.symlink(src, dst)
        elif mode == "copy":
            shutil.copy2(src, dst)
        else:
            raise SystemExit(f"Unknown mode: {mode}")
        written.append(dst)

    (out_dir / MANIFEST_NAME).write_text(
        "\n".join([
            f"source_dir={raw_dir}",
            f"samples_file={Path(samples_file).resolve()}",
            f"samples_sha256={sha256_file(samples_file)}",
            f"n_samples={len(samples)}",
            f"mode={mode}",
            f"date={datetime.datetime.now().isoformat(timespec='seconds')}",
        ]) + "\n",
        encoding="utf-8",
    )
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw_dir", type=Path, required=True, help="Folder of <sample>_labeled_data.npy.")
    parser.add_argument("--samples", type=Path, required=True, help="Sample list, one ID per line ('#' comments allowed).")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    parser.add_argument("--force", action="store_true", help="Replace the files of an existing, non-empty out_dir.")
    args = parser.parse_args(argv)
    written = build_split_folder(args.raw_dir, args.samples, args.out_dir, args.mode, args.force)
    print(f"{args.mode}: {len(written)} arrays -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
