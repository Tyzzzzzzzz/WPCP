"""ExomeDepth and CNVkit wrappers: test-sample lists without Python, from a folder or a symlink to it."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from repo_utils import REPO_ROOT

WRAPPERS = REPO_ROOT / "scripts" / "baselines"
DONORS = ["NA19240", "HG00513", "HG00732"]


def _stub(bin_dir: Path, name: str, body: str):
    bin_dir.mkdir(parents=True, exist_ok=True)
    path = bin_dir / name
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)


def _setup(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for d in DONORS:
        np.save(raw / f"{d}_labeled_data.npy", np.zeros(1))
    (tmp_path / "raw_link").symlink_to(raw, target_is_directory=True)
    bams = tmp_path / "bam"
    bams.mkdir()
    for s in DONORS + ["REF1"]:
        (bams / f"{s}.exome.bam").write_text("BAM")
        (bams / f"{s}.exome.bam.bai").write_text("BAI")
    (tmp_path / "panel.txt").write_text("REF1\n")
    (tmp_path / "targets.bed").write_text("chr1\t100\t200\n")
    bin_dir = tmp_path / "bin"
    _stub(bin_dir, "python", "exit 127\n")  # the wrappers must not need Python here
    _stub(bin_dir, "Rscript", f'printf "%s\\n" "$@" > "{tmp_path}/rscript_args.txt"\n')
    _stub(bin_dir, "samtools", 'printf "@SQ\\tSN:chr1\\tLN:1000\\n"\n')
    env = {k: v for k, v in os.environ.items() if k != "TEST_SAMPLES"}
    env.update(PATH=f"{bin_dir}:{os.environ['PATH']}", WPCP_DATA_ROOT=str(tmp_path / "data"), WPCP_OUTPUT_ROOT=str(tmp_path / "out"),
               BASELINE_BAM_DIR=str(bams), BASELINE_REFERENCE_SAMPLES=str(tmp_path / "panel.txt"),
               TARGET_BED=str(tmp_path / "targets.bed"), BENCHMARK="chaisson")
    return env


@pytest.mark.parametrize("raw_name", ["raw", "raw_link"])
def test_1_exomedepth_test_list_without_python(tmp_path, raw_name):
    env = _setup(tmp_path)
    result_dir = tmp_path / f"res_{raw_name}"
    res = subprocess.run(["bash", str(WRAPPERS / "run_exomedepth.sh")],
                         env=dict(env, RAW_DATA_DIR=str(tmp_path / raw_name), RESULT_DIR=str(result_dir)),
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    listed = (result_dir / "sample_lists" / "test_samples.txt").read_text().splitlines()
    assert listed == sorted(DONORS)
    args = (tmp_path / "rscript_args.txt").read_text().splitlines()
    assert args[args.index("--test_samples") + 1] == str(result_dir / "sample_lists" / "test_samples.txt")


def test_2_exomedepth_empty_folder_error(tmp_path):
    env = _setup(tmp_path)
    (tmp_path / "empty").mkdir()
    res = subprocess.run(["bash", str(WRAPPERS / "run_exomedepth.sh")],
                         env=dict(env, RAW_DATA_DIR=str(tmp_path / "empty"), RESULT_DIR=str(tmp_path / "r")), capture_output=True, text=True)
    assert res.returncode == 1 and "No *_labeled_data.npy files found under" in res.stderr


def _bash_major() -> int:
    out = subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True).stdout.strip()
    return int(out or 0)


@pytest.mark.skipif(_bash_major() < 4, reason="run_cnvkit.sh uses mapfile, which needs bash >= 4 (macOS /bin/bash is 3.2)")
def test_3_cnvkit_test_list_without_python(tmp_path):
    env = _setup(tmp_path)
    result_dir = tmp_path / "res_cnvkit"
    res = subprocess.run(["bash", str(WRAPPERS / "run_cnvkit.sh")],
                         env=dict(env, RAW_DATA_DIR=str(tmp_path / "raw_link"), RESULT_DIR=str(result_dir), DRY_RUN="1"),
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert (result_dir / "sample_lists" / "test_samples.txt").read_text().splitlines() == sorted(DONORS)
