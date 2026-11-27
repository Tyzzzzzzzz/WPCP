"""A6: fixed 20/5 HGSVC3 validation split and the script that builds it."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from repo_utils import REPO_ROOT

CONFIGS = REPO_ROOT / "configs"
SCRIPT = REPO_ROOT / "scripts" / "preprocess" / "hgsvc3" / "make_validation_split.sh"


def read_list(path: Path):
    return [l.split("#", 1)[0].strip() for l in path.read_text().splitlines() if l.split("#", 1)[0].strip()]


def training_donors():
    manifest = pd.read_csv(CONFIGS / "hgsvc3_grch38_exome_crams.tsv", sep="\t", comment="#")
    return list(manifest.loc[manifest.split == "finetune", "sample"]), list(manifest.loc[manifest.split == "test", "sample"])


def test_1_config_files():
    train, val = read_list(CONFIGS / "hgsvc3_train20_samples.txt"), read_list(CONFIGS / "hgsvc3_val5_samples.txt")
    finetune, test = training_donors()
    assert len(train) == 20 and len(val) == 5 and len(finetune) == 25
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(finetune)
    assert not (set(train) | set(val)) & set(test)
    assert val == ["HG00268", "NA18534", "HG02554", "HG03452", "NA19347"]
    for family in ({"HG00731", "HG00732"}, {"NA19238", "NA19239", "NA19240"}):
        assert family <= set(train)  # families are not split and stay in training
    # the pedigree file is the one recorded
    source = dict(l.split("=", 1) for l in (CONFIGS / "20130606_g1k.ped.source.txt").read_text().splitlines() if "=" in l)
    assert hashlib.sha256((CONFIGS / "20130606_g1k.ped").read_bytes()).hexdigest() == source["sha256"]


def test_1b_no_close_relatives_in_training():
    ped = pd.read_csv(CONFIGS / "20130606_g1k.ped", sep="\t", dtype=str)
    rows = ped.set_index("Individual ID")
    train = set(read_list(CONFIGS / "hgsvc3_train20_samples.txt"))
    for donor in read_list(CONFIGS / "hgsvc3_val5_samples.txt"):
        row = rows.loc[donor]
        relatives = {row["Paternal ID"], row["Maternal ID"]}
        relatives |= set(ped.loc[(ped["Paternal ID"] == donor) | (ped["Maternal ID"] == donor), "Individual ID"])
        for col in ("Siblings", "Second Order"):
            relatives |= {x.strip() for x in str(row[col]).replace(";", ",").split(",")}
        assert not (relatives - {"0", "", "nan"}) & train, donor


def _synthetic(tmp_path: Path):
    finetune, test = training_donors()
    data = tmp_path / "wpcp_data"
    raw = data / "finetune" / "hgsvc3_grch38" / "raw_labeled_npy"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for k, donor in enumerate(finetune):
        rows = np.empty((6, 6), dtype=object)
        labels = ["<DEL>", "<DUP>", "<NO-CALL>", "<NO-CALL>", "<DEL>", "<DUP>" if k % 2 else "<NO-CALL>"]
        for i, lab in enumerate(labels):
            rows[i] = [donor, "chr1", 100 * i, 100 * i + 50, rng.integers(1, 99, size=50).astype(float), lab]
        np.save(raw / f"{donor}_labeled_data.npy", rows)
    ref = data / "reference" / "hgsvc3"
    ref.mkdir(parents=True)
    (ref / "split_finetune_samples.txt").write_text("\n".join(finetune) + "\n")
    (ref / "split_test_samples.txt").write_text("\n".join(test) + "\n")
    return data


def test_2_script_builds_folders_and_counts(tmp_path):
    data = _synthetic(tmp_path)
    env = dict(os.environ, WPCP_DATA_ROOT=str(data), PYTHON=sys.executable)
    res = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    train_dir = data / "finetune" / "hgsvc3_grch38_train20" / "raw_labeled_npy"
    val_dir = data / "val" / "hgsvc3_grch38_val5" / "raw_labeled_npy"
    names = lambda d: sorted(p.name.replace("_labeled_data.npy", "") for p in d.glob("*_labeled_data.npy"))
    assert names(train_dir) == sorted(read_list(CONFIGS / "hgsvc3_train20_samples.txt"))
    assert names(val_dir) == sorted(read_list(CONFIGS / "hgsvc3_val5_samples.txt"))
    assert all((val_dir / f"{s}_labeled_data.npy").is_symlink() for s in names(val_dir))
    counts = pd.read_csv(data / "val" / "hgsvc3_grch38_val5" / "split_label_counts.csv")
    total_val = counts[(counts.side == "val5") & (counts["sample"] == "TOTAL")].iloc[0]
    assert total_val.n_del == 10 and total_val.n_rows == 30
    assert "WARNING: validation DUP" in res.stdout  # tiny synthetic data: fewer than 150 DUP
    # rebuilding needs FORCE=1
    assert subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True).returncode != 0
    assert subprocess.run(["bash", str(SCRIPT)], env=dict(env, FORCE="1"), capture_output=True, text=True).returncode == 0


def test_2b_script_stops_on_test_donor(tmp_path):
    data = _synthetic(tmp_path)
    bad_val = tmp_path / "bad_val.txt"
    bad_val.write_text("\n".join(read_list(CONFIGS / "hgsvc3_val5_samples.txt")[:4] + ["HG00513"]) + "\n")  # HG00513 is a test donor
    env = dict(os.environ, WPCP_DATA_ROOT=str(data), PYTHON=sys.executable, VAL_LIST=str(bad_val))
    res = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    assert res.returncode != 0
    assert "HG00513" in res.stderr and "test list" in res.stderr
    assert not (data / "val").exists()
