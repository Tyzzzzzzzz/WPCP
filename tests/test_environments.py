"""A0: pinned environments, pin parser, explicit weights_only, checkpoint loading."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from repo_utils import REPO_ROOT, check_env_module


def test_environment_yml_is_fully_pinned():
    ce = check_env_module()
    parsed = ce.parse_env_file(REPO_ROOT / "environment.yml")
    assert parsed["name"] == "wpcp"
    assert parsed["conda"] == ["python=3.10", "pip"]
    assert parsed["pip"], "no pip section found"
    for spec in parsed["pip"]:
        pin = ce.parse_pip_spec(spec)
        assert pin["kind"] == "exact", f"pip entry not pinned with ==: {spec}"
    names = {ce.parse_pip_spec(s)["name"] for s in parsed["pip"]}
    for required in ("torch", "numpy", "pandas", "pytest", "einops"):
        assert required in names


def test_pin_parser_on_synthetic_yaml(tmp_path: Path):
    ce = check_env_module()
    text = """# comment line
name: demo   # trailing comment
channels:
  - conda-forge
  - bioconda
dependencies:
  - python=3.10
  - sambamba=0.6.6=2      # version and build
  - samtools=1.21
  - numpy<2
  - pandas>=1.5,<2
  - wget
  - pip
  - pip:
      - torch==2.5.1
      - transformers[sentencepiece]==4.46.3
      - webdataset>=0.2.5,<=0.2.86
"""
    path = tmp_path / "env.yml"
    path.write_text(text)
    pins = ce.expected_pins(path)
    conda = {p["name"]: p for p in pins["conda"]}
    pip = {p["name"]: p for p in pins["pip"]}
    assert ce.parse_env_file(path)["channels"] == ["conda-forge", "bioconda"]

    assert conda["python"]["kind"] == "conda_eq" and conda["python"]["version"] == "3.10"
    assert conda["sambamba"]["version"] == "0.6.6" and conda["sambamba"]["build"] == "2"
    assert conda["samtools"]["version"] == "1.21" and conda["samtools"]["build"] is None
    assert conda["numpy"]["kind"] == "range" and conda["numpy"]["constraints"] == [("<", "2")]
    assert conda["pandas"]["constraints"] == [(">=", "1.5"), ("<", "2")]
    assert conda["wget"]["kind"] == "any" and conda["pip"]["kind"] == "any"
    assert set(pip) == {"torch", "transformers", "webdataset"}
    assert pip["torch"]["kind"] == "exact" and pip["torch"]["version"] == "2.5.1"
    assert pip["transformers"]["version"] == "4.46.3" and pip["transformers"]["extras"] == "[sentencepiece]"
    assert pip["webdataset"]["kind"] == "range"

    vm = ce.version_matches
    assert vm(conda["python"], "3.10.22") and not vm(conda["python"], "3.11.0") and not vm(conda["python"], "3.1.0")
    assert vm(conda["sambamba"], "0.6.6", "2") and not vm(conda["sambamba"], "0.6.6", "3")
    assert not vm(conda["sambamba"], "0.6.7", "2")
    assert vm(conda["numpy"], "1.26.4") and not vm(conda["numpy"], "2.0.0")
    assert vm(pip["torch"], "2.5.1") and vm(pip["torch"], "2.5.1+cu118") and not vm(pip["torch"], "2.5.0")
    assert vm(pip["webdataset"], "0.2.86") and not vm(pip["webdataset"], "0.2.87")
    assert not vm(pip["torch"], None)


def _calls_without_weights_only(text: str):
    bad = []
    for match in re.finditer(r"torch\.load\(", text):
        depth, idx = 1, match.end()
        while idx < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[idx], 0)
            idx += 1
        call = text[match.start():idx]
        if "weights_only=" not in call:
            bad.append((text.count("\n", 0, match.start()) + 1, call.splitlines()[0]))
    return bad


def test_no_bare_torch_load():
    offenders = []
    for folder in ("src", "scripts"):
        for path in sorted((REPO_ROOT / folder).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel.startswith("src/pretraining/clip/") or rel.startswith("third_party/"):
                continue
            for line, call in _calls_without_weights_only(path.read_text(encoding="utf-8")):
                offenders.append(f"{rel}:{line}: {call}")
    assert not offenders, "torch.load without weights_only=:\n" + "\n".join(offenders)


def test_all_checkpoints_load_on_cpu():
    pytest.importorskip("torch")
    ce = check_env_module()
    mods = ce.load_repo_modules()
    results = ce.check_checkpoints(mods)
    names = [r["name"] for r in results]
    assert any("clip_pretrain/epoch3.pt" in n for n in names)
    assert any(n.startswith("checkpoint wpcp/") for n in names)
    assert any(n.startswith("checkpoint ecole/") for n in names)
    failed = [f"{r['name']}: {r['detail'] or r['found']}" for r in results if not r["ok"]]
    assert not failed, "\n".join(failed)
