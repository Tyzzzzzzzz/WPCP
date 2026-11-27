#!/usr/bin/env python3
"""Check that a conda environment matches the repo's pinned environment file.

Usage (see docs/environments.md):

    conda run -n wpcp         python  scripts/env/check_env.py --env wpcp --require_gpu
    conda run -n hgsvc3_build python3 scripts/env/check_env.py --env hgsvc3_build
    conda run -n cnvkit       python  scripts/env/check_env.py --env cnvkit
    conda run -n exomedepth   python3 scripts/env/check_env.py --env exomedepth

Expected versions are read from the environment files themselves (one source of truth):
- pip ``==`` pins must match ``importlib.metadata.version`` (a local label such as ``+cu118`` is ignored);
- conda ``name=version`` and ``name=version=build`` pins are checked against ``$CONDA_PREFIX/conda-meta``
  with conda's meaning of ``=`` (``python=3.10`` accepts 3.10.x; the build string must be equal);
- range specs such as ``numpy<2`` are checked as ranges.

Only the standard library is used outside the ``wpcp`` checks, so the script runs with any Python >= 3.8.
Writes a JSON report (default ``env_report_<env>.json`` in the current folder), prints a short table,
and exits with code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]

ENV_FILES = {
    "wpcp": "environment.yml",
    "hgsvc3_build": "envs/hgsvc3_build_env.yml",
    "cnvkit": "envs/cnvkit_env.yml",
    "exomedepth": "envs/exomedepth_env.yml",
}

# Module names that exist in more than one source folder (src/wpcp and src/baselines/ecole).
# They are removed from sys.modules before and after each isolated import so that the WPCP and
# ECOLE code never pick up each other's performer_pytorch / reversible / local_attention.
COLLIDING_MODULES = (
    "performer_pytorch",
    "reversible",
    "local_attention",
    "predict",
    "evaluate",
    "train",
    "model",
    "features",
    "ecole_epoch_common",
    "ecole_inputs",
)


# -----------------------------------------------------------------------------
# Minimal environment-file parser (standard library only)
# -----------------------------------------------------------------------------
def _strip_comment(line: str) -> str:
    for idx, char in enumerate(line):
        if char == "#" and (idx == 0 or line[idx - 1] in " \t"):
            return line[:idx]
    return line


def parse_env_yaml(text: str) -> Dict[str, object]:
    """Parse the subset of YAML used by conda environment files.

    Returns ``{"name": str|None, "channels": [...], "conda": [specs], "pip": [specs]}``.
    """
    name: Optional[str] = None
    channels: List[str] = []
    conda: List[str] = []
    pip: List[str] = []
    section: Optional[str] = None
    in_pip = False
    pip_indent = -1

    for raw in text.splitlines():
        line = _strip_comment(raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if indent == 0 and not stripped.startswith("-"):
            in_pip = False
            key, _, value = stripped.partition(":")
            key = key.strip()
            value = value.strip().strip("'\"")
            if key == "name":
                name = value
                section = None
            elif key in ("channels", "dependencies"):
                section = key
            else:
                section = None
            continue

        if not stripped.startswith("-"):
            continue
        item = stripped[1:].strip().strip("'\"")
        if not item:
            continue

        if section == "channels":
            channels.append(item)
            continue
        if section != "dependencies":
            continue

        if in_pip and indent > pip_indent:
            pip.append(item)
            continue
        in_pip = False
        if item.replace(" ", "") == "pip:":
            in_pip = True
            pip_indent = indent
            continue
        conda.append(item)

    return {"name": name, "channels": channels, "conda": conda, "pip": pip}


def parse_env_file(path: Path) -> Dict[str, object]:
    return parse_env_yaml(Path(path).read_text(encoding="utf-8"))


_CONSTRAINT_RE = re.compile(r"(==|!=|>=|<=|~=|<|>)\s*([^,\s]+)")


def _parse_constraints(rest: str) -> List[Tuple[str, str]]:
    constraints = _CONSTRAINT_RE.findall(rest)
    if not constraints:
        raise ValueError(f"Could not parse version constraint: {rest!r}")
    return constraints


def parse_conda_spec(spec: str) -> Dict[str, object]:
    """``name`` | ``name=ver`` | ``name=ver=build`` | ``name==ver`` | ``name<2`` | ``name>=1,<2``."""
    compact = spec.replace(" ", "")
    match = re.match(r"^([A-Za-z0-9_.\-]+)(.*)$", compact)
    if not match:
        raise ValueError(f"Bad conda spec: {spec!r}")
    name, rest = match.groups()
    out: Dict[str, object] = {"name": name, "spec": spec, "source": "conda", "version": None, "build": None, "constraints": []}
    if not rest:
        out["kind"] = "any"
    elif rest.startswith("==") and not re.search(r"[<>!~,]", rest):
        version, _, build = rest[2:].partition("=")
        out.update(kind="exact", version=version, build=build or None)
    elif rest.startswith("=") and not re.search(r"[<>!~,]", rest):
        version, _, build = rest[1:].partition("=")
        out.update(kind="conda_eq", version=version, build=build or None)
    else:
        out.update(kind="range", constraints=_parse_constraints(rest))
    return out


def parse_pip_spec(spec: str) -> Dict[str, object]:
    """``name==ver`` | ``name[extra]==ver`` | ``name>=a,<=b`` | ``name``."""
    compact = spec.replace(" ", "")
    match = re.match(r"^([A-Za-z0-9_.\-]+)(\[[^\]]*\])?(.*)$", compact)
    if not match:
        raise ValueError(f"Bad pip spec: {spec!r}")
    name, extras, rest = match.groups()
    out: Dict[str, object] = {"name": name, "extras": extras or "", "spec": spec, "source": "pip", "version": None, "build": None, "constraints": []}
    if not rest:
        out["kind"] = "any"
    elif rest.startswith("==") and "," not in rest:
        out.update(kind="exact", version=rest[2:])
    else:
        out.update(kind="range", constraints=_parse_constraints(rest))
    return out


def expected_pins(env_file: Path) -> Dict[str, List[Dict[str, object]]]:
    parsed = parse_env_file(env_file)
    return {
        "conda": [parse_conda_spec(s) for s in parsed["conda"]],  # type: ignore[union-attr]
        "pip": [parse_pip_spec(s) for s in parsed["pip"]],  # type: ignore[union-attr]
    }


# -----------------------------------------------------------------------------
# Version comparison
# -----------------------------------------------------------------------------
def _vtuple(version: str) -> Tuple[int, ...]:
    parts = []
    for piece in re.split(r"[.\-_]", version.split("+")[0]):
        num = re.match(r"\d+", piece)
        if not num:
            break
        parts.append(int(num.group(0)))
    return tuple(parts)


def _cmp(a: str, b: str) -> int:
    ta, tb = _vtuple(a), _vtuple(b)
    width = max(len(ta), len(tb))
    ta = ta + (0,) * (width - len(ta))
    tb = tb + (0,) * (width - len(tb))
    return (ta > tb) - (ta < tb)


def _satisfies(found: str, op: str, wanted: str) -> bool:
    c = _cmp(found, wanted)
    return {
        "==": c == 0,
        "!=": c != 0,
        ">=": c >= 0,
        "<=": c <= 0,
        ">": c > 0,
        "<": c < 0,
        "~=": c >= 0 and _vtuple(found)[: max(1, len(_vtuple(wanted)) - 1)] == _vtuple(wanted)[: max(1, len(_vtuple(wanted)) - 1)],
    }[op]


def version_matches(pin: Dict[str, object], found_version: Optional[str], found_build: Optional[str] = None) -> bool:
    if found_version is None:
        return False
    kind = pin["kind"]
    if kind == "any":
        ok = True
    elif kind == "exact":
        ok = found_version.split("+")[0] == str(pin["version"]).split("+")[0]
    elif kind == "conda_eq":
        wanted = str(pin["version"]).rstrip("*").rstrip(".").split(".")
        ok = found_version.split(".")[: len(wanted)] == wanted
    elif kind == "range":
        ok = all(_satisfies(found_version, op, ver) for op, ver in pin["constraints"])  # type: ignore[union-attr]
    else:
        raise ValueError(f"Unknown pin kind: {kind}")
    if ok and pin.get("build"):
        ok = found_build == pin["build"]
    return ok


def describe_pin(pin: Dict[str, object]) -> str:
    kind = pin["kind"]
    if kind == "any":
        return "any"
    if kind == "range":
        return ",".join(op + ver for op, ver in pin["constraints"])  # type: ignore[union-attr]
    text = ("==" if kind == "exact" else "=") + str(pin["version"])
    if pin.get("build"):
        text += "=" + str(pin["build"])
    return text


# -----------------------------------------------------------------------------
# Check bookkeeping
# -----------------------------------------------------------------------------
class Report:
    def __init__(self, env: str):
        self.env = env
        self.checks: List[Dict[str, object]] = []
        self.info: Dict[str, object] = {}

    def add(self, name: str, ok: bool, expected: object = "", found: object = "", detail: str = "") -> bool:
        self.checks.append({"name": name, "ok": bool(ok), "expected": expected, "found": found, "detail": detail})
        return bool(ok)

    @property
    def ok(self) -> bool:
        return all(c["ok"] for c in self.checks)

    def print_table(self) -> None:
        width = max([len(str(c["name"])) for c in self.checks] + [5])
        print(f"\nEnvironment check: {self.env}")
        print(f"{'check'.ljust(width)}  ok    expected                  found")
        print("-" * (width + 60))
        for c in self.checks:
            flag = "OK  " if c["ok"] else "FAIL"
            print(f"{str(c['name']).ljust(width)}  {flag}  {str(c['expected'])[:24].ljust(24)}  {str(c['found'])[:60]}")
            if not c["ok"] and c["detail"]:
                print(f"{' ' * width}        -> {c['detail'][:300]}")
        print("-" * (width + 60))
        print("ALL CHECKS PASSED" if self.ok else "SOME CHECKS FAILED")


def run_cmd(cmd: Sequence[str], timeout: int = 120) -> Tuple[int, str]:
    """Run a command; return (exit code, stdout+stderr). Exit code 127 if the program is missing."""
    if shutil.which(cmd[0]) is None:
        return 127, f"{cmd[0]}: command not found"
    try:
        proc = subprocess.run(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    return proc.returncode, proc.stdout.decode("utf-8", errors="replace")


def conda_prefix() -> Optional[Path]:
    for candidate in (os.environ.get("CONDA_PREFIX"), sys.prefix):
        if candidate and (Path(candidate) / "conda-meta").is_dir():
            return Path(candidate)
    return None


def read_conda_meta(prefix: Path) -> Dict[str, Tuple[str, str]]:
    packages: Dict[str, Tuple[str, str]] = {}
    for meta in (prefix / "conda-meta").glob("*.json"):
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "name" in data and "version" in data:
            packages[str(data["name"])] = (str(data["version"]), str(data.get("build", "")))
    return packages


def check_conda_pins(report: Report, pins: List[Dict[str, object]]) -> None:
    prefix = conda_prefix()
    if not report.add("conda prefix (conda-meta)", prefix is not None, "found", str(prefix) if prefix else "not found",
                      "run the script with `conda run -n <env> ...` so CONDA_PREFIX is set"):
        return
    report.info["conda_prefix"] = str(prefix)
    installed = read_conda_meta(prefix)  # type: ignore[arg-type]
    for pin in pins:
        name = str(pin["name"])
        found = installed.get(name)
        found_text = f"{found[0]}={found[1]}" if found else "not installed"
        report.add(f"conda {name}", version_matches(pin, found[0] if found else None, found[1] if found else None),
                   describe_pin(pin), found_text)


def pip_version(name: str) -> Optional[str]:
    from importlib import metadata  # Python >= 3.8

    for candidate in (name, name.lower(), name.replace("_", "-"), name.replace("-", "_")):
        try:
            return metadata.version(candidate)
        except metadata.PackageNotFoundError:
            continue
    return None


def check_python(report: Report, conda_pins: List[Dict[str, object]]) -> None:
    found = platform.python_version()
    report.info["python"] = found
    for pin in conda_pins:
        if pin["name"] == "python":
            report.add("python version", version_matches(pin, found), describe_pin(pin), found)
            return


def check_range(report: Report, label: str, package: str, spec: str) -> None:
    found = pip_version(package)
    pin = parse_pip_spec(package + spec)
    report.add(label, version_matches(pin, found), spec, found or "not installed")


# -----------------------------------------------------------------------------
# Isolated imports of repo modules (WPCP and ECOLE share module names)
# -----------------------------------------------------------------------------
def import_isolated(src_dir: Path, names: Sequence[str]) -> List[object]:
    saved_path = list(sys.path)
    for mod in COLLIDING_MODULES:
        sys.modules.pop(mod, None)
    sys.path.insert(0, str(src_dir))
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        sys.path[:] = saved_path
        for mod in COLLIDING_MODULES:
            sys.modules.pop(mod, None)


# -----------------------------------------------------------------------------
# wpcp-specific checks (need torch)
# -----------------------------------------------------------------------------
def gpu_info() -> Dict[str, object]:
    import torch

    info: Dict[str, object] = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_capability": None,
        "driver": None,
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_capability"] = ".".join(str(x) for x in torch.cuda.get_device_capability(0))
    code, out = run_cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if code == 0 and out.strip():
        info["driver"] = out.strip().splitlines()[0].strip()
    return info


def load_repo_modules() -> Dict[str, object]:
    """Import the WPCP and ECOLE modules without letting their shared module names collide."""
    wpcp_model, wpcp_train, wpcp_predict = import_isolated(REPO_ROOT / "src" / "wpcp", ["model", "train", "predict"])
    (ecole_common,) = import_isolated(REPO_ROOT / "src" / "baselines" / "ecole", ["ecole_epoch_common"])
    return {"model": wpcp_model, "train": wpcp_train, "predict": wpcp_predict, "ecole": ecole_common}


def wpcp_random_batch(batch_size: int = 2, seq_len: int = 1000, y_bins: int = 30):
    import torch

    gen = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, y_bins, (batch_size, seq_len), generator=gen).float()
    tokens[1:, seq_len // 2 :] = -1.0  # second example padded
    meta = torch.tensor([[0.0, 0.0, 1_200_000.0 + 300 * i, 1_199_000.0 + 300 * i, float(1 + i)] for i in range(batch_size)])
    exon = torch.cat([tokens, meta], dim=1).unsqueeze(1)
    stats = torch.rand(batch_size, 4, generator=gen)
    return exon, stats


def ecole_random_batch(batch_size: int = 2):
    import torch

    gen = torch.Generator().manual_seed(0)
    exons = torch.full((batch_size, 1, 1005), -1.0)
    for i in range(batch_size):
        n = 1000 - 400 * i
        exons[i, 0, 1000 - n : 1000] = torch.randint(0, 300, (n,), generator=gen).float()
        exons[i, 0, 1000:] = torch.tensor([0.0, 0.0, 2_000_500.0 + i, 2_000_000.0 + i, float(1 + i)])
    return exons


def check_wpcp(report: Report, require_gpu: bool) -> None:
    import numpy as np
    import torch

    report.add("numpy < 2", _vtuple(np.__version__) < (2,), "<2", np.__version__)

    info = gpu_info()
    report.info.update(info)
    report.add("torch.version.cuda", True, "", info["torch_cuda"])
    report.add("cudnn", True, "", info["cudnn"])
    gpu_text = f"{info['gpu_name']} (sm {info['gpu_capability']}), driver {info['driver']}" if info["cuda_available"] else "no GPU"
    report.add("GPU", info["cuda_available"] or not require_gpu, "GPU required" if require_gpu else "optional", gpu_text)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    report.info["device_used"] = str(device)

    try:
        mods = load_repo_modules()
    except Exception as exc:  # noqa: BLE001
        report.add("import WPCP and ECOLE code", False, "imports", "failed", f"{type(exc).__name__}: {exc}")
        return
    report.add("import WPCP and ECOLE code", True, "imports", "ok")
    train, predict, ecole = mods["train"], mods["predict"], mods["ecole"]

    # Forward pass of each model on a random batch.
    try:
        model = mods["model"].CNVcaller(sequence_length=1000, patch_size=1, depth=3, embed_dim=192, num_class=3, include_extreme=True).to(device).eval()
        exon, stats = wpcp_random_batch()
        exon, stats = exon.to(device), stats.to(device)
        with torch.no_grad():
            out = model(exon, stats, model.build_attention_mask(exon))
        ok = tuple(out.shape) == (2, 3) and bool(torch.isfinite(out).all())
        report.add("WPCP forward pass", ok, "(2, 3) finite", f"{tuple(out.shape)} on {device}")
    except Exception as exc:  # noqa: BLE001
        report.add("WPCP forward pass", False, "(2, 3) finite", "error", f"{type(exc).__name__}: {exc}")

    try:
        mean, std = ecole.load_stats(REPO_ROOT / "src" / "baselines" / "ecole" / "ecole_stats.txt")
        model = ecole.CNVcaller().to(device).eval()
        batch, mask = ecole.prepare_model_batch(ecole_random_batch(), mean, std, device)
        with torch.no_grad():
            out = model(batch, mask)
        ok = tuple(out.shape) == (2, 3) and bool(torch.isfinite(out).all())
        report.add("ECOLE forward pass", ok, "(2, 3) finite", f"{tuple(out.shape)} on {device}")
    except Exception as exc:  # noqa: BLE001
        report.add("ECOLE forward pass", False, "(2, 3) finite", "error", f"{type(exc).__name__}: {exc}")

    for result in check_checkpoints(mods):
        report.add(**result)


def check_checkpoints(mods: Dict[str, object], checkpoint_root: Optional[Path] = None) -> List[Dict[str, object]]:
    """Load every checkpoint under checkpoints/ with the repo's own loaders (CPU)."""
    import contextlib
    import io

    import torch

    train, predict, ecole = mods["train"], mods["predict"], mods["ecole"]
    root = checkpoint_root or (REPO_ROOT / "checkpoints")
    results: List[Dict[str, object]] = []
    cpu = torch.device("cpu")
    paths = sorted(root.rglob("*.pt"))
    if not paths:
        return [{"name": "checkpoints found", "ok": False, "expected": ">0", "found": 0, "detail": str(root)}]

    for path in paths:
        rel = path.relative_to(root).as_posix()
        name = f"checkpoint {rel}"
        try:
            if rel.startswith("wpcp/"):
                obj = torch.load(path, map_location=cpu, weights_only=False)  # trusted: repo checkpoints or our own training outputs
                state = predict.extract_generic_state_dict(obj)
                include_extreme = any(k.startswith("extreme_to_embedding.") for k in state)
                with contextlib.redirect_stdout(io.StringIO()):
                    _, variant = predict.load_model_for_inference(
                        model_path=str(path), model_variant="auto", sequence_length=1000, patch_size=1,
                        depth=3, embed_dim=192, num_class=3, include_extreme=include_extreme, device=cpu,
                    )
                results.append({"name": name, "ok": True, "expected": "strict load", "found": f"ok ({variant}, stats={include_extreme})", "detail": ""})
            elif rel.startswith("ecole/"):
                ecole.build_model(path, cpu)  # strict load_state_dict
                results.append({"name": name, "ok": True, "expected": "strict load", "found": "ok", "detail": ""})
            elif rel.startswith("clip_pretrain/"):
                obj = torch.load(path, map_location=cpu, weights_only=False)  # trusted: repo checkpoints or our own training outputs
                _, stats = train.remap_clip_tower_to_cnvcaller(train.extract_clip_tower_state_dict(obj))
                model = mods["model"].CNVcaller(1000, 1, 3, 192, 3, include_extreme=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    info = train.initialize_from_clip(model, str(path))
                ok = stats["performer_layers"] > 0 and len(info["loaded"]) > 0 and not info["shape_mismatches"]
                results.append({"name": name, "ok": ok, "expected": "performer_layers>0",
                                "found": f"performer_layers={stats['performer_layers']}, loaded={len(info['loaded'])}", "detail": ""})
            else:
                results.append({"name": name, "ok": False, "expected": "known folder", "found": "unknown", "detail": "no loader for this folder"})
        except Exception as exc:  # noqa: BLE001
            results.append({"name": name, "ok": False, "expected": "loads", "found": "error", "detail": f"{type(exc).__name__}: {exc}"})
    return results


# -----------------------------------------------------------------------------
# Tool-based checks for the other environments (standard library only)
# -----------------------------------------------------------------------------
def _pin_by_name(pins: List[Dict[str, object]], name: str) -> Optional[Dict[str, object]]:
    for pin in pins:
        if pin["name"] == name:
            return pin
    return None


def check_tool_version(report: Report, label: str, cmd: Sequence[str], pattern: str, pin: Optional[Dict[str, object]],
                       fallback_cmd: Optional[Sequence[str]] = None) -> Optional[str]:
    code, out = run_cmd(cmd)
    match = re.search(pattern, out)
    if not match and fallback_cmd:
        code, out = run_cmd(fallback_cmd)
        match = re.search(pattern, out)
    found = match.group(1) if match else None
    expected = describe_pin(pin) if pin else "runs"
    ok = found is not None and (pin is None or version_matches({**pin, "build": None}, found))
    report.add(label, ok, expected, found or f"exit {code}", "" if ok else out.strip()[:300])
    return out


def check_hgsvc3_build(report: Report, pins: List[Dict[str, object]]) -> None:
    check_tool_version(report, "sambamba version", ["sambamba", "--version"], r"sambamba\s+v?(\d+\.\d+\.\d+)",
                       _pin_by_name(pins, "sambamba"), fallback_cmd=["sambamba"])
    out = check_tool_version(report, "samtools version", ["samtools", "--version"], r"samtools\s+(\d+\.\d+(?:\.\d+)?)",
                             _pin_by_name(pins, "samtools"))
    out = out or ""
    match = re.search(r"Using htslib\s+(\d+\.\d+(?:\.\d+)?)", out)
    pin = _pin_by_name(pins, "htslib")
    found = match.group(1) if match else None
    report.add("samtools htslib version", found is not None and (pin is None or version_matches({**pin, "build": None}, found)),
               describe_pin(pin) if pin else "", found or "not found")
    report.add("htslib libcurl=yes", "libcurl=yes" in out, "libcurl=yes", "yes" if "libcurl=yes" in out else "no")
    for tool in ("wget", "md5sum", "sha256sum"):
        code, _ = run_cmd([tool, "--version"])
        report.add(f"{tool} runs", code == 0, "exit 0", f"exit {code}")


def check_cnvkit(report: Report, pins: List[Dict[str, object]]) -> None:
    check_tool_version(report, "cnvkit.py version", ["cnvkit.py", "version"], r"(\d+\.\d+\.\d+)", _pin_by_name(pins, "cnvkit"))
    for package in ("numpy", "pandas"):
        pin = _pin_by_name(pins, package)
        if pin is not None and pin["kind"] == "range":
            found = pip_version(package)
            report.add(f"{package} range (python)", version_matches(pin, found), describe_pin(pin), found or "not installed")
    code, out = run_cmd(["Rscript", "-e", "suppressMessages(library(DNAcopy)); cat('ok')"])
    report.add("R library(DNAcopy)", code == 0 and out.strip().endswith("ok"), "loads", "ok" if code == 0 else f"exit {code}", out.strip()[-300:])


def check_exomedepth(report: Report, pins: List[Dict[str, object]]) -> None:
    pin = _pin_by_name(pins, "r-exomedepth")
    code, out = run_cmd(["Rscript", "-e", "cat(as.character(packageVersion('ExomeDepth')))"])
    found = out.strip().splitlines()[-1].strip() if code == 0 and out.strip() else None
    report.add("ExomeDepth version", found is not None and (pin is None or version_matches({**pin, "build": None}, found)),
               describe_pin(pin) if pin else "", found or f"exit {code}", "" if found else out.strip()[-300:])
    code, out = run_cmd(["Rscript", "-e", "suppressMessages(library(Rsamtools)); cat('ok')"])
    report.add("R library(Rsamtools)", code == 0 and out.strip().endswith("ok"), "loads", "ok" if code == 0 else f"exit {code}", out.strip()[-300:])


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def run_checks(env: str, require_gpu: bool = False) -> Report:
    report = Report(env)
    env_file = REPO_ROOT / ENV_FILES[env]
    report.info.update({
        "env_file": str(env_file.relative_to(REPO_ROOT)),
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
    })
    pins = expected_pins(env_file)
    report.info["expected"] = {
        "conda": {str(p["name"]): describe_pin(p) for p in pins["conda"]},
        "pip": {str(p["name"]): describe_pin(p) for p in pins["pip"]},
    }

    check_conda_pins(report, pins["conda"])

    if env in ("wpcp", "cnvkit"):
        check_python(report, pins["conda"])

    if env == "wpcp":
        for pin in pins["pip"]:
            found = pip_version(str(pin["name"]))
            report.add(f"pip {pin['name']}", version_matches(pin, found), describe_pin(pin), found or "not installed")
        try:
            check_wpcp(report, require_gpu)
        except ImportError as exc:
            report.add("wpcp runtime checks", False, "torch/numpy importable", "import error", str(exc))
    elif env == "hgsvc3_build":
        check_hgsvc3_build(report, pins["conda"])
    elif env == "cnvkit":
        check_cnvkit(report, pins["conda"])
    elif env == "exomedepth":
        check_exomedepth(report, pins["conda"])

    if require_gpu and env != "wpcp":
        report.add("--require_gpu", False, "only for --env wpcp", env)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check a conda environment against the repo's pinned environment file.")
    parser.add_argument("--env", required=True, choices=sorted(ENV_FILES))
    parser.add_argument("--require_gpu", action="store_true", help="Fail if no CUDA GPU is visible (wpcp on the server).")
    parser.add_argument("--out", default=None, help="JSON report path (default: env_report_<env>.json in the current folder).")
    args = parser.parse_args(argv)

    report = run_checks(args.env, args.require_gpu)
    out_path = Path(args.out or f"env_report_{args.env}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"env": args.env, "ok": report.ok, "require_gpu": args.require_gpu, "info": report.info, "checks": report.checks}
    out_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    report.print_table()
    print(f"Report written to {out_path}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
