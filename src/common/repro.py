"""Reproducibility helpers shared by the WPCP and ECOLE entry scripts.

- ``set_seed``: seeds random, numpy, torch and CUDA and switches on deterministic algorithms. Call it
  before any model or tensor is moved to the GPU (``CUBLAS_WORKSPACE_CONFIG`` only works before cuBLAS
  is initialised).
- ``dataloader_kwargs``: a seeded shuffle generator and a worker seed function, so DataLoader order and
  per-worker numpy randomness (ECOLE's training noise) are reproducible.
- ``freeze_performer_projections``: at prediction, stop the Performer from redrawing its random
  projection matrix (it would otherwise redraw every 1000 forward calls, even in eval mode), so inference
  uses the trained matrix saved in the checkpoint and is deterministic.
- ``run_info``: versions, GPU, driver and host, saved with every run.
"""
from __future__ import annotations

import os
import platform
import random
import secrets
import socket
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def draw_seed() -> int:
    """A fresh seed for runs started without --seed (it is logged and saved, so the run can be repeated)."""
    return secrets.randbelow(2**31)


def set_seed(seed: int, deterministic: bool = True) -> int:
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def _seed_worker(worker_id: int) -> None:  # module level so it can be pickled for worker processes
    import torch

    worker_seed = torch.initial_seed() % (2**32)  # differs per worker and per epoch, derived from the generator
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def dataloader_kwargs(seed: int) -> Dict[str, object]:
    import torch

    return {"generator": torch.Generator().manual_seed(int(seed)), "worker_init_fn": _seed_worker}


def freeze_performer_projections(model) -> int:
    """Set ``feature_redraw_interval = None`` on every Performer ``FastAttention`` module; return the count.

    WPCP and ECOLE each have their own ``performer_pytorch.FastAttention`` class, so modules are matched by
    class name. Raises ``RuntimeError`` if no module was found.
    """
    changed = 0
    for module in model.modules():
        if type(module).__name__ == "FastAttention" and hasattr(module, "feature_redraw_interval"):
            module.feature_redraw_interval = None
            changed += 1
    if changed == 0:
        raise RuntimeError("freeze_performer_projections: no FastAttention module found in the model")
    return changed


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, check=True, timeout=10)
        commit = out.stdout.decode().strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return ""


def _driver_version() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=20)
        return out.stdout.decode().strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=5)
            if out.stdout.strip():
                return out.stdout.decode().strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor()


def gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def run_info() -> Dict[str, object]:
    import torch

    try:
        import pandas

        pandas_version: Optional[str] = pandas.__version__
    except ImportError:
        pandas_version = None
    return {
        "git_commit": _git_commit(),
        "hostname": socket.gethostname(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV", ""),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pandas_version,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu": gpu_name(),
        "driver": _driver_version(),
        "cpu": _cpu_model(),
    }


def seed_or_draw(seed: Optional[int]) -> int:
    return draw_seed() if seed is None else int(seed)


__all__: list = [
    "draw_seed",
    "set_seed",
    "dataloader_kwargs",
    "freeze_performer_projections",
    "run_info",
    "gpu_name",
    "seed_or_draw",
]
