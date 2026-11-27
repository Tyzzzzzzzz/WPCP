"""Shared helpers for the test suite (imported as ``repo_utils`` by the test modules)."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
WPCP_SRC = REPO_ROOT / "src" / "wpcp"
ECOLE_SRC = REPO_ROOT / "src" / "baselines" / "ecole"


def load_module_from_path(path: Path, name: str) -> ModuleType:
    """Load a single file as a module under a unique name (for scripts without a package)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_env_module() -> ModuleType:
    return load_module_from_path(REPO_ROOT / "scripts" / "env" / "check_env.py", "wpcp_check_env")


def import_isolated(src_dir: Path, names: Sequence[str]) -> List[ModuleType]:
    """Import modules from one source folder without clashing with same-named modules elsewhere.

    ``src/wpcp`` and ``src/baselines/ecole`` both contain ``performer_pytorch``, ``reversible``,
    ``predict`` and ``evaluate``; this delegates to the same helper that ``check_env.py`` uses.
    """
    return check_env_module().import_isolated(Path(src_dir), names)  # type: ignore[attr-defined]


# Commit of the submitted release; older versions of a file are read from it for "unchanged output" tests.
BASE_COMMIT = "a5f1179"


def base_version_of(relpath: str):
    """Text of ``relpath`` at BASE_COMMIT, or None if it cannot be found.

    Tries ``git show BASE_COMMIT:relpath`` in this checkout, then a checkout of the submitted release
    named by the environment variable ``WPCP_BASE_REPO``.
    """
    import os
    import subprocess

    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{BASE_COMMIT}:{relpath}"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        return out.stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        pass
    base = os.environ.get("WPCP_BASE_REPO")
    if base and (Path(base) / relpath).is_file():
        return (Path(base) / relpath).read_text(encoding="utf-8")
    return None
