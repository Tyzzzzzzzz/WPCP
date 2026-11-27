"""Helpers shared by the analysis scripts (scripts/analysis/*.py)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
LABELS = ("<DEL>", "<DUP>", "<NO-CALL>")


def parse_named_dirs(items: Sequence[str], flag: str) -> List[Tuple[str, List[Path]]]:
    """``NAME=DIR[,DIR...]`` -> [(name, [dirs])]; names must be unique."""
    out: List[Tuple[str, List[Path]]] = []
    for item in items:
        if "=" not in item:
            raise SystemExit(f"{flag} expects NAME=DIR[,DIR...], got {item!r}")
        name, dirs = item.split("=", 1)
        paths = [Path(d) for d in dirs.split(",") if d]
        for path in paths:
            if not path.is_dir():
                raise SystemExit(f"{flag} {name}: folder not found: {path}")
        if name in [n for n, _ in out]:
            raise SystemExit(f"{flag}: duplicate name {name}")
        out.append((name, paths))
    return out


def raw_files(folders: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for folder in folders:
        files.extend(sorted(Path(folder).glob("*_labeled_data.npy")))
    return files


def sample_name(path: Path) -> str:
    return Path(path).name.replace("_labeled_data.npy", "")


def load_rows(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=True)


def load_evaluator(kind: str):
    """Import src/wpcp/evaluate.py ('wpcp') or src/baselines/ecole/evaluate.py ('ecole') under a unique name."""
    path = REPO_ROOT / ("src/wpcp/evaluate.py" if kind == "wpcp" else "src/baselines/ecole/evaluate.py")
    name = f"_wpcp_evaluator_{kind}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def latex_escape(text: object) -> str:
    out = str(text)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("<", r"$<$"),
                 (">", r"$>$"), ("≤", r"$\leq$"), ("±", r"$\pm$"), ("Δ", r"$\Delta$"), ("−", "--")):
        out = out.replace(a, b)
    return out


def write_latex_table(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]], caption: str = "",
                      label: str = "", align: str = "") -> Path:
    """A booktabs table. Cells are written as given (format numbers before calling)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    align = align or ("l" + "r" * (len(header) - 1))
    lines = [r"\begin{table}[ht]", r"\centering"]
    if caption:
        lines.append(r"\caption{" + latex_escape(caption) + "}")
    if label:
        lines.append(r"\label{" + label + "}")
    lines += [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(latex_escape(h) for h in header) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(latex_escape(c) for c in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def fmt(value: object, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "--"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return f"{float(value):.{digits}f}"
