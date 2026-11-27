"""Documentation checks: bash blocks parse, named repository paths exist, run tags match the manifest, wording."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from repo_utils import REPO_ROOT, load_module_from_path

DOC_FILES = ["docs/reproduction_commands.md", "docs/reproduction.md", "docs/baseline_callers.md", "README.md"]
PLACEHOLDER = re.compile(r"<[A-Za-z][^>]*>")
REPO_PATH = re.compile(r"(?<![\w/.$-])((?:scripts|configs|envs|src|docs|checkpoints)/[^\s`'\"()\[\],;|]*)")
# The wording gate of the documentation rules. One letter of some words is in brackets so that this file does
# not match its own pattern; the pattern is the same.
GATE = re.compile(
    r"\b[AB](1[01]|[0-9])\b|revisio[n]|submitte[d]|for the recor[d]|previous buil[d]|kept (only|unchanged)|\bold\b|"
    r"legac[y]|pre-chang[e]|re-fine-tu[n]|raw-(depth|stats) fix|befor[e] the .*fix|no longe[r]|as befor[e]|\bformer\b|"
    r"rebuil[t]|(grch38|hgsvc3) rebuild|unchanged (default|from)|moved (here )?unchanged|confirme[d] in|\bdraft\b",
    re.IGNORECASE,
)
GATE_EXCLUDED_DIRS = {".git", "open_clip", "open_clip_train", "third_party", "tests", "__pycache__", ".pytest_cache"}
GATE_EXCLUDED_FILES = {"LICENSE", "CHANGELOG.md"}


def _bash_blocks(relpath):
    """(first line number, text) of every fenced ```bash block."""
    blocks, current, start = [], None, 0
    for number, line in enumerate((REPO_ROOT / relpath).read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if current is None and stripped == "```bash":
            current, start = [], number + 1
        elif current is not None and stripped.startswith("```"):
            blocks.append((start, "\n".join(current) + "\n"))
            current = None
        elif current is not None:
            current.append(line)
    assert current is None, f"{relpath}: unclosed bash block"
    return blocks


ALL_BLOCKS = [(rel, start, text) for rel in DOC_FILES for start, text in _bash_blocks(rel)]


# --------------------------------------------- 1 ---------------------------------------------
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize("rel,start,text", ALL_BLOCKS, ids=[f"{r}:{s}" for r, s, _ in ALL_BLOCKS])
def test_1_bash_blocks_parse_without_placeholders(rel, start, text):
    res = subprocess.run(["bash", "-n"], input=text, capture_output=True, text=True)
    assert res.returncode == 0, f"{rel}:{start}: {res.stderr}"
    for offset, line in enumerate(text.splitlines()):
        code = line.split("#", 1)[0]
        assert not PLACEHOLDER.search(code), f"{rel}:{start + offset}: placeholder in code: {line.strip()}"


def test_1b_every_doc_has_bash_blocks():
    for rel in DOC_FILES:
        assert _bash_blocks(rel), rel


# --------------------------------------------- 2 ---------------------------------------------
def _named_paths(relpath):
    for number, line in enumerate((REPO_ROOT / relpath).read_text(encoding="utf-8").splitlines(), 1):
        for match in REPO_PATH.finditer(line):
            path = match.group(1).rstrip(".:")
            if any(c in path for c in "$*{") or PLACEHOLDER.search(path) or "<" in path:
                continue
            if re.search(r">\s*$", line[: match.start()]):  # written by a redirection (created on the server)
                continue
            yield number, path


@pytest.mark.parametrize("rel", DOC_FILES)
def test_2_named_repository_paths_exist(rel):
    missing = [f"{rel}:{n}: {p}" for n, p in _named_paths(rel) if not (REPO_ROOT / p).exists()]
    assert not missing, "\n".join(missing)


def test_2b_path_check_sees_redirections_and_placeholders():
    line = "conda env export -n wpcp > envs/locks/wpcp.server.yml; ls scripts/train/ checkpoints/<tag>/x"
    found = [m.group(1) for m in REPO_PATH.finditer(line)]
    assert found == ["envs/locks/wpcp.server.yml", "scripts/train/", "checkpoints/<tag>/x"]


# --------------------------------------------- 3 ---------------------------------------------
def _expand(token):
    match = re.search(r"\{([^{}]*)\}", token)
    if not match:
        return [token]
    body = match.group(1)
    if ".." in body:
        lo, hi = body.split("..")
        options = [str(i) for i in range(int(lo), int(hi) + 1)]
    else:
        options = body.split(",")
    out = []
    for option in options:
        out.extend(_expand(token[: match.start()] + option + token[match.end():]))
    return out


def _table_tags():
    text = (REPO_ROOT / "docs" / "reproduction_commands.md").read_text(encoding="utf-8")
    section = text.split("## Run tags", 1)[1].split("\n## ", 1)[0]
    tags = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or cells[0] in ("Run", "") or set(cells[0]) <= {"-"}:
            continue
        for token in re.findall(r"`([^`]+)`", cells[1]):
            tags.extend(_expand(token))
    return tags


def test_3_run_tag_table_matches_planned_runs():
    manifest = load_module_from_path(REPO_ROOT / "scripts" / "analysis" / "make_runs_manifest.py", "wpcp_make_runs_manifest_docs")
    planned = {run[1] for run in manifest.planned_runs()}
    table = _table_tags()
    assert len(table) == len(set(table)), "duplicate tags in the run-tag table"
    assert set(table) == planned, f"only in table: {sorted(set(table) - planned)}; only planned: {sorted(planned - set(table))}"


def test_3b_brace_expansion():
    assert _expand("stab-x{1..3}-y30") == ["stab-x1-y30", "stab-x2-y30", "stab-x3-y30"]
    assert _expand("stab-x3-y{10,none}") == ["stab-x3-y10", "stab-x3-ynone"]


# --------------------------------------------- 4 ---------------------------------------------
def _gate_files():
    for path in sorted(REPO_ROOT.rglob("*")):
        rel = path.relative_to(REPO_ROOT)
        if not path.is_file() or set(rel.parts[:-1]) & GATE_EXCLUDED_DIRS or rel.name in GATE_EXCLUDED_FILES:
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:  # binary (checkpoints, arrays), like grep -I
            continue
        yield rel, data.decode("utf-8", errors="replace")


def test_4_wording_gate():
    hits = []
    for rel, text in _gate_files():
        for number, line in enumerate(text.splitlines(), 1):
            if GATE.search(line):
                hits.append(f"{rel}:{number}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_4b_gate_finds_the_history_in_changelog():
    # CHANGELOG.md is the one place for history, so the gate must find words there.
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert any(GATE.search(line) for line in text.splitlines())
    assert not GATE.search("rebuild it with the commands below") and not GATE.search("postchunk_rawstats_v2 folder")
