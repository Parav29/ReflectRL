"""Gate P0: repo, CI and literature check.

    python -m gates.p0            # all checks (the fresh-clone one needs a clean, committed tree)
    python -m gates.p0 --cheap    # what CI reruns on every commit
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from common.config import config_from_text, load_config
from gates.runner import ROOT, Check, git, main

EXAMPLE = ROOT / "configs" / "example.yaml"
RELATED_WORK = ROOT / "docs" / "related_work.md"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def run_id_same_everywhere() -> str:
    """Same config, same id: in this process, on a second load, and in a fresh interpreter
    with a different hash seed (catches ids built from Python's randomised hash())."""
    here = load_config(EXAMPLE).run_id
    assert load_config(EXAMPLE).run_id == here, "second load gave a different id"
    code = "from common.config import load_config; print(load_config('configs/example.yaml').run_id)"
    for seed in ("0", "12345"):
        out = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={"PYTHONHASHSEED": seed, "PATH": ""}
        )
        assert out.returncode == 0, out.stderr.strip()
        assert out.stdout.strip() == here, f"PYTHONHASHSEED={seed} gave {out.stdout.strip()}, expected {here}"
    return f"run id {here}"


def mutate_last_char(token: str) -> str | None:
    """Change one character: a digit goes up by one, a letter becomes 'x' (or 'y')."""
    last = token[-1]
    if last.isdigit():
        return token[:-1] + str((int(last) + 1) % 10)
    if last.isalpha():
        return token[:-1] + ("y" if last == "x" else "x")
    return None


def run_id_changes_with_one_char() -> str:
    """Change one character of each scalar value in the example config: the id must change."""
    text = EXAMPLE.read_text()
    base = config_from_text(text).run_id
    lines, tried = text.splitlines(keepends=True), 0
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*[\w.-]+:\s+)([^\s#]+)(\s*(?:#.*)?)$", line.rstrip("\n"))
        if not m or (new := mutate_last_char(m.group(2))) is None:
            continue
        mutated = "".join(lines[:i] + [m.group(1) + new + m.group(3) + "\n"] + lines[i + 1 :])
        tried += 1
        assert config_from_text(mutated).run_id != base, f"one-character change on line {i + 1} kept the id: {line.strip()!r}"
    assert tried >= 5, f"only {tried} values could be mutated; the example config is too small to test this"
    return f"{tried} single-character changes, {tried} new ids"


def check_related_work(text: str) -> str:
    """Structure only. That the list is *complete* is a human judgement the script cannot make."""
    m = re.search(r"^\*\*Verdict: (STILL NEW|REFRAMED)\*\*\s*$", text, re.M)
    assert m, "no line '**Verdict: STILL NEW**' or '**Verdict: REFRAMED**'"
    section = re.search(r"^## Prior work found\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert section, "no '## Prior work found' section"
    rows = [ln for ln in section.group(1).splitlines() if ln.startswith("|")][2:]  # drop header + separator
    assert rows, "the prior-work table has no rows"
    bare = [r.split("|")[1].strip() for r in rows if "http" not in r]
    assert not bare, f"entries without a link: {bare}"
    return f"verdict {m.group(1)}, {len(rows)} entries linked (structure only; completeness is a human call)"


def related_work_has_verdict() -> str:
    return check_related_work(RELATED_WORK.read_text())


def ci_workflow_runs_make_test() -> str:
    assert CI_WORKFLOW.exists(), f"{CI_WORKFLOW.relative_to(ROOT)} is missing"
    assert re.search(r"^\s*-\s*run:\s*make test\s*$", CI_WORKFLOW.read_text(), re.M), "ci.yml never runs `make test`"
    return "ci.yml runs `make test`"


def fresh_clone_make_test() -> str:
    """The gate item 'CI is green on a fresh clone with one command', run locally.
    This is not a GitHub Actions run; that needs a pushed remote."""
    assert not git("status", "--porcelain"), "uncommitted changes: a fresh clone holds only committed files, so commit first"
    head = git("rev-parse", "HEAD")
    assert head, "no commits yet"
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "clone"
        subprocess.run(["git", "clone", "--quiet", str(ROOT), str(dest)], check=True)
        r = subprocess.run(["make", "test"], cwd=dest, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, "make test failed in a fresh clone:\n" + "\n".join((r.stdout + r.stderr).splitlines()[-25:])
    return f"`make test` passed in a fresh clone of {head[:10]}"


CHECKS = [
    Check("run id is the same every time", run_id_same_everywhere),
    Check("a one-character change gives a different run id", run_id_changes_with_one_char),
    Check("related_work.md has a verdict and linked entries", related_work_has_verdict),
    Check("ci.yml runs `make test`", ci_workflow_runs_make_test),
    Check("`make test` passes on a fresh clone", fresh_clone_make_test, cheap=False),
]

if __name__ == "__main__":
    raise SystemExit(main("p0", CHECKS))
