"""Gate P3: data and splits.

    python -m gates.p3            # every check; the overlap check needs data/raw/apps
    python -m gates.p3 --cheap    # checks on the committed split files only (what CI reruns)
"""

from __future__ import annotations

import json
from datetime import date

from data.apps_raw import iter_stdin_problems
from data.splits import MAX_OVERLAP, NGRAM, SPLIT_DIR, SPLITS, max_overlap, sha256
from gates.runner import Check, git, main


def _split(name: str) -> dict:
    return json.loads((SPLIT_DIR / f"{name}.json").read_text())


def ids_disjoint() -> str:
    ids = {n: set(map(str, _split(n)["ids"])) for n in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            assert not ids[a] & ids[b], f"{a} and {b} share {len(ids[a] & ids[b])} ids"
    return ", ".join(f"{n} {len(ids[n])}" for n in SPLITS) + "; no id in two splits"


def no_train_overlap() -> str:
    """Recomputed from the raw statements, not read from the build report."""
    pool = {p["id"]: p["question"] for p in iter_stdin_problems("test")}
    tests = {f"a{i}": pool[i] for i in _split("test_a")["ids"]}
    if _split("test_b")["ids"]:
        from data.livecodebench import iter_problems

        want = set(_split("test_b")["ids"])
        tests |= {f"b{p['id']}": p["question"] for p in iter_problems() if p["id"] in want}
    worst = max_overlap({i: pool[i] for i in _split("train")["ids"]}, tests)
    bad = {i: round(v, 2) for i, v in worst.items() if v > MAX_OVERLAP}
    assert not bad, f"{len(bad)} training problems above {MAX_OVERLAP:.0%}: {bad}"
    return f"{len(worst)} training problems, largest {NGRAM}-gram overlap with a test problem {max(worst.values()):.1%}"


def test_b_after_cutoff() -> str:
    tb = _split("test_b")
    cutoff = date.fromisoformat(tb["cutoff"])
    early = [i for i, d in tb["dates"].items() if date.fromisoformat(d) <= cutoff]
    assert not early, f"{len(early)} Test B problems are not after the cutoff {cutoff}"
    return f"{len(tb['ids'])} problems, all after {cutoff}"


def test_b_not_empty() -> str:
    """Not a plan item on its own, but an empty Test B makes the one above pass vacuously. Expensive-only so CI stays usable."""
    tb = _split("test_b")
    cutoff = tb["cutoff"]
    assert tb["ids"], (f"Test B is empty: no LiveCodeBench problem is dated after {cutoff} (Qwen3.5-9B's release; it publishes no cutoff). "
                       "The latest release ends April 2025. Needs a decision (data/livecodebench.py)")  # fmt: skip
    return f"{len(tb['ids'])} problems"


def hashes_committed() -> str:
    sums = dict(reversed(line.split("  ")) for line in (SPLIT_DIR / "SHA256SUMS").read_text().splitlines() if line)
    wrong = [n for n, d in sums.items() if sha256(SPLIT_DIR / n) != d]
    assert not wrong, f"split files differ from SHA256SUMS: {wrong}"
    tracked = set((git("ls-files", "data/splits") or "").splitlines())
    missing = {f"data/splits/{n}" for n in [*sums, "SHA256SUMS"]} - tracked
    assert not missing, f"not committed: {sorted(missing)}"
    assert "test_split_files_match_committed_hashes" in (SPLIT_DIR.parent.parent / "tests" / "test_splits.py").read_text()
    return f"{len(sums)} split files match SHA256SUMS, all committed, pinned by tests/test_splits.py"


CHECKS = [
    Check("train, dev and test ids don't intersect", ids_disjoint),
    Check("no training problem has more than 50% 10-gram overlap with any test problem", no_train_overlap, cheap=False),
    Check("every Test B problem's release date is after the executor's training cutoff", test_b_after_cutoff),
    Check("Test B is not empty", test_b_not_empty, cheap=False),
    Check("split hashes are committed and a test fails if any split file changes", hashes_committed),
]

if __name__ == "__main__":
    raise SystemExit(main("p3", CHECKS))
