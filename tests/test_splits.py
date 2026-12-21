"""Split files are frozen: a test fails if any changes. Plus the overlap filter's arithmetic."""

import json
from pathlib import Path

import pytest

from data.splits import SPLIT_DIR, SPLITS, max_overlap, ngrams, sha256

# The APPS splits (MapCoder build, P3) were never frozen: the build was dropped on 2026-12-20 (decisions.md). The QA splits are pinned
# by gates/q2.py instead. The overlap-filter tests below still run.
apps_splits = pytest.mark.skipif(not (SPLIT_DIR / "SHA256SUMS").exists(), reason="APPS splits never built (MapCoder dropped)")


@apps_splits
def test_split_files_match_committed_hashes():
    sums = (SPLIT_DIR / "SHA256SUMS").read_text().split("\n")
    pinned = dict(reversed(line.split("  ")) for line in sums if line)
    assert set(pinned) == {f"{n}.json" for n in SPLITS}
    for name, digest in pinned.items():
        assert sha256(SPLIT_DIR / name) == digest, f"{name} changed; splits are frozen (CLAUDE.md). Rebuild only by a recorded decision"


@apps_splits
def test_split_ids_are_disjoint():
    ids = {n: set(json.loads((SPLIT_DIR / f"{n}.json").read_text())["ids"]) for n in ("train", "dev", "test_a")}
    assert not ids["train"] & ids["dev"] and not ids["train"] & ids["test_a"] and not ids["dev"] & ids["test_a"]


def test_ngrams_and_overlap():
    a = " ".join(f"w{i}" for i in range(20))
    assert len(ngrams(a)) == 11 and ngrams("too short") == set()
    half = " ".join(f"w{i}" for i in range(10, 30))  # shares w10..w19 -> 1 of a's 11 grams
    got = max_overlap({"x": a, "y": "nothing alike at all"}, {"r1": a, "r2": half})
    assert got == {"x": 1.0, "y": 0.0}
    assert max_overlap({"x": a}, {"r2": half})["x"] == 1 / 11
