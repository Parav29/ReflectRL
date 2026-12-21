"""Build and load the frozen splits (P3). Every choice is made here, before any model is run; the files in data/splits/
are then committed with their sha256 hashes and never regenerated silently (tests/test_splits.py pins them).

    python -m data.splits build      # needs data/raw/apps (bash data/fetch_apps.sh) and data/splits/verified_train_ids.json
    python -m data.splits verify     # Linux only: run reference solutions in the sandbox -> verified_train_ids.json

Splits (plan, "Data"; decisions.md 2026-12-14):
  train   APPS test split, stdin problems with at least MIN_TESTS tests, not one of MAS-PromptBench's 250 ids, reference solution passes its tests in our sandbox,
          at most 50% 10-gram overlap with any test problem. Scored on its first TRAIN_TESTS tests.
  dev     MAS-PromptBench's optimization ids (its train + validation), stdin only.
  test_a  MAS-PromptBench's evaluation ids, stdin only. Locked.
  test_b  LiveCodeBench problems dated after the executor's training cutoff. Locked. See data/livecodebench.py.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from collections import defaultdict
from pathlib import Path

from data.apps_raw import iter_stdin_problems

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "data" / "splits"
MPB_IDS = ROOT / "data" / "mpb_apps_ids.json"
VERIFIED = SPLIT_DIR / "verified_train_ids.json"
TRAIN_TESTS = 20  # tests per training problem (MAS-PromptBench's dataset loader also keeps 20); bounds judge time on 2 CPUs
MIN_TESTS = 5  # MapCoder shows the first 2 tests to its debugger; with fewer, passing the samples would be the whole reward
NGRAM, MAX_OVERLAP = 10, 0.5
SPLITS = ("train", "dev", "test_a", "test_b")


# ---------------------------------------------------------------- overlap filter

def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def max_overlap(candidates: dict, references: dict, n: int = NGRAM) -> dict:
    """For each candidate text: the largest share of its n-grams found in any single reference text (0 if it has none)."""
    index = defaultdict(set)
    for rid, text in references.items():
        for g in ngrams(text, n):
            index[g].add(rid)
    out = {}
    for cid, text in candidates.items():
        grams = ngrams(text, n)
        counts = defaultdict(int)
        for g in grams:
            for rid in index.get(g, ()):
                counts[rid] += 1
        out[cid] = max(counts.values(), default=0) / len(grams) if grams else 0.0
    return out


# ---------------------------------------------------------------- building

def mpb_ids() -> dict[str, list[int]]:
    d = json.loads(MPB_IDS.read_text())
    return {k: [int(i) for i in d[k]] for k in ("train", "validation", "test")}


def build() -> dict:
    from data.livecodebench import EXECUTOR_CUTOFF, test_b_problems  # only needed here

    mpb = mpb_ids()
    excluded = {i for ids in mpb.values() for i in ids}
    pool = {p["id"]: p for p in iter_stdin_problems("test")}
    verified = set(json.loads(VERIFIED.read_text())["ids"])

    dev = [i for i in mpb["train"] + mpb["validation"] if i in pool]
    test_a = [i for i in mpb["test"] if i in pool]
    test_b = test_b_problems()
    tests_text = {f"a{i}": pool[i]["question"] for i in test_a} | {f"b{p['id']}": p["question"] for p in test_b}

    candidates = [i for i in sorted(pool) if i not in excluded and i in verified]
    overlap = max_overlap({i: pool[i]["question"] for i in candidates}, tests_text)
    train = [i for i in candidates if overlap[i] <= MAX_OVERLAP]

    counts = {
        "stdin problems in the APPS test split": len(pool),
        "MAS-PromptBench ids that are stdin (dev / test_a of 200 / 50)": [len(dev), len(test_a)],
        "train candidates (not MPB, reference verified)": len(candidates),
        f"dropped for >{MAX_OVERLAP:.0%} {NGRAM}-gram overlap with a test problem": len(candidates) - len(train),
    }  # fmt: skip
    files = {
        "train": {"ids": train, "difficulty": {i: pool[i]["difficulty"] for i in train}, "tests_per_problem": TRAIN_TESTS,
                  "min_tests": MIN_TESTS, "source": "codeparrot/apps test split"},
        "dev": {"ids": dev, "source": "codeparrot/apps test split; MAS-PromptBench train + validation ids"},
        "test_a": {"ids": test_a, "source": "codeparrot/apps test split; MAS-PromptBench evaluation ids", "locked": True},
        "test_b": {"ids": [p["id"] for p in test_b], "dates": {p["id"]: p["date"] for p in test_b}, "cutoff": EXECUTOR_CUTOFF.isoformat(),
                   "source": "livecodebench/code_generation_lite", "locked": True},
    }  # fmt: skip
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (SPLIT_DIR / f"{name}.json").write_text(json.dumps(body, indent=1) + "\n")
    (SPLIT_DIR / "SHA256SUMS").write_text("".join(f"{sha256(SPLIT_DIR / f'{n}.json')}  {n}.json\n" for n in SPLITS))
    (SPLIT_DIR / "build_report.json").write_text(json.dumps(counts, indent=1) + "\n")
    return counts


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_references() -> dict:
    """Keep a candidate only if one of its first 3 reference solutions passes its first TRAIN_TESTS tests in our sandbox.
    About one reference in five fails even without the sandbox (docs/data_notes.md); those problems would be pure reward noise."""
    from concurrent.futures import ThreadPoolExecutor

    from envs.sandbox.judge import judge

    excluded = {i for ids in mpb_ids().values() for i in ids}
    pool = [p for p in iter_stdin_problems("test") if p["id"] not in excluded and len(p["inputs"]) >= MIN_TESTS]

    progress = SPLIT_DIR / "verify_progress.jsonl"  # one line per problem checked, so a lost session resumes
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    seen = {r["id"]: r["ok"] for r in map(json.loads, progress.read_text().splitlines())} if progress.exists() else {}
    lock = threading.Lock()

    def ok(p: dict) -> bool:
        if p["id"] in seen:
            return seen[p["id"]]
        ins, outs = p["inputs"][:TRAIN_TESTS], p["outputs"][:TRAIN_TESTS]
        good = any(judge(s, ins, outs, time_limit=4.0, workers=2, stop_on_fail=True).solved for s in p["solutions"][:3])
        with lock, open(progress, "a") as f:
            f.write(json.dumps({"id": p["id"], "ok": good}) + "\n")
        return good

    with ThreadPoolExecutor(max_workers=2) as pool_ex:
        good = [p["id"] for p, g in zip(pool, pool_ex.map(ok, pool)) if g]
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    VERIFIED.write_text(json.dumps({"ids": good, "checked": len(pool), "tests_per_problem": TRAIN_TESTS}, indent=1) + "\n")
    return {"checked": len(pool), "verified": len(good)}


# ---------------------------------------------------------------- loading

def load_ids(name: str) -> list[int]:
    assert name in SPLITS, name
    return json.loads((SPLIT_DIR / f"{name}.json").read_text())["ids"]


def load_problems(name: str) -> list[dict]:
    """APPS splits as data.apps_raw problems (train cut to its first TRAIN_TESTS tests). Test splits are locked:
    load them only for the final evaluation (CLAUDE.md: test sets are opened once)."""
    assert name in ("train", "dev"), "test splits are locked until the final stack is frozen"
    want = set(load_ids(name))
    probs = [p for p in iter_stdin_problems("test") if p["id"] in want]
    if name == "train":
        probs = [{**p, "inputs": p["inputs"][:TRAIN_TESTS], "outputs": p["outputs"][:TRAIN_TESTS]} for p in probs]
    return probs


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        print(verify_references())
    elif cmd == "build":
        print(json.dumps(build(), indent=1))
    else:
        raise SystemExit(__doc__)
