"""HotpotQA, distractor setting (Q2). Each question comes with 10 titled paragraphs, 2 of them gold, and labelled supporting sentences.

    python -m data.hotpot build      # fetch (pinned revision, sha256-checked) and write the frozen split ids in data/splits_qa/

Only HotpotQA's official dev set is used (7,405 questions, all "hard"; its test set has no labels). It is split once, seeded:
test 2,000 (locked until the end), dev 1,000 (every choice), train 4,405 (RL). decisions.md, 2026-12-20.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "hotpot" / "validation.parquet"
SPLIT_DIR = ROOT / "data" / "splits_qa"
REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"  # hotpotqa/hotpot_qa on the Hub, 2026-12-20
URL = f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{REVISION}/distractor/validation-00000-of-00001.parquet"
SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
SIZES = {"test": 2000, "dev": 1000}  # train = the rest
SEED = 0


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch() -> Path:
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(URL, timeout=300)
        r.raise_for_status()
        RAW.with_suffix(".tmp").write_bytes(r.content)
        RAW.with_suffix(".tmp").rename(RAW)
    assert _sha(RAW) == SHA256, f"{RAW} does not match the pinned sha256; delete it and fetch again"
    return RAW


@lru_cache(maxsize=1)
def load() -> dict[str, dict]:
    """id -> {id, question, answer, type, paragraphs: [[title, [sentence, ...]], ...], supporting: [[title, sentence index], ...]}"""
    import pyarrow.parquet as pq

    out = {}
    for row in pq.read_table(fetch()).to_pylist():
        ctx, sf = row["context"], row["supporting_facts"]
        out[row["id"]] = {
            "id": row["id"], "question": row["question"], "answer": row["answer"], "type": row["type"],
            "paragraphs": [[t, list(s)] for t, s in zip(ctx["title"], ctx["sentences"])],
            "supporting": [[t, int(i)] for t, i in zip(sf["title"], sf["sent_id"])],
        }  # fmt: skip
    return out


def build() -> dict[str, int]:
    ids = sorted(load())
    random.Random(SEED).shuffle(ids)
    test, dev = ids[: SIZES["test"]], ids[SIZES["test"] : SIZES["test"] + SIZES["dev"]]
    splits = {"train": ids[SIZES["test"] + SIZES["dev"] :], "dev": dev, "test": test}
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        (SPLIT_DIR / f"{name}.json").write_text(json.dumps(part) + "\n")
    (SPLIT_DIR / "SHA256SUMS").write_text("".join(f"{_sha(SPLIT_DIR / f'{n}.json')}  {n}.json\n" for n in splits))
    return {n: len(p) for n, p in splits.items()}


def split(name: str) -> list[dict]:
    """The questions of a frozen split, in file order. Opening "test" is a one-time event (CLAUDE.md)."""
    data = load()
    return [data[i] for i in json.loads((SPLIT_DIR / f"{name}.json").read_text())]


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        print(build())
    else:
        sys.exit(__doc__)
