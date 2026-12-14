"""Minimal reader for the raw APPS JSONL. P3 replaces this with the real loader, overlap filter and frozen splits."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw" / "apps"


def iter_stdin_problems(split: str, root: Path = RAW) -> Iterator[dict]:
    """Yield stdin/stdout problems that have reference solutions and well-formed string tests.
    Call-based problems (those with an fn_name) are skipped: MapCoder reads stdin and writes stdout."""
    path = root / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `bash data/fetch_apps.sh`")
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            try:
                io = json.loads(r["input_output"]) if r["input_output"] else {}
                sols = json.loads(r["solutions"]) if r["solutions"] else []
            except json.JSONDecodeError:
                continue
            ins, outs = io.get("inputs") or [], io.get("outputs") or []
            if io.get("fn_name") or not sols or not ins or len(ins) != len(outs):
                continue
            if not all(isinstance(x, str) for x in ins + outs):
                continue
            yield {
                "id": r["id"], "difficulty": r["difficulty"], "question": r["question"],
                "solutions": sols, "inputs": ins, "outputs": outs,
            }  # fmt: skip
