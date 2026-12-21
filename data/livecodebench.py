"""Test B: LiveCodeBench problems published after the executor's training cutoff (the contamination check).

Qwen3.5-9B publishes no training cutoff; it was released on 2026-03-02, which bounds the cutoff from above, so only problems
dated after that are certainly unseen. livecodebench/code_generation_lite was last updated 2025-06-05 (release_v6, problems up to
April 2025; checked 2026-12-14). So with this cutoff Test B is EMPTY, and gate P3 says so. Settle at P3 with the user
(project_progress.md): a later LiveCodeBench release, a self-built set of post-March-2026 contest problems, or report without Test B.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date
from pathlib import Path

EXECUTOR_CUTOFF = date(2026, 3, 2)  # release date of Qwen3.5-9B: an upper bound on its training cutoff, so safe
LCB_LAST_UPDATED = date(2025, 6, 5)  # no LiveCodeBench problem can be newer than the dataset's last update
FILES = [f"test{s}.jsonl" for s in ("", "2", "3", "4", "5", "6")]
URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/{}"
RAW = Path(__file__).resolve().parent / "raw" / "livecodebench"


def iter_problems():
    """Every LiveCodeBench problem as {id, date, question, platform, difficulty}. Downloads the raw files on first use (several GB)."""
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = RAW / name
        if not path.exists():
            urllib.request.urlretrieve(URL.format(name), path)
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                yield {"id": r["question_id"], "date": r["contest_date"][:10], "question": r["question_content"],
                       "platform": r["platform"], "difficulty": r["difficulty"]}  # fmt: skip


def test_b_problems(cutoff: date = EXECUTOR_CUTOFF) -> list[dict]:
    if cutoff >= LCB_LAST_UPDATED:
        return []  # nothing in the dataset can be newer than the cutoff; skip the multi-GB download
    return [p for p in iter_problems() if date.fromisoformat(p["date"]) > cutoff]
