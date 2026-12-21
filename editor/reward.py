"""The editor's reward (plan, "Method" step 4) and the per-step batch draw.

    r = (S(P_i) - S(P_0)) - lam_reg * Reg(P_i) - lam_len * max(0, |P_i| - L) - lam_fmt * [bad format]

S is the mean hidden-test pass rate on the reward batch (partial credit). Reg is the share of the problems the old prompt fully
solved that the new one breaks. L = 1.5x the original prompt's length. Starting weights are the plan's; tune them at P9.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass


def length(text: str) -> int:
    """Prompt length in word/punctuation pieces: a tokenizer-free stand-in for tokens, used the same way for |P_i| and L."""
    return len(re.findall(r"\w+|[^\w\s]", text))


@dataclass(frozen=True)
class RewardWeights:
    reg: float = 0.5
    len: float = 0.001  # per length unit over L
    fmt: float = 1.0
    len_factor: float = 1.5  # L = len_factor * original prompt length


def mean_pass_rate(records: list[dict]) -> float:
    return sum(r["pass_rate"] for r in records) / len(records)


def regression(old: list[dict], new: list[dict]) -> float:
    """Share of the problems `old` fully solved that `new` no longer solves (0 when old solved none)."""
    assert [r["problem_id"] for r in old] == [r["problem_id"] for r in new], "score the same problems in the same order"
    solved = [i for i, r in enumerate(old) if r["solved"]]
    return sum(not new[i]["solved"] for i in solved) / len(solved) if solved else 0.0


def reward(old: list[dict], new: list[dict] | None, new_prompt: str | None, original_prompt: str,
           w: RewardWeights = RewardWeights()) -> dict:  # fmt: skip
    """old/new: env records for the reward batch under P_0 and P_i. A badly formatted edit (new_prompt None) is not run:
    it scores the format penalty alone, plus nothing for improvement."""
    if new_prompt is None or new is None:
        return {"reward": -w.fmt, "gain": 0.0, "regression": 0.0, "over_length": 0, "bad_format": True}
    gain = mean_pass_rate(new) - mean_pass_rate(old)
    reg = regression(old, new)
    over = max(0, length(new_prompt) - int(w.len_factor * length(original_prompt)))
    return {"reward": gain - w.reg * reg - w.len * over, "gain": gain, "regression": reg, "over_length": over, "bad_format": False}


def draw_batches(ids: list[int], rng: random.Random, feedback: int = 8, reward_size: int = 16) -> tuple[list[int], list[int]]:
    """A step's feedback batch (shown to the editor) and reward batch (never shown), drawn fresh and disjoint (CLAUDE.md)."""
    picked = rng.sample(ids, feedback + reward_size)
    fb, rw = picked[:feedback], picked[feedback:]
    assert not set(fb) & set(rw), "a problem id is in both the feedback and the reward batch"
    return fb, rw
