"""Statistics for the report: bootstrap confidence intervals and McNemar's test (plan, "Evaluation"). Standard library only."""

from __future__ import annotations

import math
import random
from statistics import mean


def bootstrap_ci(values: list[float], *, n: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile bootstrap (1 - alpha) interval of per-problem values (pass@1 as 0/1, or pass rates)."""
    assert values, "need at least one value"
    rng = random.Random(seed)
    k = len(values)
    means = sorted(mean(rng.choices(values, k=k)) for _ in range(n))
    return mean(values), means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n) - 1]


def paired_bootstrap_ci(a: list[float], b: list[float], **kw) -> tuple[float, float, float]:
    """Mean difference b - a over the same problems, with a bootstrap interval that resamples problems (keeps the pairing)."""
    assert len(a) == len(b), "paired: same problems, same order"
    return bootstrap_ci([y - x for x, y in zip(a, b)], **kw)


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired solved/unsolved outcomes. Counts only the discordant problems."""
    assert len(a) == len(b), "paired: same problems, same order"
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"only_a": only_a, "only_b": only_b, "p_value": p}
