"""Judge a program against stdin/stdout tests. The reward signal for the whole project comes from here."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event

from envs.sandbox.runner import run_python


def _norm(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.strip().splitlines())


def _close(a: str, b: str) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
    except ValueError:
        return False


def outputs_match(actual: str, expected: str) -> bool:
    """Exact after trimming trailing whitespace; else equal as whitespace-separated tokens;
    else equal token by token with a 1e-6 tolerance on numbers. Line breaks do not matter in the
    last two steps, which is how APPS graders are usually lenient. Problems that accept several
    valid answers cannot be judged this way; they show up as reference solutions that fail."""
    if _norm(actual) == _norm(expected):
        return True
    a, e = actual.split(), expected.split()
    if a == e:
        return True
    return len(a) == len(e) and all(x == y or _close(x, y) for x, y in zip(a, e))


@dataclass(frozen=True)
class Verdict:
    status: str  # "pass", or the status of the first test that did not pass
    passed: int
    total: int
    tests: tuple[str, ...]  # per test: pass | wrong_answer | runtime_error | timeout | memory_limit | output_limit | skipped

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total

    @property
    def solved(self) -> bool:
        return self.passed == self.total


def judge(
    code: str,
    inputs: list[str],
    outputs: list[str],
    *,
    time_limit: float = 4.0,
    memory_mb: int = 1024,
    workers: int = 16,
    stop_on_fail: bool = False,
) -> Verdict:
    """Run every test (in parallel). With stop_on_fail, tests not yet started after the first
    failure are skipped, which is faster when only the label matters; pass_rate is then not meaningful."""
    if not inputs or len(inputs) != len(outputs):
        raise ValueError("need the same, non-zero number of inputs and outputs")
    stop = Event()

    def one(i: int) -> str:
        if stop_on_fail and stop.is_set():
            return "skipped"
        r = run_python(code, inputs[i], time_limit=time_limit, memory_mb=memory_mb)
        status = ("pass" if outputs_match(r.stdout, outputs[i]) else "wrong_answer") if r.status == "ok" else r.status
        if status != "pass":
            stop.set()
        return status

    with ThreadPoolExecutor(max_workers=workers) as pool:
        tests = tuple(pool.map(one, range(len(inputs))))
    first_bad = next((t for t in tests if t not in ("pass", "skipped")), "pass")
    return Verdict(first_bad, tests.count("pass"), len(tests), tests)
