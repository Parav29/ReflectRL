"""Gate P1: sandbox and executor.

    python -m gates.p1            # every check; needs data/raw/apps and the executor server running
    python -m gates.p1 --cheap    # hermetic checks only (what CI reruns)

Start the executor first:  bash serving/launch_executor.sh
"""

from __future__ import annotations

import json
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import requests

from data.apps_raw import iter_stdin_problems
from envs.sandbox.judge import judge, outputs_match
from envs.sandbox.runner import run_python
from gates.runner import ROOT, Check, main
from serving.client import LLMClient

SERVER = "http://127.0.0.1:8000"
RECORD = ROOT / "docs" / "executor_record.json"  # measured numbers that replace the plan's Compute guesses
SAMPLE_SIZE = 100  # the first 50 serve the correctness checks; all 100 serve determinism and throughput
FAULTS = {  # kind -> (code put in front of the reference solution, label the judge must give, time limit)
    "wrong_answer": ('print("extra")\n', "wrong_answer", 4.0),
    "runtime_error": ('raise RuntimeError("injected fault")\n', "runtime_error", 4.0),
    "timeout": ("while True:\n    pass\n", "timeout", 1.0),
    "memory_limit": ("_x = bytearray(10 ** 11)\n", "memory_limit", 4.0),
}


def inject_fault(code: str, kind: str) -> str:
    return FAULTS[kind][0] + code


# ---------------------------------------------------------------- hermetic checks

def sandbox_labels_every_failure_kind() -> str:
    cases = {
        "ok": "print(1)", "runtime_error": "1 // 0", "timeout": "while True: pass",
        "memory_limit": "x = bytearray(10 ** 11)", "output_limit": "while True: print('x' * 1000)",
    }  # fmt: skip
    for expected, code in cases.items():
        got = run_python(code, time_limit=1.0 if expected != "output_limit" else 10.0, memory_mb=512).status
        assert got == expected, f"program meant to be {expected!r} was labelled {got!r}"
    return f"{len(cases)} kinds labelled correctly"


def network_is_blocked() -> str:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    port = server.getsockname()[1]
    try:
        prog = f"import socket\nsocket.create_connection(('127.0.0.1', {port}), timeout=2)\nprint('connected')\n"
        control = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True)
        assert "connected" in control.stdout, "control failed: the same program cannot connect even without the sandbox"
        for target in (f"('127.0.0.1', {port})", "('1.1.1.1', 53)"):
            r = run_python(f"import socket\nsocket.create_connection({target}, timeout=2)\nprint('connected')\n")
            assert "connected" not in r.stdout, f"sandboxed program reached {target}"
            assert r.status == "runtime_error", f"expected a refused connection, got status {r.status!r}"
    finally:
        server.close()
    return "loopback and outside connections both refused; the unsandboxed control connects"


# ---------------------------------------------------------------- APPS-backed checks

@lru_cache(maxsize=1)
def apps_sample() -> list[dict]:
    """A fixed random sample (seed 0) of test-split problems that have real tests and no `from __future__`
    (a fault line in front of one would be a SyntaxError). Chosen before anything is run, never by outcome."""
    eligible = [
        p for p in iter_stdin_problems("test")
        if 5 <= len(p["inputs"]) <= 150 and "__future__" not in p["solutions"][0]
    ]  # fmt: skip
    return random.Random(0).sample(eligible, SAMPLE_SIZE)


def plain_solves(problem: dict) -> bool:
    """The control: run the reference solution in a plain subprocess, with no sandbox, and grade it the
    same way. Some APPS reference solutions are not valid programs here (Python 3.6-era code that relied on
    the original harness wrapping it in a function) and some accept several valid answers, which a diff
    cannot grade. Those fail even without the sandbox, so they say nothing about the runner."""
    env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "s.py"
        script.write_text(problem["solutions"][0])
        cmd = ["prlimit", f"--as={2**31}", "--", sys.executable, "-s", "-B", str(script)]
        for stdin, expected in zip(problem["inputs"], problem["outputs"]):
            try:
                r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=10, cwd=d, env=env)
            except subprocess.TimeoutExpired:
                return False
            if r.returncode != 0 or not outputs_match(r.stdout, expected):
                return False
    return True


@lru_cache(maxsize=1)
def verified_sample() -> tuple[list[dict], int]:
    """The sampled problems whose reference solution passes in the plain-subprocess control, and how many
    were left out. The sandbox is then held to exactly that set, so the selection never depends on the sandbox."""
    sample = apps_sample()
    with ThreadPoolExecutor(max_workers=16) as pool:
        ok = list(pool.map(plain_solves, sample))
    return [p for p, good in zip(sample, ok) if good], ok.count(False)


def reference_solutions_pass() -> str:
    good, left_out = verified_sample()
    assert len(good) >= 50, f"only {len(good)} of {SAMPLE_SIZE} sampled references pass even without the sandbox"
    bad = []
    for p in good[:50]:
        v = judge(p["solutions"][0], p["inputs"], p["outputs"], time_limit=4.0)
        if not v.solved:
            bad.append(f"id {p['id']}: {v.status} ({v.passed}/{v.total}); passes without the sandbox")
    assert not bad, f"{len(bad)}/50 differ from the unsandboxed control: " + "; ".join(bad)
    return (f"50/50 reference solutions pass every test in the sandbox, matching the unsandboxed control "
            f"({left_out}/{SAMPLE_SIZE} sampled references were left out because they fail even without the sandbox; see docs/data_notes.md)")


def broken_solutions_get_the_right_label() -> str:
    kinds = list(FAULTS)
    wrong = []
    for i, p in enumerate(verified_sample()[0][:50]):
        kind = kinds[i % len(kinds)]
        _, expected, limit = FAULTS[kind]
        v = judge(inject_fault(p["solutions"][0], kind), p["inputs"], p["outputs"], time_limit=limit, stop_on_fail=True)
        if v.status != expected:
            wrong.append(f"id {p['id']} ({kind}): labelled {v.status!r}")
    assert not wrong, f"{len(wrong)}/50 mislabelled: " + "; ".join(wrong)
    return "50/50 broken solutions fail with the intended label (13 wrong answer, 13 crash, 12 infinite loop, 12 memory)"


# ---------------------------------------------------------------- executor checks

def _prompt(problem: dict) -> list[dict]:
    text = "Solve the following problem in Python. Read from stdin and write to stdout. Reply with code only.\n\n" + problem["question"]
    return [{"role": "user", "content": text}]


def _need_server() -> None:
    try:
        ok = requests.get(f"{SERVER}/health", timeout=5).status_code == 200
    except requests.RequestException:
        ok = False
    assert ok, f"no executor at {SERVER}; start it with `bash serving/launch_executor.sh`"


def _served_requests() -> float:
    text = requests.get(f"{SERVER}/metrics", timeout=10).text
    found = re.findall(r"^vllm:request_success_total\{[^}]*\}\s+([0-9.e+]+)$", text, re.M)
    assert found, "could not read vllm:request_success_total from /metrics"
    return sum(float(x) for x in found)


def _update_record(**fields) -> None:
    data = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    RECORD.write_text(json.dumps({**data, **fields}, indent=2) + "\n")


def executor_repeats_exactly_and_the_repeat_is_cached() -> str:
    """The plan's P1 item, literally: the same prompt at temperature 0 gives identical output twice, and the
    second call is a cache hit. Batch-level reproducibility is a separate, measured question (next check)."""
    _need_server()
    prompt = _prompt(apps_sample()[0])
    with tempfile.TemporaryDirectory() as tmp:
        c = LLMClient(f"{SERVER}/v1", cache_path=Path(tmp) / "c.sqlite")
        a = c.chat(prompt, temperature=0.0, max_tokens=200, use_cache=False).text
        b = c.chat(prompt, temperature=0.0, max_tokens=200, use_cache=False).text
        assert a == b, "the same prompt run alone twice gave different outputs at temperature 0"

        first = c.chat(prompt, temperature=0.0, max_tokens=200)
        before = _served_requests()
        second = c.chat(prompt, temperature=0.0, max_tokens=200)
        after = _served_requests()
        assert (first.cached, second.cached) == (False, True), "the second identical call was not a cache hit"
        assert after == before, "the cache hit still reached the GPU server"
        assert second.text == first.text
    return "two uncached runs identical; the repeat call was a cache hit that never reached the server"


def batch_sensitivity_is_measured() -> str:
    """Not pass/fail on the number: with batching, temperature-0 output depends slightly on what else is in the
    batch. Three server configurations were tried on this GPU (see docs/executor_notes.md) and none removed it.
    The check fails only if the measurement cannot be made. The rate is recorded so P2 and P5 can budget for it."""
    _need_server()
    prompts = [_prompt(p) for p in apps_sample()[:32]]
    with tempfile.TemporaryDirectory() as tmp:
        c = LLMClient(f"{SERVER}/v1", cache_path=Path(tmp) / "c.sqlite")
        kw = dict(temperature=0.0, max_tokens=200, use_cache=False)
        rounds = [[x.text for x in c.chat_many(prompts, **kw)] for _ in range(3)]
    diffs = [sum(a != b for a, b in zip(rounds[0], r)) for r in rounds[1:]]
    rate = round(sum(diffs) / (32 * len(diffs)), 2)
    _update_record(batch_of_32_prompts_differing_between_identical_batches=diffs, batch_mismatch_rate=rate)
    return f"{diffs} of 32 prompts differ between identical batches (rate {rate}); recorded in docs/executor_notes.md and executor_record.json"


def throughput_is_measured() -> str:
    _need_server()
    prompts = [_prompt(p) for p in apps_sample()]  # 100 distinct prompts, so prefix caching is not flattering the number
    with tempfile.TemporaryDirectory() as tmp:
        c = LLMClient(f"{SERVER}/v1", cache_path=Path(tmp) / "c.sqlite")
        t0 = time.monotonic()
        out = c.chat_many(prompts, workers=32, temperature=0.0, max_tokens=512, use_cache=False)
        seconds = time.monotonic() - t0
    record = {
        "measured": time.strftime("%Y-%m-%d"), "model": "Qwen/Qwen3.5-9B", "vllm": "0.19.1",
        "gpu": "1x RTX A5000 24GB", "max_model_len": 8192, "concurrency": 32, "requests": len(out),
        "max_tokens": 512, "mean_prompt_tokens": round(sum(o.prompt_tokens for o in out) / len(out)),
        "mean_completion_tokens": round(sum(o.completion_tokens for o in out) / len(out)),
        "truncated_at_max_tokens": sum(o.finish_reason == "length" for o in out),
        "seconds": round(seconds, 1), "calls_per_minute": round(len(out) / seconds * 60, 1),
        "completion_tokens_per_second": round(sum(o.completion_tokens for o in out) / seconds, 1),
    }  # fmt: skip
    _update_record(**record)
    return f"{record['calls_per_minute']} calls/min at batch 32 (mean {record['mean_completion_tokens']} completion tokens); written to docs/executor_record.json"


CHECKS = [
    Check("sandbox labels every failure kind", sandbox_labels_every_failure_kind),
    Check("network sockets are blocked", network_is_blocked),
    Check("50 APPS reference solutions pass all their tests", reference_solutions_pass, cheap=False),
    Check("50 broken solutions fail with the right label", broken_solutions_get_the_right_label, cheap=False),
    Check("temperature 0 repeats exactly and the repeat is a cache hit", executor_repeats_exactly_and_the_repeat_is_cached, cheap=False),
    Check("batch sensitivity of temperature 0 is measured and recorded", batch_sensitivity_is_measured, cheap=False),
    Check("throughput measured at batch 32", throughput_is_measured, cheap=False),
]

if __name__ == "__main__":
    raise SystemExit(main("p1", CHECKS))
