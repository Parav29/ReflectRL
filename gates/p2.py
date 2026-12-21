"""Gate P2: MapCoder environment.

    python -m gates.p2            # every check; needs data/raw/apps and the executor server running
    python -m gates.p2 --cheap    # hermetic checks only (what CI reruns)

Run 1 fills the cache, run 2 uses a separate, empty cache (a real second run, not a replay), run 3 replays run 1 and must
cost zero executor calls. Runs 1 and 2 resume from their logs after a lost session. Logs: runs/p2/*.jsonl. Measured numbers: docs/mapcoder_record.json.
"""

from __future__ import annotations

import json
import random
import time
from functools import lru_cache
from pathlib import Path

from data.apps_raw import iter_stdin_problems
from envs.mapcoder.env import MapCoderEnv, load_prompts, prompts_sha, validate_record
from envs.mapcoder.reference import run_original
from envs.sandbox.judge import judge
from gates.p1 import _need_server
from gates.runner import ROOT, Check, main
from serving.client import LLMClient

N_PROBLEMS, N_ORIGINAL, MAX_GAP = 100, 30, 0.02
LOG_DIR = ROOT / "runs" / "p2"
RECORD = ROOT / "docs" / "mapcoder_record.json"


@lru_cache(maxsize=1)
def problems() -> list[dict]:
    """100 interview problems (the benchmark's difficulty) from the APPS test split, never one of MAS-PromptBench's
    250 ids, at most 30 tests each to bound judge time. Fixed by seed 0 before anything is run, never by outcome."""
    mpb = json.loads((ROOT / "data" / "mpb_apps_ids.json").read_text())
    excluded = {int(i) for part in ("train", "validation", "test") for i in mpb[part]}
    eligible = [p for p in iter_stdin_problems("test")
                if p["difficulty"] == "interview" and p["id"] not in excluded and 2 <= len(p["inputs"]) <= 30]  # fmt: skip
    return random.Random(0).sample(eligible, N_PROBLEMS)


CACHES = {"run1": "llm-8000.sqlite", "run2": "p2_run2.sqlite", "run3": "llm-8000.sqlite"}  # run 2: its own cache, so it is a real second run


@lru_cache(maxsize=None)
def run(name: str) -> tuple[list[dict], dict]:
    """One full MapCoder run over problems(); returns the records in problem order and this session's call counts.
    Runs 1 and 2 resume: problems already in their log (same prompts) are kept, because Colab sessions end without warning.
    Run 3 never resumes, so its zero-miss count covers every problem."""
    _need_server()
    log = LOG_DIR / f"{name}.jsonl"
    sha = prompts_sha(load_prompts())
    done = {}
    if name != "run3" and log.exists():
        done = {r["problem_id"]: r for r in map(json.loads, log.read_text().splitlines()) if r["prompts_sha"] == sha}
    else:
        log.unlink(missing_ok=True)
    client = LLMClient(cache_path=ROOT / "runs" / "cache" / CACHES[name])
    todo = [p for p in problems() if p["id"] not in done]
    t0 = time.monotonic()
    for r in MapCoderEnv(client).evaluate(load_prompts(), todo, log_path=log):
        done[r["problem_id"]] = r
    stats = {"hits": client.hits, "misses": client.misses, "seconds": round(time.monotonic() - t0), "resumed": len(problems()) - len(todo)}
    return [done[p["id"]] for p in problems()], stats


def pass_at_1(recs: list[dict]) -> float:
    return sum(r["solved"] for r in recs) / len(recs)


def _update_record(**fields) -> None:
    data = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    RECORD.write_text(json.dumps({**data, **fields}, indent=2) + "\n")


# ---------------------------------------------------------------- checks

def prompts_byte_identical() -> str:
    """The diff test: our env and the vendored original, driven by the same fake model through every branch."""
    from tests.test_mapcoder import test_prompts_byte_identical_to_original_through_every_branch as diff_test

    diff_test()
    return "11 prompts (retrieval, 2x planning + verification, 2x coding + 2 debug rounds) identical byte for byte"


def wrapper_matches_original() -> str:
    """Compared where the original does not crash. Where it crashes on malformed XML, our env's lenient fallback
    carries on by design (decisions.md, 2026-12-14), so pass/fail there is ours alone; those are counted, not compared."""
    recs, _ = run("run1")
    client, differ, crashed = LLMClient(), [], 0
    for p, rec in zip(problems()[:N_ORIGINAL], recs):
        ref = run_original(client, p)
        if ref["error"]:
            crashed += 1
            continue
        solved = bool(ref["code"].strip()) and judge(ref["code"], p["inputs"], p["outputs"]).solved
        if solved != rec["solved"]:
            differ.append(f"id {p['id']}: ours {rec['solved']}, original {solved}")
    compared = N_ORIGINAL - crashed
    _update_record(original_crashes=f"{crashed}/{N_ORIGINAL}")
    assert compared >= N_ORIGINAL // 2, f"the original crashed on {crashed}/{N_ORIGINAL}; too few left to compare"
    assert not differ, f"{len(differ)}/{compared} differ: " + "; ".join(differ)
    return (f"same pass/fail on {compared}/{compared} where the original runs; it crashed on {crashed}/{N_ORIGINAL} (malformed XML), "
            f"which our env recovers from. {client.misses} of {client.hits + client.misses} original calls missed our cache")


def two_runs_agree() -> str:
    (r1, s1), (r2, s2) = run("run1"), run("run2")
    a, b = pass_at_1(r1), pass_at_1(r2)
    flips = sum(x["solved"] != y["solved"] for x, y in zip(r1, r2))
    calls = [c for r in r1 for c in r["calls"]]
    _update_record(
        problems=N_PROBLEMS, pass_at_1=[round(a, 3), round(b, 3)], solved_flips=flips,
        mean_pass_rate=[round(sum(r["pass_rate"] for r in rs) / len(rs), 3) for rs in (r1, r2)],
        errors=[sum(bool(r["error"]) for r in rs) for rs in (r1, r2)],
        problems_with_parse_fallbacks=[sum(r["parse_fallbacks"] > 0 for r in rs) for rs in (r1, r2)],
        calls_per_problem=round(len(calls) / N_PROBLEMS, 2),
        calls_by_agent={g: sum(c["agent"] == g for c in calls) for g in sorted({c["agent"] for c in calls})},
        mean_completion_tokens=round(sum(c["completion_tokens"] for c in calls) / len(calls)),
        max_completion_tokens=max(c["completion_tokens"] for c in calls),
        truncated_calls=sum(c["finish_reason"] == "length" for c in calls), uncapped_retries=sum(c["max_tokens"] is None for c in calls),
        run_seconds=[s1["seconds"], s2["seconds"]], fresh_calls=[s1["misses"], s2["misses"]],
    )  # fmt: skip
    gap = abs(a - b)
    assert gap <= MAX_GAP, f"pass@1 {a:.1%} vs {b:.1%}: gap {gap:.1%} > {MAX_GAP:.0%} ({flips} problems flipped)"
    return f"pass@1 {a:.1%} vs {b:.1%} (gap {gap:.1%}, {flips} problems flipped); written to docs/mapcoder_record.json"


def records_validate() -> str:
    n = 0
    for name in ("run1", "run2"):
        for line in (LOG_DIR / f"{name}.jsonl").read_text().splitlines():
            validate_record(json.loads(line))
            n += 1
    assert n == 2 * N_PROBLEMS, f"expected {2 * N_PROBLEMS} records, found {n}"
    return f"{n} records valid"


def rerun_is_free() -> str:
    run("run1")
    recs, stats = run("run3")
    assert stats["misses"] == 0, f"{stats['misses']} executor calls on an unchanged prompt set ({stats['hits']} hits)"
    same = sum(a["solved"] == b["solved"] for a, b in zip(run("run1")[0], recs))
    return f"{stats['hits']} calls, all cache hits; {same}/{N_PROBLEMS} verdicts identical to run 1"


CHECKS = [
    Check("prompts from files are byte-identical to the original inline strings", prompts_byte_identical),
    Check("wrapper and original MapCoder give the same pass/fail on 30 problems", wrapper_matches_original, cheap=False),
    Check("100 APPS problems: two full runs agree within 2 points pass@1", two_runs_agree, cheap=False),
    Check("every trajectory record passes schema validation", records_validate, cheap=False),
    Check("rerunning an unchanged prompt set costs zero executor calls", rerun_is_free, cheap=False),
]

if __name__ == "__main__":
    raise SystemExit(main("p2", CHECKS))
