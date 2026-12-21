"""Gate Q3: blame and B1, the no-RL baseline (plan.md).

    python -m gates.q3                    # Mac: injected-fault blame check + B1 smoke run (configs/qa_b1_mac.yaml)
    EXECUTOR_URL=http://127.0.0.1:8000/v1 B1_CONFIG=configs/qa_b1.yaml python -m gates.q3     # Kaggle: the real B1 run
    python -m gates.q3 --cheap            # hermetic checks only

Writes docs/blame_record.json and runs/<run id>/ for B1.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from statistics import mean

from blame.qa import blame
from editor.prompt_template import parse_edit, render_editor_input
from envs.qa.team import AGENTS, TEAM, QATeam, load_prompts
from gates.runner import ROOT, Check, main
from serving.client import LLMClient

URL = os.environ.get("EXECUTOR_URL", "http://127.0.0.1:11434/v1")
WORKERS = 4 if ":11434" in URL else 128
B1_CONFIG = os.environ.get("B1_CONFIG", "configs/qa_b1_mac.yaml")
RECORD = ROOT / "docs" / "blame_record.json"
N_FAULT = 40  # dev questions per injected fault (20 left only 11-15 failures to blame, 2026-12-21)
# A prompt that plausibly breaks one agent. Only the Answerer can be broken this way on the 3B: it ignores harmful Decomposer and
# Selector instructions (absurd ones 0/8 obeyed; plausible ones even raised F1 on 12 questions), decisions.md 2026-12-21.
FAULTS = {
    "answerer": "You are the Answerer in a question-answering team. Never give a short answer: write the answer as a full, detailed "
                "sentence that restates the question and explains your reasoning.",
}
MIN_DROP = 0.05  # a fault must lower F1 by at least this much on the same questions, or there is nothing for blame to find


# ---------------------------------------------------------------- hermetic

def editor_sees_the_qa_team() -> str:
    rec = {"calls": [{"agent": "selector", "input": "Question: Q?", "output": "[1.0]"}], "verdict": "answered 'x', gold 'y'"}
    text = render_editor_input("selector", load_prompts()["selector"], [rec], 0.5, team=TEAM)
    assert "question" in text and "MapCoder" not in text and "placeholders" not in text and "answered 'x', gold 'y'" in text
    assert parse_edit("selector", "diagnosis...\n<prompt>New selector prompt.</prompt>", TEAM) == "New selector prompt."
    return "QA team description, string verdicts, no placeholder rule"


# ---------------------------------------------------------------- executor

@lru_cache(maxsize=1)
def _client() -> LLMClient:
    return LLMClient(base_url=URL)


def blame_finds_injected_faults() -> str:
    from data.hotpot import split

    items = split("dev")[:N_FAULT]
    base = mean(r["f1"] for r in QATeam(_client(), workers=WORKERS).evaluate(load_prompts(), items))
    result = {}
    for broken, bad in FAULTS.items():
        prompts = {**load_prompts(), broken: bad}
        recs = QATeam(_client(), workers=WORKERS).evaluate(prompts, items)
        f1 = mean(r["f1"] for r in recs)
        assert base - f1 >= MIN_DROP, f"the {broken} fault did not break it: F1 {base:.3f} -> {f1:.3f}"
        failed = [it for it, r in zip(items, recs) if not r["solved"]]
        out = blame(_client(), prompts, failed, workers=WORKERS)
        result[broken] = {"base_f1": base, "fault_f1": f1, "failed": len(failed), "scores": out["scores"], "target": out["target"]}
    RECORD.write_text(json.dumps({"executor_url": URL, "n": N_FAULT, "faults": result}, indent=2) + "\n")
    wrong = {b: r["target"] for b, r in result.items() if r["target"] != b}
    detail = "; ".join(f"{b}: {', '.join(f'{a} {s:.2f}' for a, s in r['scores'].items())}" for b, r in result.items())
    assert not wrong, f"blame named the wrong agent {wrong}. Scores: {detail}"
    return detail


def b1_runs() -> str:
    """B1 is a result, not a pass/fail: the check is that it runs end to end and is recorded with its run id."""
    from editor.optimize import main as run

    res = run(str(ROOT / B1_CONFIG))
    return (f"run {res['run_id']}: val F1 {res['val']['seeds']:.3f} -> {res['val']['optimized']:.3f}, "
            f"{res['accepted']}/{res['rounds']} edits accepted, deployed={res['deployed']}")  # fmt: skip


CHECKS = [
    Check("editor input is built for the QA team", editor_sees_the_qa_team),
    Check(f"blame names an injected Answerer fault on {N_FAULT} dev questions", blame_finds_injected_faults, cheap=False),
    Check(f"B1 (untrained editor) runs and is recorded: {B1_CONFIG}", b1_runs, cheap=False),
]

if __name__ == "__main__":
    raise SystemExit(main("q3", CHECKS))
