"""Reward arithmetic, edit parsing and the batch draw (P6 checks that need no model)."""

import random

from editor.prompt_template import REQUIRED, parse_edit, render_editor_input
from editor.reward import RewardWeights, draw_batches, length, regression, reward
from envs.mapcoder.env import AGENTS, load_prompts


def recs(rates):
    return [{"problem_id": i, "pass_rate": r, "solved": r == 1.0} for i, r in enumerate(rates)]


def test_unchanged_prompt_scores_zero():
    p = load_prompts()["coding"]
    assert reward(recs([1, 0.5, 0]), recs([1, 0.5, 0]), p, p)["reward"] == 0.0


def test_worse_prompt_is_negative_and_regression_pulls_down():
    p = load_prompts()["coding"]
    old, new = recs([1, 1, 0, 0]), recs([0, 1, 1, 1])  # gains on 2, breaks 1 of 2 solved
    r = reward(old, new, p, p)
    assert r["gain"] == 0.25 and r["regression"] == 0.5 and r["reward"] == 0.25 - 0.5 * 0.5
    assert reward(recs([1, 1]), recs([0, 0]), p, p)["reward"] < 0


def test_length_and_format_penalties():
    p = load_prompts()["coding"]
    long = p + " pad" * (length(p))  # about 2x the original, over L = 1.5x
    r = reward(recs([0.5]), recs([0.5]), long, p)
    assert r["over_length"] > 0 and r["reward"] < 0
    assert reward(recs([0.5]), None, None, p) == {"reward": -1.0, "gain": 0.0, "regression": 0.0, "over_length": 0, "bad_format": True}
    assert reward(recs([0.5]), None, None, p, RewardWeights(fmt=2.0))["reward"] == -2.0


def test_regression_needs_same_problems():
    assert regression(recs([0, 0]), recs([1, 1])) == 0.0


def test_parse_edit():
    good = "diagnosis: misses edge cases\n<prompt>\nSolve {problem} using {planning}. Mind n=0.\n</prompt>"
    assert parse_edit("coding", good) == "Solve {problem} using {planning}. Mind n=0."
    assert parse_edit("coding", "no tags") is None
    assert parse_edit("coding", "<prompt>   </prompt>") is None
    assert parse_edit("coding", "<prompt>Solve {problem}.</prompt>") is None  # dropped {planning}
    quoted = "I will write <prompt>x</prompt> tags.\n<prompt>{problem} {planning} v2</prompt>"
    assert parse_edit("coding", quoted) == "{problem} {planning} v2"


def test_original_prompts_keep_required_placeholders():
    prompts = load_prompts()
    for agent in AGENTS:
        assert parse_edit(agent, f"<prompt>{prompts[agent]}</prompt>") == prompts[agent].strip("\n"), agent


def test_editor_input_shows_agent_io_and_verdict():
    rec = {"calls": [{"agent": "coding", "input": "IN" * 2000, "output": "OUT"}], "verdict": {"passed": 1, "total": 5, "status": "wrong_answer"}}
    text = render_editor_input("coding", load_prompts()["coding"], [rec] * 6, 0.25)
    assert text.count("<failure ") == 4 and "1/5 hidden tests passed (wrong_answer)" in text and "[...]" in text
    assert "{problem}" in text and "0.25" in text


def test_batches_never_share_a_problem():
    rng, ids = random.Random(0), list(range(500))
    for _ in range(1000):
        fb, rw = draw_batches(ids, rng)
        assert len(fb) == 8 and len(rw) == 16 and not set(fb) & set(rw)
