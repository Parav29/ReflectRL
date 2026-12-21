"""The MapCoder adapter speaks MAS-PromptBench's adapter interface (no MAS-PromptBench install needed)."""

import pytest

from envs.mapcoder.env import AGENTS, load_prompts
from mpb.mapcoder_adapter import MapCoderAPPSAdapter, to_problem


class RecordingEnv:
    def __init__(self):
        self.seen = None

    def run_problem(self, prompts, problem):
        self.seen = (dict(prompts), problem)
        return {"code": "print(1)", "calls": [{"agent": "coding", "input": "IN", "output": "OUT"}]}


INSTANCE = {"id": "42", "problem": "Read n.", "input_output": {"inputs": ["1\n"], "outputs": ["1\n"]}}


def test_interface_and_seed_prompts():
    a = MapCoderAPPSAdapter(RecordingEnv())
    assert a.roles() == list(AGENTS) and all(a.get_prompt(r) == load_prompts()[r] for r in AGENTS)
    for name in ("roles", "get_prompt", "set_prompt", "reset", "run_example", "format_role_trace"):
        assert callable(getattr(a, name))


def test_run_example_uses_current_prompts_and_returns_fenced_code():
    env = RecordingEnv()
    a = MapCoderAPPSAdapter(env)
    a.set_prompt("coding", "new {problem} {planning}")
    out = a.run_example({"task_instance": INSTANCE})
    assert env.seen[0]["coding"] == "new {problem} {planning}" and env.seen[1] == to_problem(INSTANCE)
    assert out["model_output"] == "```python\nprint(1)\n```"
    assert "IN" in a.format_role_trace("coding", out) and "not reached" in a.format_role_trace("debugging", out)


def test_call_based_problems_are_refused():
    with pytest.raises(AssertionError):
        to_problem({**INSTANCE, "input_output": {"inputs": [], "outputs": [], "fn_name": "f"}})
