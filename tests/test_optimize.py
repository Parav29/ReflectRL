"""The optimization loop accepts an improving edit, rejects junk, respects the budget, and deploys only on a validation gain."""

from editor.optimize import optimize
from envs.mapcoder.env import load_prompts
from tests.test_grpo import PROBLEMS, FakeEnv


def test_improving_editor_is_deployed(tmp_path):
    seeds = load_prompts()
    propose = lambda agent, text: f"<prompt>{seeds[agent]}\nBe careful.</prompt>"  # noqa: E731
    out = optimize(FakeEnv(), seeds, PROBLEMS, PROBLEMS[:10], propose, budget=100, log_path=tmp_path / "log.jsonl")
    assert out["deployed"] and out["accepted"] >= 1 and out["rollouts"] <= 100
    assert out["val"]["optimized"] > out["val"]["seeds"]


def test_junk_editor_keeps_the_seeds():
    seeds = load_prompts()
    out = optimize(FakeEnv(), seeds, PROBLEMS, PROBLEMS[:10], lambda a, t: "no tags", budget=100)
    assert not out["deployed"] and out["prompts"] == seeds and out["accepted"] == 0
