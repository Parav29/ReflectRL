"""Blame by oracle swap (plan, "Method" step 2; P7).

For each failed problem and each agent a, rerun MapCoder with a's output replaced by an oracle's and check whether the problem
now passes. a's blame score = the share of failures fixed by swapping a alone. Upstream calls are cache hits (same prompts,
same inputs), so a swap costs about one partial run per failure.

An oracle is (agent, input, item) -> output. Oracles here:
  model_oracle(client)    the same role answered by another model behind an LLMClient (cached by the client, so paid once).
                          The plan's oracle is a frontier model; Qwen3.5-9B with thinking on is a free, weaker stand-in.
  reference_coder         the dataset's reference solution as the coding agent's output. Degenerate on its own: a verified
                          reference passes by construction, so it blames coding for almost every failure. Use only as a check.
"""

from __future__ import annotations

from typing import Callable

from envs.mapcoder.env import AGENTS, MapCoderEnv

Oracle = Callable[[str, str, dict], "str | None"]


def model_oracle(client, max_tokens: int | None = 2048) -> Oracle:
    def oracle(agent: str, content: str, item: dict) -> str:
        return client.chat([{"role": "user", "content": content}], max_tokens=max_tokens).text
    return oracle


def reference_coder(agent: str, content: str, item: dict) -> str | None:
    sols = item.get("solutions") or []
    return f"```python\n{sols[0]}\n```" if agent == "coding" and sols else None


def only(agent: str, oracle: Oracle) -> Callable[[str, str, dict], str | None]:
    """Swap this agent's outputs only; every other agent runs as normal."""
    return lambda a, content, item: oracle(a, content, item) if a == agent else None


def blame(make_env: Callable[..., MapCoderEnv], prompts: dict[str, str], failed: list[dict], oracles: dict[str, Oracle]) -> dict:
    """make_env(override=...) -> a MapCoderEnv; failed: the problems the current prompts failed; oracles: agent -> oracle.
    Returns per-agent scores, the problems each swap fixed, and the agent to edit (highest score; ties go to the
    earliest agent in the pipeline, whose fix also changes everything downstream)."""
    assert failed, "blame needs at least one failed problem"
    fixed = {}
    for agent, oracle in oracles.items():
        assert agent in AGENTS, agent
        recs = make_env(override=only(agent, oracle)).evaluate(prompts, failed)
        fixed[agent] = [r["problem_id"] for r in recs if r["solved"]]
    scores = {a: len(ids) / len(failed) for a, ids in fixed.items()}
    target = max(scores, key=lambda a: (scores[a], -AGENTS.index(a)))
    return {"scores": scores, "fixed": fixed, "target": target, "failed": len(failed)}
