"""Blame for the QA team without a frontier oracle (plan.md, "Choosing the agent").

For each failed question (not exact match) and each agent, rerun the team with only that agent's output resampled, K seeds at
temperature 0.7, everything upstream fixed, twice: from a neutral prompt (just the agent's role, `envs.qa.team.TEAM`) and from the agent's
current prompt. A failure counts as fixed if any resample fixes it.
Blame score = share fixed by neutral resamples - share fixed by current-prompt resamples: the part of the fix owed to the prompt, not to
luck. Without the second term an upstream agent wins by lottery: resampling the Decomposer reruns everything after it, and some reruns
land on the answer whatever the prompt (Q3 on Kaggle, 2026-12-21: a broken Answerer was blamed on the Decomposer, 0.23 vs 0.15).
The target is the highest score; ties go to the earliest agent, whose fix also changes everything downstream.

Why a neutral prompt, and the same oracle for every agent: resampling the agent's *current* prompt can never fix a prompt that is
broken, and a gold oracle for one agent only (HotpotQA's supporting sentences for the Selector) would fix more than any resample and
pull blame toward that agent. Tried and dropped on 2026-12-20, before any live run.
"""

from __future__ import annotations

from envs.qa.team import AGENTS, MAX_TOKENS, TEAM, QATeam

K = 2  # resamples per agent; each costs a partial team run per failure
TEMPERATURE = 0.7


def neutral_prompt(agent: str) -> str:
    return f"You are the {agent} in {TEAM.description}. You {TEAM.roles[agent]}."


def oracle(agent: str, client, seed: int, neutral: bool = True):
    """An override that replaces `agent`'s output only, with a seeded resample from the neutral prompt or from its current one."""
    def override(a: str, user: str, item: dict, prompts: dict) -> str | None:
        if a != agent:
            return None
        msgs = [{"role": "system", "content": neutral_prompt(agent) if neutral else prompts[agent]}, {"role": "user", "content": user}]
        return client.chat(msgs, temperature=TEMPERATURE, max_tokens=MAX_TOKENS[agent], seed=seed).text
    return override


def blame(client, prompts: dict[str, str], failed_items: list[dict], k: int = K, workers: int = 4) -> dict:
    """failed_items: the questions (dataset items) the current prompts got wrong."""
    assert failed_items, "blame needs at least one failed question"
    fixed, luck = {}, {}
    for agent in AGENTS:
        for neutral, into in ((True, fixed), (False, luck)):
            ids = set()
            for seed in range(k):
                team = QATeam(client, workers=workers, override=oracle(agent, client, seed, neutral))
                ids |= {r["problem_id"] for r in team.evaluate(prompts, failed_items) if r["solved"]}
            into[agent] = sorted(ids)
    n = len(failed_items)
    scores = {a: (len(fixed[a]) - len(luck[a])) / n for a in AGENTS}
    target = max(AGENTS, key=lambda a: (scores[a], -AGENTS.index(a)))
    return {"scores": scores, "fixed": fixed, "luck": luck, "target": target, "failed": n}


def chooser(client, by_id: dict[str, dict], k: int = K, workers: int = 4):
    """For editor/optimize.py's choose_agent: (agent, blame score) from the feedback batch's failures."""
    def choose(prompts: dict[str, str], failed_records: list[dict]):
        if not failed_records:
            return AGENTS[0], 0.0
        out = blame(client, prompts, [by_id[r["problem_id"]] for r in failed_records], k=k, workers=workers)
        return out["target"], out["scores"][out["target"]]
    return choose
