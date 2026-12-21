"""Inference-time prompt optimization with any editor: a GEPA-style reflective hill-climb.

Not GEPA itself (no Pareto frontier, no merges); GEPA proper runs through MAS-PromptBench (P4). This loop is how an editor is
*used*: the untrained small editor (R1), Qwen3.5-9B with thinking as reflector, a frontier API, and the RL-trained editor all
plug in as `propose`, so they are compared under one procedure and one rollout budget.

Each round: run the current prompts on a feedback batch, pick an agent (round robin or blame), ask the editor for an edit,
score it against the current prompts on a disjoint reward batch with the training reward (editor/reward.py), accept it if
the reward is positive. At the end the best prompt set is deployed only if it strictly beats the seeds on validation, as
in MAS-PromptBench's run protocol. A rollout = one problem run through MapCoder.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable

from editor.prompt_template import MAPCODER, parse_edit, render_editor_input
from editor.reward import RewardWeights, draw_batches, mean_pass_rate, reward

Propose = Callable[[str, str], str]  # (agent, editor input) -> raw editor output


def client_proposer(client, *, temperature: float = 0.7, max_tokens: int = 3072, seed: int = 0) -> Propose:
    """An editor behind an LLMClient (vLLM or any OpenAI-compatible endpoint). Seeded per call, so reruns hit the cache."""
    calls = iter(range(10**9))

    def propose(agent: str, text: str) -> str:
        return client.chat([{"role": "user", "content": text}], temperature=temperature, max_tokens=max_tokens,
                           seed=seed * 1_000_003 + next(calls)).text  # fmt: skip

    return propose


def optimize(env, seeds: dict[str, str], train: list[dict], val: list[dict], propose: Propose, *, budget: int = 600,
             feedback: int = 8, reward_batch: int = 16, seed: int = 0, choose_agent: Callable | None = None,
             weights: RewardWeights = RewardWeights(), log_path: Path | None = None) -> dict:  # fmt: skip
    """Returns {"prompts": deployed prompt set, "deployed": bool, "val": {...}, "rollouts": n, "accepted": n}."""
    team = getattr(env, "team", MAPCODER)
    rng = random.Random(seed)
    by_id = {p["id"]: p for p in train}
    current, rollouts, rnd, accepted = dict(seeds), 0, 0, 0
    per_round = feedback + 2 * reward_batch
    while rollouts + per_round <= budget:
        fb_ids, rw_ids = draw_batches(sorted(by_id), rng, feedback, reward_batch)
        recs = env.evaluate(current, [by_id[i] for i in fb_ids])
        failed = [r for r in recs if not r["solved"]]
        pick = choose_agent(current, failed) if choose_agent else team.agents[rnd % len(team.agents)]
        agent, blame_score = pick if isinstance(pick, tuple) else (pick, 0.0)  # choose_agent may return (agent, blame score)
        out = propose(agent, render_editor_input(agent, current[agent], failed, blame=blame_score, team=team))
        edit = parse_edit(agent, out, team)
        reward_probs = [by_id[i] for i in rw_ids]
        old = env.evaluate(current, reward_probs)
        new = env.evaluate({**current, agent: edit}, reward_probs) if edit is not None else None
        r = reward(old, new, edit, seeds[agent], weights)
        rollouts += feedback + reward_batch + (reward_batch if new is not None else 0)
        if r["reward"] > 0:
            current[agent], accepted = edit, accepted + 1
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps({"round": rnd, "agent": agent, **r, "accepted": r["reward"] > 0, "rollouts": rollouts}) + "\n")
        rnd += 1
    base, final = mean_pass_rate(env.evaluate(seeds, val)), mean_pass_rate(env.evaluate(current, val))
    deployed = final > base  # MAS-PromptBench: deploy only if strictly better than the seeds on validation
    return {"prompts": current if deployed else dict(seeds), "deployed": deployed, "val": {"seeds": base, "optimized": final},
            "rollouts": rollouts, "accepted": accepted, "rounds": rnd}  # fmt: skip


def main(config_path: str) -> dict:
    """Run the loop on the QA team from a config: python -m editor.optimize configs/qa_b1.yaml. Writes runs/<run id>/.
    The executor URL comes from EXECUTOR_URL (default Ollama on the Mac); the config names the backend, so Mac and Kaggle runs
    get different run ids and are never mixed."""
    import os

    from blame.qa import chooser
    from common.config import load_config
    from data.hotpot import split
    from envs.qa.team import QATeam, load_prompts
    from serving.client import LLMClient

    cfg = load_config(config_path)
    c, url = cfg.data, os.environ.get("EXECUTOR_URL", "http://127.0.0.1:11434/v1")
    assert (":11434" in url) == (c["backend"] == "ollama"), f"config is for {c['backend']}, EXECUTOR_URL is {url}"
    out = Path("runs") / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(c, indent=2) + "\n")
    client = LLMClient(base_url=url)
    ed, op, rw = c["editor"], c["optimize"], c.get("reward", {})
    editor_client = LLMClient(base_url=ed.get("base_url", url), model=ed.get("served_name", "executor"))
    train = split("train")
    val = split(c["val"]["split"])[: c["val"]["n"]]
    by_id = {p["id"]: p for p in train}
    choose = chooser(client, by_id, k=op.get("blame_k", 2), workers=op.get("workers", 4)) if op.get("choose") == "blame" else None
    res = optimize(QATeam(client, workers=op.get("workers", 4)), load_prompts(), train, val,
                   client_proposer(editor_client, temperature=ed.get("temperature", 0.7), max_tokens=ed.get("max_tokens", 1024),
                                   seed=c.get("seed", 0)),
                   budget=op["budget"], feedback=op["feedback"], reward_batch=op["reward_batch"], seed=c.get("seed", 0),
                   choose_agent=choose, weights=RewardWeights(**rw), log_path=out / "rounds.jsonl")  # fmt: skip
    (out / "result.json").write_text(json.dumps({"run_id": cfg.run_id, "name": c.get("name"), **res}, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("val", "deployed", "accepted", "rounds", "rollouts")}))
    return {"run_id": cfg.run_id, **res}


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
