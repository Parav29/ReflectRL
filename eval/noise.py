"""Noise floor (P5): how much does the reward move when nothing changed?

For an unchanged prompt the reward should be 0; what it actually is, over fresh executor runs, is the noise every real edit
must beat. Each repeat scores the base prompts twice on the same batch with two separate caches (so both are fresh runs, not
replays) and records the difference. Done on `n` random batches of 16 and of 32 training problems, plus `n` reruns of one fixed
batch. Results resume from runs/noise/<name>.jsonl, because Colab sessions die.

    python -m eval.noise            # writes runs/noise/summary.json
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean, pstdev

from editor.reward import mean_pass_rate
from envs.mapcoder.env import MapCoderEnv, load_prompts
from serving.client import LLMClient

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "noise"


def score(problems: list[dict], cache: str) -> float:
    env = MapCoderEnv(LLMClient(cache_path=ROOT / "runs" / "cache" / f"noise_{cache}.sqlite"))
    return mean_pass_rate(env.evaluate(load_prompts(), problems))


def measure(train: list[dict], *, n: int = 10, sizes=(16, 32), seed: int = 0) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "repeats.jsonl"
    done = {(r["kind"], r["k"]): r for r in map(json.loads, log.read_text().splitlines())} if log.exists() else {}
    rng = random.Random(seed)
    jobs = [(f"random{s}", k, rng.sample(train, s)) for s in sizes for k in range(n)]
    fixed = random.Random(seed + 1).sample(train, sizes[0])
    jobs += [("fixed", k, fixed) for k in range(n)]
    for kind, k, probs in jobs:
        if (kind, k) in done:
            continue
        a, b = score(probs, f"{kind}_{k}_a"), score(probs, f"{kind}_{k}_b")
        done[(kind, k)] = rec = {"kind": kind, "k": k, "a": a, "b": b, "diff": b - a}
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    summary = {}
    for kind in dict.fromkeys(kind for kind, _, _ in jobs):
        diffs = [r["diff"] for (kd, _), r in done.items() if kd == kind]
        summary[kind] = {"n": len(diffs), "std_reward_unchanged": round(pstdev(diffs), 4), "mean": round(mean(diffs), 4)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


if __name__ == "__main__":
    from data.splits import load_problems

    print(json.dumps(measure(load_problems("train")), indent=1))
