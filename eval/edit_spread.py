"""Edit-spread test (Q2 follow-up, chosen by the user 2026-12-21): do net-positive prompt edits exist for the QA team, and on which executor?

    python -m eval.edit_spread http://127.0.0.1:8000/v1 http://127.0.0.1:8001/v1     # 1.5B and 3B executors, run in parallel

12 edits, all fixed before scoring: 6 hand-written (prompts/qa_hand_edit/<agent>[_x].md) and 6 from the untrained 1.5B editor
(2 per agent, each shown failures from an 8-question train batch; the editor is the first URL's server). Every edit is scored against
the base prompts on the same 300 dev questions, on every executor.

Decision rule, fixed before the run:
  - signal: some edit's gain beats zero at Bonferroni alpha 0.05/12 (its 99.6% paired-bootstrap interval excludes 0);
  - spread: the SD of the 12 measured gains exceeds the typical SE of one gain, i.e. edits really differ, which is what GRPO ranks.
Output: runs/edit_spread/{edits.json, result.json}.
"""

from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, pstdev

from data.hotpot import load, split
from editor.optimize import client_proposer
from editor.prompt_template import parse_edit, render_editor_input
from envs.qa.team import AGENTS, TEAM, QATeam, load_prompts
from eval.stats import bootstrap_ci
from serving.client import LLMClient

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "edit_spread"
N = 300
ALPHA = 0.05 / 12


def make_edits(editor_url: str) -> dict[str, tuple[str, str]]:
    """name -> (agent, prompt). Written to edits.json first, and reused if it exists, so the edits never change between executors or reruns."""
    path = OUT / "edits.json"
    if path.exists():
        return {k: tuple(v) for k, v in json.loads(path.read_text()).items()}
    edits = {}
    for f in sorted((ROOT / "prompts" / "qa_hand_edit").glob("*.md")):
        edits[f"hand:{f.stem}"] = (f.stem.split("_")[0], f.read_text())
    client = LLMClient(base_url=editor_url)
    base, train = load_prompts(), split("train")
    propose = client_proposer(client, temperature=0.7, max_tokens=1024, seed=0)
    for agent in AGENTS:
        made = 0
        for attempt in range(8):  # an unparseable edit is skipped: the untrained editor sometimes drops the <prompt> tags
            fb = random.Random(f"spread:{agent}:{attempt}").sample(train, 8)
            failed = [r for r in QATeam(client, workers=8).evaluate(base, fb) if not r["solved"]]
            edit = parse_edit(agent, propose(agent, render_editor_input(agent, base[agent], failed, blame=0.0, team=TEAM)), TEAM)
            if edit:
                edits[f"editor:{agent}_{made}"] = (agent, edit)
                made += 1
            if made == 2:
                break
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(edits, indent=2) + "\n")
    return edits


def score(url: str, edits: dict[str, tuple[str, str]]) -> dict:
    items, types = split("dev")[:N], {k: v["type"] for k, v in load().items()}
    team, base_prompts = QATeam(LLMClient(base_url=url), workers=32), load_prompts()
    base = team.evaluate(base_prompts, items)
    out = {"base_f1": mean(r["f1"] for r in base), "edits": {}}
    for name, (agent, prompt) in edits.items():
        new = team.evaluate({**base_prompts, agent: prompt}, items)
        diffs = [b["f1"] - a["f1"] for a, b in zip(base, new)]
        d, lo, hi = bootstrap_ci(diffs, alpha=ALPHA)
        by_type = {t: round(mean(x for x, r in zip(diffs, base) if types[r["problem_id"]] == t), 3) for t in ("bridge", "comparison")}
        out["edits"][name] = {"agent": agent, "gain": round(d, 4), "ci_bonferroni": [round(lo, 4), round(hi, 4)],
                              "se": round(pstdev(diffs) / len(diffs) ** 0.5, 4), "changed": sum(x != 0 for x in diffs),
                              "by_type": by_type, "significant": lo > 0 or hi < 0}  # fmt: skip
    gains = [e["gain"] for e in out["edits"].values()]
    out["gain_sd_across_edits"], out["mean_se"] = round(pstdev(gains), 4), round(mean(e["se"] for e in out["edits"].values()), 4)
    out["signal"] = any(e["significant"] and e["gain"] > 0 for e in out["edits"].values())
    out["spread"] = out["gain_sd_across_edits"] > out["mean_se"]
    return out


def main(urls: list[str]) -> None:
    edits = make_edits(urls[0])
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        results = dict(zip(urls, pool.map(lambda u: score(u, edits), urls)))
    (OUT / "result.json").write_text(json.dumps(results, indent=2) + "\n")
    for url, r in results.items():
        print(f"\n{url}: base F1 {r['base_f1']:.3f} | signal={r['signal']} spread={r['spread']} "
              f"(SD of gains {r['gain_sd_across_edits']}, mean SE {r['mean_se']})")
        for name, e in sorted(r["edits"].items(), key=lambda kv: -kv[1]["gain"]):
            print(f"  {name:22s} {e['gain']:+.3f} [{e['ci_bonferroni'][0]:+.3f}, {e['ci_bonferroni'][1]:+.3f}] "
                  f"changed {e['changed']:3d} {e['by_type']}{'  *' if e['significant'] else ''}")


if __name__ == "__main__":
    main(sys.argv[1:])
