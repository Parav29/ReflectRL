"""The multi-hop QA team (plan.md): Decomposer -> Selector -> Answerer, 3 executor calls per question.

The editable part of each agent is its system prompt (prompts/qa/<agent>.md). The user message, including the output format the
parser needs, is fixed code: an edit can change how an agent works, not break the plumbing.

Records match the MapCoder env's, so editor/, eval/ and blame/ work unchanged: pass_rate = answer F1 (the partial-credit reward),
solved = exact match.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from editor.prompt_template import Team
from serving.client import LLMClient

ROOT = Path(__file__).resolve().parent.parent.parent
PROMPT_DIR = ROOT / "prompts" / "qa"
AGENTS = ("decomposer", "selector", "answerer")
MAX_TOKENS = {"decomposer": 160, "selector": 160, "answerer": 320}
MAX_SUBQ = 3
TEAM = Team(
    "a multi-agent team that answers multi-hop questions from 10 Wikipedia paragraphs (2 relevant, 8 distractors)",
    {"decomposer": "breaks the question into 1-3 sub-questions that lead to the answer",
     "selector": "picks the sentences, from the numbered paragraphs, that hold the facts needed",
     "answerer": "reasons over the selected sentences and writes the short final answer"},
    {a: () for a in AGENTS},  # output formats are fixed code, so an edited prompt has no placeholders to keep
)  # fmt: skip


def load_prompts(prompt_dir: Path = PROMPT_DIR) -> dict[str, str]:
    return {a: (prompt_dir / f"{a}.md").read_text() for a in AGENTS}


def prompts_sha(prompts: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- fixed messages and parsers

def decomposer_input(item: dict) -> str:
    return (f"Question: {item['question']}\n\n"
            f"Write 1 to {MAX_SUBQ} sub-questions, one per line, each ending with '?'. Nothing else.")  # fmt: skip


def parse_subquestions(text: str, question: str) -> list[str]:
    subs = [re.sub(r"^\s*(?:[-*•]|\d+[.):]|Sub-question\s*\d*:?)\s*", "", l).strip() for l in text.splitlines()]
    subs = [s for s in subs if s.endswith("?")][:MAX_SUBQ]
    return subs or [question]  # nothing parseable: the question itself is the only sub-question


def numbered_paragraphs(item: dict) -> str:
    out = []
    for p, (title, sents) in enumerate(item["paragraphs"], 1):
        out.append(f"[{p}] {title}")
        out += [f"  [{p}.{s}] {sent.strip()}" for s, sent in enumerate(sents)]
    return "\n".join(out)


def selector_input(item: dict, subs: list[str]) -> str:
    return (f"Question: {item['question']}\nSub-questions:\n" + "\n".join(f"- {s}" for s in subs) +
            f"\n\nParagraphs:\n{numbered_paragraphs(item)}\n\n"
            "List the ids of the sentences you select, like [3.0] [7.2], on one line. Nothing else.")  # fmt: skip


def parse_selection(text: str, item: dict) -> list[tuple[int, int]]:
    """(paragraph index, sentence index), 0-based, in order, valid ids only."""
    seen = []
    for p, s in re.findall(r"(\d+)\.(\d+)", text):
        p, s = int(p) - 1, int(s)
        if 0 <= p < len(item["paragraphs"]) and s < len(item["paragraphs"][p][1]) and (p, s) not in seen:
            seen.append((p, s))
    return seen


def answerer_input(item: dict, subs: list[str], sel: list[tuple[int, int]]) -> str:
    ev = [f"- ({item['paragraphs'][p][0]}) {item['paragraphs'][p][1][s].strip()}" for p, s in sel] or ["(no evidence selected)"]
    return (f"Question: {item['question']}\nSub-questions:\n" + "\n".join(f"- {s}" for s in subs) +
            "\n\nEvidence:\n" + "\n".join(ev) +
            "\n\nEnd your reply with one line of the form 'Answer: <short answer>'.")  # fmt: skip


def parse_answer(text: str) -> str:
    hits = re.findall(r"answer\s*:\s*(.+)", text, flags=re.I)
    ans = hits[-1] if hits else next((l for l in reversed(text.strip().splitlines()) if l.strip()), "")
    return ans.strip().strip("*").strip()


# ---------------------------------------------------------------- scoring (HotpotQA's official answer metric)

def normalize(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred), normalize(gold)
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        if p != g:
            return 0.0
    pt, gt = p.split(), g.split()
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(pt), common / len(gt)
    return 2 * prec * rec / (prec + rec)


def sp_f1(sel: list[tuple[int, int]], item: dict) -> float:
    """Supporting-fact F1 of the Selector against HotpotQA's labels."""
    pred = {(item["paragraphs"][p][0], s) for p, s in sel}
    gold = {(t, i) for t, i in item["supporting"]}
    tp = len(pred & gold)
    return 0.0 if tp == 0 else 2 * tp / (len(pred) + len(gold))


# ---------------------------------------------------------------- the team

class QATeam:
    team = TEAM
    seed_prompts = staticmethod(load_prompts)

    def __init__(self, client: LLMClient, workers: int = 4, override=None):
        """override(agent, user message, item, prompts) -> output used instead of the model's, or None (blame uses it)."""
        self.client, self.workers, self.override = client, workers, override

    def _call(self, agent: str, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.client.chat(msgs, temperature=0.0, max_tokens=MAX_TOKENS[agent]).text

    def solve(self, prompts: dict[str, str], item: dict) -> dict:
        calls = []

        def call(agent: str, user: str) -> str:
            forced = self.override(agent, user, item, prompts) if self.override else None
            out = forced if forced is not None else self._call(agent, prompts[agent], user)
            calls.append({"agent": agent, "input": user, "output": out, "override": forced is not None})
            return out

        subs = parse_subquestions(call("decomposer", decomposer_input(item)), item["question"])
        sel = parse_selection(call("selector", selector_input(item, subs)), item)
        pred = parse_answer(call("answerer", answerer_input(item, subs, sel)))
        score = f1(pred, item["answer"])
        return {
            "problem_id": item["id"], "prompts_sha": prompts_sha(prompts), "calls": calls,
            "subquestions": subs, "selected": sel, "answer": pred, "gold": item["answer"],
            "f1": score, "em": float(normalize(pred) == normalize(item["answer"])), "sp_f1": sp_f1(sel, item),
            "pass_rate": score, "solved": normalize(pred) == normalize(item["answer"]),
            "verdict": f"answered {pred!r}, gold {item['answer']!r}",
        }  # fmt: skip

    def evaluate(self, prompts: dict[str, str], problems: list[dict], log_path: Path | None = None) -> list[dict]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            recs = list(pool.map(lambda it: self.solve(prompts, it), problems))
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in recs)
        return recs
