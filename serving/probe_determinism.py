"""How reproducible is temperature 0 on the running executor? Prints mismatch counts, changes nothing.

    .venv/bin/python -m serving.probe_determinism [--rounds 3] [--tokens 200]

Three views of the same question: the same prompt run alone twice, the same 32 prompts sent as a batch
several times, and one prompt alone vs inside a batch. Every call bypasses the cache on purpose.
"""

from __future__ import annotations

import argparse

from data.apps_raw import iter_stdin_problems
from serving.client import LLMClient


def prompts(n: int) -> list[list[dict]]:
    out = []
    for p in iter_stdin_problems("train"):
        out.append([{"role": "user", "content": "Solve in Python (stdin/stdout). Code only.\n\n" + p["question"]}])
        if len(out) == n:
            return out
    raise RuntimeError("not enough problems")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=200)
    a = ap.parse_args()
    c = LLMClient(cache_path=None)
    kw = dict(temperature=0.0, max_tokens=a.tokens, use_cache=False)
    ps = prompts(32)

    alone = [c.chat(ps[0], **kw).text for _ in range(2)]
    print(f"same prompt alone, twice:          {'identical' if alone[0] == alone[1] else 'DIFFERENT'}")

    batches = [[x.text for x in c.chat_many(ps, **kw)] for _ in range(a.rounds)]
    for i in range(1, a.rounds):
        d = sum(x != y for x, y in zip(batches[0], batches[i]))
        print(f"batch of 32, round 1 vs round {i + 1}:   {d}/32 prompts differ")
    print(f"prompt 0 alone vs in a batch:      {'identical' if alone[0] == batches[0][0] else 'DIFFERENT'}")


if __name__ == "__main__":
    main()
