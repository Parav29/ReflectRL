"""Gate Q1: the executor (Qwen2.5-3B-Instruct, fp16; 1.5B until 2026-12-21) behind serving/client.py, on the Mac (Ollama) and on Kaggle (vLLM).

    python -m gates.q1            # needs the server: Ollama with the `executor` model (serving/ollama/Modelfile), or
    EXECUTOR_URL=http://127.0.0.1:8000/v1 python -m gates.q1     # vLLM (serving/launch_executor.sh)
    python -m gates.q1 --cheap    # hermetic checks only (what CI reruns)

Writes docs/executor_record_<backend>.json (speed, the 20 answers). Run on both backends to see how often they agree.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import requests

from gates.runner import ROOT, Check, main
from serving.client import LLMClient

URL = os.environ.get("EXECUTOR_URL", "http://127.0.0.1:11434/v1")
BACKEND = "ollama" if ":11434" in URL else "vllm"
RECORD_DIR = ROOT / "docs"
MODELFILE = ROOT / "serving" / "ollama" / "Modelfile"
QUESTIONS = [  # short-answer, multi-hop flavoured; fixed so both backends answer the same 20
    "Which city is the capital of the country where the Eiffel Tower stands?",
    "Who wrote the novel that the film 'The Shawshank Redemption' is based on?",
    "In which country was the founder of Microsoft who co-founded it with Paul Allen born?",
    "What is the chemical symbol of the element named after Marie Curie's homeland?",
    "Which ocean lies between Africa and Australia?",
    "Who was the US president when the Apollo 11 landing happened?",
    "What language is mainly spoken in the country whose capital is Brasilia?",
    "Which planet is known as the Red Planet, and how many moons does it have?",
    "Which composer wrote the opera 'The Magic Flute', and in which city was he born?",
    "What is the largest city of the US state whose capital is Albany?",
    "Who painted the Mona Lisa, and in which museum is it displayed?",
    "Which river flows through the capital of Egypt?",
    "What sport is played at Wimbledon?",
    "Which company makes the iPhone, and who co-founded it with Steve Wozniak?",
    "In what year did the Berlin Wall fall?",
    "Which mountain range contains Mount Everest?",
    "Who discovered penicillin?",
    "What currency is used in the country that hosted the 2002 FIFA World Cup final?",
    "Which author created Sherlock Holmes?",
    "What is the official language of the country where the city of Porto is located?",
]
SYSTEM = "Answer with a short phrase only."


def _msgs(q: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]


@lru_cache(maxsize=1)
def _client() -> LLMClient:
    return LLMClient(base_url=URL, cache_path=None)


# ---------------------------------------------------------------- hermetic checks

def modelfile_pins_weights_and_context() -> str:
    text = MODELFILE.read_text()
    assert "FROM qwen2.5:3b-instruct-fp16" in text, "Mac executor must be the fp16 weights vLLM serves, not a quantized build"
    ctx = int(next(l.split()[-1] for l in text.splitlines() if l.startswith("PARAMETER num_ctx")))
    assert ctx >= 8192, f"num_ctx {ctx} would truncate HotpotQA prompts"
    return f"fp16, num_ctx {ctx}"


# ---------------------------------------------------------------- server checks

def serves_the_right_model() -> str:
    if BACKEND == "ollama":
        d = requests.post(URL.removesuffix("/v1") + "/api/show", json={"model": "executor"}, timeout=30).json()["details"]
        assert d["quantization_level"] == "F16" and d["parameter_size"].startswith("3."), d
        return f"ollama: qwen2.5 {d['parameter_size']} {d['quantization_level']}"
    root = requests.get(URL + "/models", timeout=30).json()["data"][0]["root"]
    assert "Qwen2.5-3B-Instruct" in root, root
    return f"vllm: {root}"


def repeat_is_identical() -> str:
    c = _client()
    first = [c.chat(_msgs(q), max_tokens=64, use_cache=False).text for q in QUESTIONS]
    second = [c.chat(_msgs(q), max_tokens=64, use_cache=False).text for q in QUESTIONS]
    diff = sum(a != b for a, b in zip(first, second))
    assert diff == 0, f"{diff}/20 answers changed between two sequential runs at temperature 0"
    batched = [x.text for x in c.chat_many([_msgs(q) for q in QUESTIONS], workers=8, max_tokens=64, use_cache=False)]
    batch_diff = sum(a != b for a, b in zip(first, batched))  # recorded, not required: batching can change fp results (P1)
    _record({"answers": first, "batched_mismatch": batch_diff})
    return f"20/20 identical sequentially; {batch_diff}/20 differ when sent 8 at a time"


def long_prompt_not_truncated() -> str:
    filler = " ".join(f"Line {i}: the weather was ordinary." for i in range(400))
    r = _client().chat([{"role": "user", "content": "The secret code is PELICAN-42. " + filler +
                         "\nWhat is the secret code? Reply with the code only."}], max_tokens=20, use_cache=False)  # fmt: skip
    assert r.prompt_tokens > 4000 and "PELICAN-42" in r.text, f"{r.prompt_tokens} prompt tokens, answer {r.text!r}"
    return f"{r.prompt_tokens}-token prompt read in full"


def repeat_is_a_cache_hit() -> str:
    with tempfile.TemporaryDirectory() as d:
        c = LLMClient(base_url=URL, cache_path=Path(d) / "c.sqlite")
        a, b = c.chat(_msgs(QUESTIONS[0]), max_tokens=32), c.chat(_msgs(QUESTIONS[0]), max_tokens=32)
        assert not a.cached and b.cached and a.text == b.text and (c.hits, c.misses) == (1, 1)
    return "second call served from cache"


def measure_speed() -> str:
    """A QA-shaped call: ~2.5k-token prompt, short answer. Sequential, as Q2's runs will be on the Mac."""
    ctx = " ".join(f"Paragraph {i}: {QUESTIONS[i % 20]} This sentence is context about topic {i}." for i in range(110))
    t0, n_prompt, n_out = time.monotonic(), 0, 0
    for i in range(4):
        r = _client().chat([{"role": "user", "content": f"{ctx}\nRun {i}. Summarise paragraph {i} in three sentences."}],
                           max_tokens=200, use_cache=False)  # fmt: skip
        n_prompt, n_out = n_prompt + r.prompt_tokens, n_out + r.completion_tokens
    dt = time.monotonic() - t0
    _record({"qa_shaped_calls": 4, "seconds": round(dt, 1), "mean_prompt_tokens": n_prompt // 4, "mean_completion_tokens": n_out // 4,
             "seconds_per_call": round(dt / 4, 1)})  # fmt: skip
    return f"{dt / 4:.1f} s per call ({n_prompt // 4} prompt, {n_out // 4} completion tokens)"


def backends_agree() -> str:
    """Detail only: Mac and Kaggle runs are never mixed inside one comparison, so disagreement is recorded, not failed."""
    other = RECORD_DIR / f"executor_record_{'vllm' if BACKEND == 'ollama' else 'ollama'}.json"
    if not other.exists():
        return "other backend not run yet"
    mine, theirs = _load(RECORD_DIR / f"executor_record_{BACKEND}.json")["answers"], _load(other)["answers"]
    same = sum(a == b for a, b in zip(mine, theirs))
    _record({"agree_with_other_backend": same})
    return f"{same}/20 answers identical across backends"


def _load(p: Path) -> dict:
    return json.loads(p.read_text())


def _record(update: dict) -> None:
    p = RECORD_DIR / f"executor_record_{BACKEND}.json"
    data = _load(p) if p.exists() else {"backend": BACKEND, "url": URL}
    p.write_text(json.dumps({**data, **update}, indent=2) + "\n")


CHECKS = [
    Check("Mac Modelfile pins fp16 weights and an 8k context", modelfile_pins_weights_and_context),
    Check("server is Qwen2.5-3B-Instruct fp16", serves_the_right_model, cheap=False),
    Check("same 20 prompts give the same answers twice", repeat_is_identical, cheap=False),
    Check("a 4k-token prompt is not truncated", long_prompt_not_truncated, cheap=False),
    Check("a repeated call is a cache hit", repeat_is_a_cache_hit, cheap=False),
    Check("speed of a QA-shaped call measured", measure_speed, cheap=False),
    Check("answers compared with the other backend", backends_agree, cheap=False),
]

if __name__ == "__main__":
    raise SystemExit(main("q1", CHECKS))
