"""MapCoder env: prompts from files are byte-identical to the original's inline strings, the port follows the original's
control flow, and every record passes schema validation. Hermetic: a fake model, no server, sandbox only where noted."""

import hashlib

import pytest

from envs.mapcoder.env import (AGENTS, MapCoderEnv, chat_capped, lenient_confidence, lenient_retrieval, load_prompts,
                               parse_code, render, validate_record)
from envs.mapcoder.reference import load_original, run_original
from serving.client import Completion, LLMError

PROBLEM = {  # braces and placeholder-like text in the statement must reach the model untouched
    "id": 7, "question": "Read n and print n+1. Format {k} and {language} are literal here.",
    "inputs": ["1\n", "5\n", "9\n"], "outputs": ["2\n", "6\n", "10\n"],
}  # fmt: skip


class FakeClient:
    """Answers by which agent is asking. Plans get different confidences so the sort order matters."""

    def __init__(self):
        self.calls = []

    def chat(self, messages, *, max_tokens=None, use_cache=True, **_):
        text = messages[0]["content"]
        h = hashlib.sha256(text.encode()).hexdigest()[:6]
        if text.startswith("Given a problem, provide relevant problems"):
            out = "".join(f"<problem><description>desc {i} with <b> & stuff</description><code>c{i}</code><planning>plan {i}</planning></problem>" for i in range(2))
            out = f"```xml\n<root>{out}<algorithm>Greedy {{x}}</algorithm></root>\n```"
        elif "tell whether the plan is correct" in text:
            out = f"<root><explanation>ok</explanation><confidence>{int(h, 16) % 100}</confidence></root>"
        elif "generate a concrete planning" in text:
            out = f"step plan {h}"
        elif "can not pass sample test cases" in text:
            out = f"modified plan\n```python\nprint('debug {h}')\n```"
        else:
            out = f"```python\nprint('code {h}')\n```"
        self.calls.append(text)
        return Completion(out, "stop", 10, 10, False)


def always_fail(code, tests):
    return False, f"## Tested passed:\nNo test cases passed.\n\n## Tests failed:\nfor {code!r}"


def test_prompt_files_exist_for_every_agent():
    prompts = load_prompts()
    assert set(prompts) == set(AGENTS) and all(prompts.values())


def test_render_is_single_pass_and_keeps_unknown_braces():
    assert render("{a} {b} {zzz}", a="{b}", b="B") == "{b} B {zzz}"


def test_prompts_byte_identical_to_original_through_every_branch():
    """The diff test: same fake model, both implementations, every prompt they send compared byte for byte.
    Sample tests always fail, so every plan and all t debug rounds run. The fake replies are well-formed, so the
    lenient fallback never fires and both sides take the original's path."""
    ours, theirs = FakeClient(), FakeClient()
    rec = MapCoderEnv(ours, t=2, sample_tester=always_fail).run_problem(load_prompts(), PROBLEM)
    ref = run_original(theirs, PROBLEM, t=2, sample_tester=always_fail)
    assert rec["error"] is None and ref["error"] is None, (rec["error"], ref["error"])
    assert len(ours.calls) == 1 + 2 * 2 + 2 * (1 + 2) == 11
    for i, (a, b) in enumerate(zip(ours.calls, theirs.calls)):
        assert a == b, f"call {i} differs"
    assert ours.calls == theirs.calls
    assert rec["code"] == ref["code"]
    assert "{k} and {language} are literal" in ours.calls[0]


def test_stops_at_first_passing_plan():
    client = FakeClient()
    rec = MapCoderEnv(client, sample_tester=lambda code, tests: (True, "")).run_problem(load_prompts(), PROBLEM)
    assert [c["agent"] for c in rec["calls"]] == ["retrieval"] + ["planning", "verification"] * 2 + ["coding"]


def test_parse_code_matches_original():
    MapCoder, _ = load_original(always_fail)
    original = MapCoder.__new__(MapCoder)
    samples = [
        "no fences", "```\nplain\n```", "x\n```python\na=1\n```\ny\n```python3\nb=2\n```", "```Python\nq\n```",
        "```c++\nint main(){}\n```", "```csharp\nx\n```", "```python\nfirst\n```\n```\nsecond\n```",
    ]  # fmt: skip
    for s in samples:
        assert parse_code(s) == original.parse_code(s), s


def test_crash_is_recorded_and_scored_zero():
    class Broken(FakeClient):
        def chat(self, messages, **kw):
            return Completion("not xml at all <<<", "stop", 1, 1, False)

    rec = MapCoderEnv(Broken(), sample_tester=always_fail).run_problem(load_prompts(), PROBLEM)
    assert rec["error"] and rec["pass_rate"] == 0.0 and not rec["solved"]
    validate_record(rec)


def test_records_pass_schema_and_bad_ones_fail():
    rec = MapCoderEnv(FakeClient(), t=1, sample_tester=always_fail).run_problem(load_prompts(), PROBLEM)
    validate_record(rec)
    for broken in ({**rec, "calls": [{**rec["calls"][0], "agent": "nobody"}]}, {k: v for k, v in rec.items() if k != "verdict"}):
        with pytest.raises(ValueError):
            validate_record(broken)


def test_real_sandbox_grades_final_code():
    """End to end with the real sandbox: the fake coder's program prints a constant, so it fails the hidden tests."""
    rec = MapCoderEnv(FakeClient(), t=1).run_problem(load_prompts(), PROBLEM)
    assert rec["verdict"]["total"] == 3 and not rec["solved"]
    assert rec["sample_tests"] and "Your Output:" in rec["sample_tests"][0]["log"]


# ---------------------------------------------------------------- lenient fallback and output cap (ours, not the original's)

BROKEN_VERIFICATIONS = {  # shapes seen in the P2 pilot, Qwen3.5-9B-AWQ
    "<root>\n<explanation>plan is fine, a < b\n</confidence>95\n</root>": 95,
    "<root>\n<explanation>no close tag here\n<confidence>40</confidence>\n</root>": 40,
    "```\n<root><explanation>ok\n</confidence>\n</root>\n```": 0,
}


def test_lenient_confidence_on_pilot_shapes():
    for text, want in BROKEN_VERIFICATIONS.items():
        assert lenient_confidence(text) == want, text


def test_lenient_retrieval_recovers_unclosed_tags():
    text = "<root><problem><description>d1 <b> x</description><code>c</code><planning>p1</problem>" \
           "<problem><description>d2<planning>p2</planning></problem><algorithm>DP</root>"
    algorithm, examples = lenient_retrieval(text)
    assert algorithm == "DP" and [(e["description"], e["planning"]) for e in examples] == [("d1 <b> x", "p1"), ("d2", "p2")]
    with pytest.raises(ValueError):
        lenient_retrieval("no xml at all")


class BrokenVerifier(FakeClient):
    def chat(self, messages, **kw):
        c = super().chat(messages, **kw)
        if "tell whether the plan is correct" in messages[0]["content"]:
            return Completion("<root><explanation>x < y\n</confidence>70\n</root>", "stop", 1, 1, False)
        return c


def test_lenient_env_survives_where_original_crashes():
    rec = MapCoderEnv(BrokenVerifier(), t=1, sample_tester=always_fail).run_problem(load_prompts(), PROBLEM)
    assert rec["error"] is None and rec["parse_fallbacks"] == 2 and any(c["agent"] == "coding" for c in rec["calls"])
    strict = MapCoderEnv(BrokenVerifier(), t=1, lenient=False, sample_tester=always_fail).run_problem(load_prompts(), PROBLEM)
    ref = run_original(BrokenVerifier(), PROBLEM, t=1, sample_tester=always_fail)
    assert strict["error"] and ref["error"], "strict mode must crash exactly where the original does"


def test_cap_retries_uncapped_when_context_overflows():
    class Tight:
        def __init__(self):
            self.sent = []

        def chat(self, messages, *, max_tokens=None, use_cache=True):
            self.sent.append(max_tokens)
            if max_tokens is not None:
                raise LLMError("HTTP 400: This model's maximum context length is 8192 tokens. However, you requested 2048 output tokens")
            return Completion("ok", "stop", 1, 1, False)

    client = Tight()
    c, used = chat_capped(client, [{"role": "user", "content": "x"}], 2048, True)
    assert c.text == "ok" and used is None and client.sent == [2048, None]


class TruncatesRetrieval(FakeClient):
    """The first capped retrieval reply is cut inside its first exemplar, as Qwen3.5-9B-AWQ does on ~18% of problems."""

    def chat(self, messages, *, max_tokens=None, use_cache=True, **_):
        if messages[0]["content"].startswith("Given a problem, provide relevant problems") and max_tokens is not None:
            self.calls.append(messages[0]["content"])
            return Completion("<root><problem><description>a very long first exemplar", "length", 10, 2048, False)
        return super().chat(messages, max_tokens=max_tokens, use_cache=use_cache)


def test_truncated_unusable_retrieval_is_retried_uncapped_once():
    rec = MapCoderEnv(TruncatesRetrieval(), sample_tester=lambda code, tests: (True, "")).run_problem(load_prompts(), PROBLEM)
    retrieval = [c for c in rec["calls"] if c["agent"] == "retrieval"]
    assert [(c["finish_reason"], c["max_tokens"]) for c in retrieval] == [("length", 2048), ("stop", None)]
    assert rec["error"] is None and rec["code"]
    strict = MapCoderEnv(TruncatesRetrieval(), lenient=False, sample_tester=lambda code, tests: (True, ""))
    assert strict.run_problem(load_prompts(), PROBLEM)["error"]  # the original's behaviour is untouched: it crashes
