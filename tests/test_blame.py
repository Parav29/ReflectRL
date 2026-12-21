"""Blame names the agent whose swap fixes failures. Hermetic except for the final judge (sandbox, Linux)."""

from blame.oracle_swap import blame, only, reference_coder
from envs.mapcoder.env import MapCoderEnv, load_prompts
from tests.test_mapcoder import FakeClient

PROBLEM = {"id": 1, "question": "Read n, print n+1.", "inputs": ["1\n", "5\n", "9\n"], "outputs": ["2\n", "6\n", "10\n"],
           "solutions": ["print(int(input()) + 1)"]}  # fmt: skip


def test_only_swaps_one_agent():
    o = only("coding", lambda a, c, i: "X")
    assert o("coding", "in", {}) == "X" and o("planning", "in", {}) is None


def test_reference_coder_fixes_and_gets_blamed():
    make = lambda override=None: MapCoderEnv(FakeClient(), t=1, override=override)  # noqa: E731
    base = make().run_problem(load_prompts(), PROBLEM)
    assert not base["solved"]  # the fake coder prints a constant
    out = blame(make, load_prompts(), [PROBLEM], {"coding": reference_coder, "planning": lambda a, c, i: "plan: add one"})
    assert out["scores"] == {"coding": 1.0, "planning": 0.0} and out["target"] == "coding"


def test_override_calls_are_recorded_and_free():
    client = FakeClient()
    rec = MapCoderEnv(client, t=1, override=only("coding", reference_coder)).run_problem(load_prompts(), PROBLEM)
    swapped = [c for c in rec["calls"] if c["finish_reason"] == "override"]
    assert swapped and all(c["agent"] == "coding" for c in swapped) and len(client.calls) == len(rec["calls"]) - len(swapped)
