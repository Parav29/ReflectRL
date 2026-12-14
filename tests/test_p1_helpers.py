import pytest

from envs.sandbox.judge import judge
from gates.p1 import FAULTS, inject_fault

REFERENCE = "n = int(input())\nprint(n * 2)\n"
TESTS = (["1\n", "2\n", "3\n"], ["2", "4", "6"])


def test_the_reference_program_used_below_actually_passes():
    assert judge(REFERENCE, *TESTS).solved


@pytest.mark.parametrize("kind", list(FAULTS))
def test_each_injected_fault_gets_exactly_its_intended_label(kind):
    _, expected, limit = FAULTS[kind]
    v = judge(inject_fault(REFERENCE, kind), *TESTS, time_limit=limit, stop_on_fail=True)
    assert v.status == expected and not v.solved


def test_a_fault_never_leaves_the_program_passing():
    for kind in FAULTS:
        assert not judge(inject_fault(REFERENCE, kind), *TESTS, time_limit=1.0, stop_on_fail=True).solved
