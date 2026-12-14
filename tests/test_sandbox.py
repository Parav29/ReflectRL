import socket
import subprocess
import sys

import pytest

from envs.sandbox.judge import judge, outputs_match
from envs.sandbox.runner import run_python


def test_runs_a_normal_program():
    r = run_python("print(int(input()) * 2)", "21\n")
    assert (r.status, r.stdout.strip()) == ("ok", "42")


def test_runtime_error_is_labelled_and_carries_the_traceback():
    r = run_python("print(1 // 0)")
    assert r.status == "runtime_error" and "ZeroDivisionError" in r.stderr


def test_infinite_loop_times_out_quickly():
    r = run_python("while True:\n    pass\n", time_limit=1.0)
    assert r.status == "timeout" and r.seconds < 3


def test_sleeping_program_times_out_on_the_wall_clock():
    # no CPU is used here, so only the wall-clock limit can catch it
    r = run_python("import time\ntime.sleep(60)\n", time_limit=1.0)
    assert r.status == "timeout" and r.seconds < 3


def test_memory_blowup_is_labelled_memory_limit():
    r = run_python("x = bytearray(10 ** 11)\nprint(len(x))\n", memory_mb=512)
    assert r.status == "memory_limit"


def test_output_flood_is_stopped_and_labelled():
    r = run_python("while True:\n    print('x' * 1000)\n", time_limit=10.0)
    assert r.status == "output_limit"
    assert len(r.stdout) <= 16 * 1024 * 1024


def test_network_is_blocked_but_the_control_connects():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    port = server.getsockname()[1]
    local = f"import socket\nsocket.create_connection(('127.0.0.1', {port}), timeout=2)\nprint('connected')\n"
    # control: without the sandbox the same program connects, so a failure below is the sandbox's doing
    control = subprocess.run([sys.executable, "-c", local], capture_output=True, text=True)
    assert "connected" in control.stdout, control.stderr
    inside = run_python(local)
    assert inside.status == "runtime_error" and "connected" not in inside.stdout
    outside_world = run_python("import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=2)\nprint('connected')\n")
    assert outside_world.status == "runtime_error" and "connected" not in outside_world.stdout
    server.close()


def test_string_hash_order_is_reproducible():
    code = "print(list({'a', 'b', 'c', 'd', 'e'}))"
    assert run_python(code).stdout == run_python(code).stdout


def test_stdin_is_fed_from_a_file_so_early_exit_does_not_break_the_runner():
    r = run_python("print('done')", "x" * 5_000_000)
    assert (r.status, r.stdout.strip()) == ("ok", "done")


@pytest.mark.parametrize(
    "actual, expected, ok",
    [
        ("3\n", "3", True),
        ("1 2 \n3\n\n", "1 2\n3", True),
        ("1\n2 3", "1 2\n3", True),  # line breaks are not significant
        ("0.1000000001", "0.1", True),
        ("0.2", "0.1", False),
        ("yes", "Yes", False),
        ("1 2", "1 2 3", False),
        ("", "0", False),
    ],
)
def test_outputs_match(actual, expected, ok):
    assert outputs_match(actual, expected) is ok


def test_judge_gives_partial_credit():
    code = "n = int(input())\nprint(n if n != 3 else 0)\n"
    v = judge(code, ["1\n", "2\n", "3\n", "4\n"], ["1", "2", "3", "4"], workers=4)
    assert (v.status, v.passed, v.total) == ("wrong_answer", 3, 4)
    assert v.pass_rate == 0.75 and not v.solved


def test_judge_reports_the_first_non_pass_status():
    v = judge("print(1 // 0)", ["a", "b"], ["1", "1"], workers=2)
    assert v.status == "runtime_error" and v.passed == 0


def test_judge_stop_on_fail_skips_the_rest():
    v = judge("while True: pass", ["a"] * 6, ["1"] * 6, time_limit=1.0, workers=1, stop_on_fail=True)
    assert v.status == "timeout" and v.tests.count("skipped") == 5


def test_judge_rejects_mismatched_tests():
    with pytest.raises(ValueError):
        judge("print(1)", ["a"], [])
