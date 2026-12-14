import json

import pytest

from gates.p0 import check_related_work, mutate_last_char
from gates.runner import Check, run_gate


def ok():
    return "fine"


def bad():
    raise AssertionError("nope")


def crash():
    return 1 / 0


def test_passing_gate_writes_a_pass_report(tmp_path):
    assert run_gate("t", [Check("a", ok), Check("b", ok)], report_dir=tmp_path)
    report = json.loads((tmp_path / "t.json").read_text())
    assert report["passed"] and report["mode"] == "full"
    assert [c["status"] for c in report["checks"]] == ["pass", "pass"]
    assert report["checks"][0]["detail"] == "fine"


def test_one_failing_check_fails_the_gate(tmp_path):
    assert not run_gate("t", [Check("a", ok), Check("b", bad)], report_dir=tmp_path)
    report = json.loads((tmp_path / "t.json").read_text())
    assert not report["passed"]
    assert report["checks"][1]["detail"] == "AssertionError: nope"


def test_a_crashing_check_counts_as_a_failure(tmp_path):
    assert not run_gate("t", [Check("a", crash)], report_dir=tmp_path)
    assert "ZeroDivisionError" in json.loads((tmp_path / "t.json").read_text())["checks"][0]["detail"]


def test_cheap_mode_skips_expensive_checks_and_keeps_its_own_report(tmp_path):
    checks = [Check("cheap", ok), Check("slow", bad, cheap=False)]
    assert run_gate("t", checks, cheap_only=True, report_dir=tmp_path)
    report = json.loads((tmp_path / "t.cheap.json").read_text())
    assert report["mode"] == "cheap"
    assert [c["status"] for c in report["checks"]] == ["pass", "skipped"]
    assert not (tmp_path / "t.json").exists()  # a cheap run never overwrites the full verdict


def test_mutate_last_char():
    assert mutate_last_char("32") == "33"
    assert mutate_last_char("9") == "0"
    assert mutate_last_char("example") == "examplx"
    assert mutate_last_char("x") == "y"
    assert mutate_last_char("a/") is None


GOOD_DOC = """# Related work

**Verdict: REFRAMED**

## Prior work found

| Work | Note |
| --- | --- |
| [A](https://arxiv.org/abs/1) | one |
| [B](https://arxiv.org/abs/2) | two |

## Other
"""


def test_related_work_good_doc_passes():
    assert "REFRAMED" in check_related_work(GOOD_DOC)


@pytest.mark.parametrize(
    "doc, why",
    [
        (GOOD_DOC.replace("**Verdict: REFRAMED**", ""), "no verdict"),
        (GOOD_DOC.replace("REFRAMED", "MAYBE"), "verdict outside the allowed two"),
        (GOOD_DOC.replace("[A](https://arxiv.org/abs/1)", "A"), "entry without a link"),
        (GOOD_DOC.replace("## Prior work found", "## Stuff"), "no prior-work section"),
        (GOOD_DOC.split("| --- | --- |")[0] + "| --- | --- |\n\n## Other\n", "empty table"),
    ],
)
def test_related_work_bad_docs_fail(doc, why):
    with pytest.raises(AssertionError):
        check_related_work(doc)
