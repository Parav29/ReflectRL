from envs.qa.team import QATeam, f1, normalize, parse_answer, parse_selection, parse_subquestions, sp_f1
from serving.client import Completion

ITEM = {
    "id": "q1", "question": "Where was the director of Jaws born?", "answer": "Cincinnati",
    "paragraphs": [["Jaws (film)", ["Jaws is a 1975 film.", " It was directed by Steven Spielberg."]],
                   ["Steven Spielberg", ["Spielberg was born in Cincinnati, Ohio."]]],
    "supporting": [["Jaws (film)", 1], ["Steven Spielberg", 0]],
}  # fmt: skip


def test_f1_matches_hotpotqa_rules():
    assert f1("The Cincinnati.", "cincinnati") == 1.0
    assert f1("Cincinnati, Ohio", "Cincinnati") == 2 / 3
    assert f1("yes", "no") == 0.0 and f1("no", "no") == 1.0
    assert f1("", "Cincinnati") == 0.0
    assert normalize("An Apple, the pie!") == "apple pie"


def test_subquestions_strip_numbering_and_fall_back_to_the_question():
    out = "1. Who directed Jaws?\n- Where was that director born?\nSure, here you go."
    assert parse_subquestions(out, "Q?") == ["Who directed Jaws?", "Where was that director born?"]
    assert parse_subquestions("no questions here", "Q?") == ["Q?"]


def test_selection_keeps_valid_unique_ids_only():
    assert parse_selection("[1.1] [2.0] [1.1] [9.0] [2.5]", ITEM) == [(0, 1), (1, 0)]
    assert sp_f1([(0, 1), (1, 0)], ITEM) == 1.0
    assert sp_f1([(0, 0)], ITEM) == 0.0


def test_answer_is_the_last_answer_line():
    assert parse_answer("Answer: Ohio\nthinking more...\nAnswer: **Cincinnati**") == "Cincinnati"
    assert parse_answer("Spielberg was born there.\nCincinnati") == "Cincinnati"


class FakeClient:
    def __init__(self, replies):
        self.replies = replies

    def chat(self, messages, **_):
        agent = messages[0]["content"]  # system prompt = agent name in this test
        return Completion(self.replies[agent], "stop", 0, 0, False)


def test_team_record_has_the_fields_editor_and_reward_read():
    replies = {"decomposer": "Who directed Jaws?\nWhere was he born?", "selector": "[1.1] [2.0]", "answerer": "Answer: Cincinnati"}
    rec = QATeam(FakeClient(replies)).evaluate({a: a for a in replies}, [ITEM])[0]
    assert rec["problem_id"] == "q1" and rec["solved"] and rec["pass_rate"] == 1.0 and rec["sp_f1"] == 1.0
    assert [c["agent"] for c in rec["calls"]] == ["decomposer", "selector", "answerer"]
    assert "Steven Spielberg) Spielberg was born" in rec["calls"][2]["input"]


class FaultyClient:
    """One agent's current prompt is broken; neutral prompts (blame's resamples) and the other agents do their job."""

    def __init__(self, broken):
        self.broken = broken

    def chat(self, messages, **_):
        system, user = messages[0]["content"], messages[1]["content"]
        agent = next(a for a in ("decomposer", "selector", "answerer") if a in system)
        good = {"decomposer": "Who directed Jaws?\nWhere was he born?", "selector": "[1.1] [2.0]", "answerer": "Answer: Cincinnati"}
        bad = {"decomposer": "What is Jaws?", "selector": "[1.0]", "answerer": "Answer: Ohio"}
        text = bad[agent] if system == self.broken else good[agent]
        if agent == "selector" and "Where was he born?" not in user:
            text = "[1.0]"  # a bad decomposition leads any selector astray
        if agent == "answerer" and "born in Cincinnati" not in user:
            text = "Answer: unknown"
        return Completion(text, "stop", 0, 0, False)


def test_blame_names_the_broken_agent():
    from blame.qa import blame

    prompts = {a: a for a in ("decomposer", "selector", "answerer")}  # current prompt = agent name; neutral prompts differ
    for broken in prompts:
        c = FaultyClient(broken)
        assert not QATeam(c).evaluate(prompts, [ITEM])[0]["solved"]
        out = blame(c, prompts, [ITEM], k=2)
        assert out["scores"][broken] == 1.0 and out["target"] == broken, (broken, out["scores"])
        assert sum(out["scores"].values()) == 1.0, out["scores"]  # only the broken agent's fix helps


class LuckyClient(FaultyClient):
    """The Answerer is broken, but any resampled decomposition (temperature > 0) happens to rescue it: luck, not the prompt."""

    def chat(self, messages, temperature=0.0, **kw):
        if messages[0]["content"] == "answerer" and temperature == 0 and "Where was he born?" not in messages[1]["content"]:
            return Completion("Answer: Cincinnati", "stop", 0, 0, False)
        if "decomposer" in messages[0]["content"] and temperature > 0:
            return Completion("Who made Jaws?\nWhere was that person from?", "stop", 0, 0, False)
        return super().chat(messages, temperature=temperature, **kw)


def test_blame_discounts_upstream_luck():
    from blame.qa import blame

    prompts = {a: a for a in ("decomposer", "selector", "answerer")}
    out = blame(LuckyClient("answerer"), prompts, [ITEM], k=1)
    assert out["fixed"]["decomposer"] == out["luck"]["decomposer"] == ["q1"]  # fixed by any resample, whatever the prompt
    assert out["scores"]["decomposer"] == 0.0 and out["target"] == "answerer", out
