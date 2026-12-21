"""Editor training plumbing. The pure-Python part always runs; the TRL part (tiny model, CPU) runs only where trl is installed."""

import json

import pytest

from editor.grpo import EditingSteps, PromptState
from envs.mapcoder.env import load_prompts


class FakeEnv:
    """Pass rate goes up when any prompt says 'careful'."""

    def evaluate(self, prompts, problems):
        bonus = 0.5 if any("careful" in p for p in prompts.values()) else 0.0
        return [{"problem_id": p["id"], "pass_rate": 0.25 + bonus, "solved": bonus > 0, "calls": [], "verdict": None, "error": None}
                for p in problems]  # fmt: skip


PROBLEMS = [{"id": i, "question": f"q{i}", "inputs": ["1"], "outputs": ["1"]} for i in range(40)]


def steps(tmp_path=None):
    return EditingSteps(PromptState(original=load_prompts()), FakeEnv(), PROBLEMS, feedback=4, reward_batch=4,
                        log_path=tmp_path / "steps.jsonl" if tmp_path else None)  # fmt: skip


def test_good_edit_is_rewarded_and_accepted(tmp_path):
    s = steps(tmp_path)
    row = s.next_row()
    agent = s.pending[row["step_id"]]["agent"]
    base = load_prompts()[agent]
    good = f"<prompt>{base}\nBe careful with edge cases.</prompt>"
    rewards = s.score_step(row["step_id"], [good, "no tags", f"<prompt>{base}</prompt>"])
    assert rewards[0] > 0 and rewards[1] == -1.0 and rewards[2] == 0.0
    assert "careful" in s.state.current[agent]
    log = json.loads((tmp_path / "steps.jsonl").read_text())
    assert log["accepted"] == 0 and log["bad_format"] == 1


def test_steps_are_reproducible_and_reset():
    a, b = steps(), steps()
    ra, rb = a.next_row(), b.next_row()
    assert ra == rb and a.pending[0]["reward_ids"] == b.pending[0]["reward_ids"]
    a.state.current["coding"] = "changed {problem} {planning}"
    a.state.step = a.reset_every
    a.next_row()
    assert a.state.current == a.state.original


def test_peek_row_costs_nothing():
    s = steps()
    assert list(s.rows()) == [{"prompt": [{"role": "user", "content": ""}], "step_id": -1}] and s.state.step == 0


def test_trl_trains_checkpoints_and_resumes(tmp_path):
    pytest.importorskip("trl")
    from editor.grpo import build_trainer

    cfg = {"seed": 0, "editor": {"model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", "num_generations": 3, "max_completion_length": 16,
                                 "lora_rank": 4}, "train": {"steps": 3, "save_steps": 2, "feedback": 4, "reward_batch": 4}}  # fmt: skip
    trainer, _ = build_trainer(cfg, FakeEnv(), PROBLEMS, tmp_path)
    trainer.train()
    state = PromptState.load(tmp_path / "checkpoint-2" / "prompt_state.json")
    cfg["train"]["steps"] = 5
    t2, _ = build_trainer(cfg, FakeEnv(), PROBLEMS, tmp_path, state)
    t2.train(resume_from_checkpoint=str(tmp_path / "checkpoint-2"))
    logged = [json.loads(line)["step"] for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    # checkpoint-2 holds steps 0-1; run 1 went on to step 2, which the resume redoes (lost work, never a skipped step). 5 steps = 0..4
    assert logged == [0, 1, 2, 2, 3, 4], logged


@pytest.mark.parametrize("editor", [{"trainer": "rloo"}, {"loss_type": "dr_grpo", "scale_rewards": False},
                                    {"loss_type": "dapo", "kl_coef": 0.0, "epsilon_high": 0.28},
                                    {"importance_sampling_level": "sequence"}])  # fmt: skip
def test_every_policy_builds_and_takes_a_step(tmp_path, editor):
    pytest.importorskip("trl")
    from editor.grpo import build_trainer

    cfg = {"seed": 0, "editor": {"model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", "num_generations": 3, "max_completion_length": 16,
                                 "lora_rank": 4, **editor}, "train": {"steps": 1, "save_steps": 1, "feedback": 4, "reward_batch": 4}}  # fmt: skip
    trainer, _ = build_trainer(cfg, FakeEnv(), PROBLEMS, tmp_path)
    trainer.train()
    assert (tmp_path / "checkpoint-1" / "prompt_state.json").exists()


def test_rft_trains_on_positive_edits_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("trl")
    from editor import rft
    from editor.rft import train

    real = rft.EditingSteps.score_step
    monkeypatch.setattr(rft.EditingSteps, "score_step", lambda self, sid, texts: [1.0] + real(self, sid, texts)[1:])  # one good edit

    cfg = {"seed": 0, "editor": {"model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", "num_generations": 3, "max_completion_length": 16,
                                 "lora_rank": 4}, "train": {"steps": 2, "save_steps": 2, "feedback": 4, "reward_batch": 4}}  # fmt: skip
    train(cfg, FakeEnv(), PROBLEMS, tmp_path)
    assert (tmp_path / "checkpoint-2" / "adapter_model.safetensors").exists()
    cfg["train"]["steps"] = 3
    train(cfg, FakeEnv(), PROBLEMS, tmp_path)  # resumes from checkpoint-2
    logged = [json.loads(line)["step"] for line in (tmp_path / "rft.jsonl").read_text().splitlines()]
    assert logged == [0, 1, 2], logged
    assert all(json.loads(line)["trained"] for line in (tmp_path / "rft.jsonl").read_text().splitlines())
    from safetensors.numpy import load_file

    w = load_file(str(tmp_path / "checkpoint-2" / "adapter_model.safetensors"))
    assert max(abs(v).max() for k, v in w.items() if "lora_B" in k) > 0  # the supervised steps moved the adapter
