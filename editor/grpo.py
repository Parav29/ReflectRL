"""GRPO training of the prompt editor with TRL (plan, "Method"; P8 plumbing).

    python -m editor.grpo configs/<run>.yaml          # output: runs/train/<run id>/ (checkpoints, steps.jsonl, prompt_state.json)

One trainer step = one editing step:
  1. run the current prompt set on a fresh feedback batch (8 problems);
  2. pick the agent to edit (round robin, or blame: `choose_agent`);
  3. the editor samples G edits (TRL does this);
  4. each edit's reward = its gain over the current prompts on a disjoint reward batch (16 problems) minus regression, length and
     format penalties (editor/reward.py). One positive edit is accepted with probability proportional to its reward, so the
     prompt state evolves; every `reset_every` steps it goes back to the original prompts.
The prompt state is saved next to every checkpoint, so a resumed run continues the same prompt evolution (Colab/Kaggle sessions die).

Known lag: the trainer's data loader builds the next row before the current step's reward is computed, so step k's feedback run
and editor input use the prompt state before step k-1's accepted edit. Prompt evolution trails by one step; nothing is lost.
"""

from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from editor.prompt_template import MAPCODER, parse_edit, render_editor_input
from editor.reward import RewardWeights, draw_batches, reward

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PromptState:
    original: dict[str, str]
    current: dict[str, str] = field(default_factory=dict)
    step: int = 0  # editing steps started (drives the batch draw, so a resumed run draws the same batches)

    def __post_init__(self):
        self.current = self.current or dict(self.original)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"original": self.original, "current": self.current, "step": self.step}))

    @classmethod
    def load(cls, path: Path) -> "PromptState":
        return cls(**json.loads(path.read_text()))


class EditingSteps:
    """Produces one trainer row per editing step and scores the editor's completions. Shared by the dataset and the reward."""

    def __init__(self, state: PromptState, env, problems: list[dict], *, seed: int = 0, feedback: int = 8, reward_batch: int = 16,
                 reset_every: int = 50, weights: RewardWeights = RewardWeights(), log_path: Path | None = None,
                 choose_agent=None):  # fmt: skip
        self.state, self.env, self.seed, self.choose_agent = state, env, seed, choose_agent
        self.team = getattr(env, "team", MAPCODER)
        self.by_id = {p["id"]: p for p in problems}
        self.feedback, self.reward_batch, self.reset_every, self.weights, self.log_path = feedback, reward_batch, reset_every, weights, log_path
        self.pending: dict[int, dict] = {}
        self._peeked = False

    # ---- rows
    def rows(self):
        if not self._peeked:  # GRPOTrainer opens the dataset once just to check the prompt format; don't spend a step on it
            self._peeked = True
            yield {"prompt": [{"role": "user", "content": ""}], "step_id": -1}
            return
        while True:
            yield self.next_row()

    def next_row(self) -> dict:
        s = self.state
        if s.step and s.step % self.reset_every == 0:
            s.current = dict(s.original)
        rng = random.Random(f"{self.seed}:{s.step}")
        fb_ids, rw_ids = draw_batches(sorted(self.by_id), rng, self.feedback, self.reward_batch)
        recs = self.env.evaluate(s.current, [self.by_id[i] for i in fb_ids])
        failed = [r for r in recs if not r["solved"]]
        pick = self.choose_agent(s.current, failed) if self.choose_agent else self.team.agents[s.step % len(self.team.agents)]
        agent, blame_score = pick if isinstance(pick, tuple) else (pick, 0.0)
        text = render_editor_input(agent, s.current[agent], failed, blame=blame_score, team=self.team)
        row = {"prompt": [{"role": "user", "content": text}], "step_id": s.step}
        self.pending[s.step] = {"agent": agent, "blame": blame_score, "reward_ids": rw_ids, "prompts": dict(s.current),
                                "feedback_solved": sum(r["solved"] for r in recs)}  # fmt: skip
        s.step += 1
        return row

    # ---- reward (TRL calls this with the G completions of each row)
    def __call__(self, prompts, completions, step_id, **_) -> list[float]:
        out = [0.0] * len(completions)
        for sid in dict.fromkeys(step_id):  # each step once, in order
            idx = [i for i, x in enumerate(step_id) if x == sid]
            for i, r in zip(idx, self.score_step(sid, [_text(completions[i]) for i in idx])):
                out[i] = r
        return out

    def score_step(self, sid: int, texts: list[str]) -> list[float]:
        info = self.pending.pop(sid)
        agent, base = info["agent"], info["prompts"]
        problems = [self.by_id[i] for i in info["reward_ids"]]
        edits = [parse_edit(agent, t, self.team) for t in texts]
        sets = [base] + [{**base, agent: e} for e in dict.fromkeys(e for e in edits if e is not None)]
        with ThreadPoolExecutor(max_workers=len(sets)) as pool:  # all edits in flight at once; the executor batches them
            scored = dict(zip((s[agent] for s in sets), pool.map(lambda p: self.env.evaluate(p, problems), sets)))
        old = scored[base[agent]]
        results = [reward(old, scored[e] if e is not None else None, e, self.state.original[agent], self.weights) for e in edits]
        rewards = [r["reward"] for r in results]
        accepted = self._accept(agent, edits, rewards, sid)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"step": sid, "agent": agent, "blame": info["blame"], "rewards": rewards, "accepted": accepted,
                                    "gains": [r["gain"] for r in results], "edits": edits,
                                    "base_score": sum(r["pass_rate"] for r in old) / len(old),
                                    "bad_format": sum(r["bad_format"] for r in results), "feedback_solved": info["feedback_solved"]}) + "\n")  # fmt: skip
        return rewards

    def _accept(self, agent: str, edits: list[str | None], rewards: list[float], sid: int) -> int | None:
        positive = [(i, r) for i, r in enumerate(rewards) if r > 0 and edits[i] is not None]
        if not positive:
            return None
        rng = random.Random(f"{self.seed}:accept:{sid}")
        i = rng.choices([i for i, _ in positive], weights=[r for _, r in positive])[0]
        self.state.current[agent] = edits[i]
        return i


def ROW_FEATURES():
    """Given up front, so `datasets` does not run (and throw away) a first row to infer them; each row costs a MapCoder run."""
    from datasets import Features, Value

    return Features({"prompt": [{"role": Value("string"), "content": Value("string")}], "step_id": Value("int64")})


def _text(completion) -> str:
    return completion[-1]["content"] if isinstance(completion, list) else completion


def state_callback(steps: EditingSteps, out_dir: Path):
    """Saves the prompt state into every checkpoint folder TRL writes."""
    from transformers import TrainerCallback

    class SaveState(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            ckpt = out_dir / f"checkpoint-{state.global_step}"
            if ckpt.is_dir():  # the loader has already built the next row, so save the steps trained, not the rows built
                PromptState(steps.state.original, dict(steps.state.current), state.global_step).save(ckpt / "prompt_state.json")

    return SaveState()


def build_trainer(cfg: dict, env, problems: list[dict], out_dir: Path, resume_state: PromptState | None = None, choose_agent=None):
    """A GRPOTrainer wired to the environment. cfg is the parsed run config (configs/*.yaml)."""
    from datasets import IterableDataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer

    if hasattr(env, "seed_prompts"):
        load_prompts = env.seed_prompts
    else:
        from envs.mapcoder.env import load_prompts

    ed, tr = cfg["editor"], cfg["train"]
    state = resume_state or PromptState(original=load_prompts())
    steps = EditingSteps(state, env, problems, seed=cfg.get("seed", 0), feedback=tr.get("feedback", 8),
                         reward_batch=tr.get("reward_batch", 16), reset_every=tr.get("reset_every", 50),
                         weights=RewardWeights(**cfg.get("reward", {})), log_path=out_dir / "steps.jsonl",
                         choose_agent=choose_agent)  # fmt: skip
    g = ed.get("num_generations", 6)
    rloo = ed.get("trainer", "grpo") == "rloo"  # plan.md policies: rloo = RLOOTrainer; grpo/dr_grpo/dapo/gspo = GRPOTrainer settings
    algo = {"normalize_advantages": ed.get("normalize_advantages", False)} if rloo else {
        "loss_type": ed.get("loss_type", "grpo"), "importance_sampling_level": ed.get("importance_sampling_level", "token"),
        "scale_rewards": ed.get("scale_rewards", "group"), **({"epsilon_high": ed["epsilon_high"]} if "epsilon_high" in ed else {})}
    args = (RLOOConfig if rloo else GRPOConfig)(
        output_dir=str(out_dir), max_steps=tr["steps"], per_device_train_batch_size=g, num_generations=g,
        gradient_accumulation_steps=1, learning_rate=float(ed.get("learning_rate", 1e-5)), beta=ed.get("kl_coef", 0.02), **algo,
        max_completion_length=ed.get("max_completion_length", 1536), temperature=ed.get("temperature", 1.0),
        save_steps=tr.get("save_steps", 10), logging_steps=1, report_to=tr.get("report_to", "none"),
        ignore_data_skip=True,  # the prompt state carries the position; never replay steps on resume
        shuffle_dataset=False,  # else TRL shuffles through a 1,000-row buffer, and each row costs a MapCoder run
        seed=cfg.get("seed", 0), bf16=False, fp16=ed.get("fp16", False), gradient_checkpointing=ed.get("gradient_checkpointing", False),
    )  # fmt: skip
    model_kwargs = {}
    if ed.get("load_in_4bit"):
        import torch
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                 bnb_4bit_compute_dtype=torch.float16)  # fmt: skip
    args.model_init_kwargs = model_kwargs or None
    lora = LoraConfig(r=ed.get("lora_rank", 32), lora_alpha=ed.get("lora_alpha", 64), target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = (RLOOTrainer if rloo else GRPOTrainer)(model=ed["model"], reward_funcs=steps, args=args,
                          train_dataset=IterableDataset.from_generator(steps.rows, features=ROW_FEATURES()), peft_config=lora)  # fmt: skip
    trainer.add_callback(state_callback(steps, out_dir))
    return trainer, steps


def main(config_path: str) -> None:
    from blame.qa import chooser
    from common.config import load_config
    from data.hotpot import split
    from envs.qa.team import QATeam
    from serving.client import LLMClient

    cfg = load_config(config_path)
    out = ROOT / "runs" / "train" / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.data, indent=1))
    ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    resume = ckpts[-1] if ckpts and (ckpts[-1] / "prompt_state.json").exists() else None
    client = LLMClient(base_url=cfg.data.get("executor", {}).get("base_url", "http://127.0.0.1:8000/v1"))
    env = QATeam(client, workers=cfg.data["train"].get("workers", 16))
    problems = split("train")
    if ids := cfg.data["train"].get("problem_ids"):  # a fixed set, e.g. P8's overfit test on 4 problems
        problems = [p for p in problems if p["id"] in set(ids)]
        assert len(problems) == len(ids), "problem_ids must all be training problems"
    choose = chooser(client, {p["id"]: p for p in problems}, k=cfg.data["train"].get("blame_k", 2), workers=env.workers) \
        if cfg.data["train"].get("choose") == "blame" else None
    trainer, _ = build_trainer(cfg.data, env, problems, out,
                               PromptState.load(resume / "prompt_state.json") if resume else None, choose)  # fmt: skip
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)


if __name__ == "__main__":
    main(sys.argv[1])
