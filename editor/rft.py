"""P1 of the bake-off (plan.md): rejection-sampling fine-tuning (expert iteration) of the editor. No policy gradient.

    python -m editor.rft configs/<run>.yaml      # output: runs/train/<run id>/ (same layout as editor/grpo.py)

Each step uses the same EditingSteps as GRPO (same batches, same reward, same executor calls): sample G edits, score them, and if the best
one has a positive reward, take one supervised step on (editor input -> that edit). Negative examples are never trained on; that, and the
missing baseline, is what separates it from the policy-gradient arms. Checkpoints hold the LoRA adapter and the prompt state; a rerun
resumes from the latest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from editor.grpo import ROOT, EditingSteps, PromptState
from editor.reward import RewardWeights


def _latest(out: Path) -> Path | None:
    ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return ckpts[-1] if ckpts and (ckpts[-1] / "prompt_state.json").exists() else None


def train(cfg: dict, env, problems: list[dict], out: Path, choose_agent=None) -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ed, tr = cfg["editor"], cfg["train"]
    torch.manual_seed(cfg.get("seed", 0))
    tok = AutoTokenizer.from_pretrained(ed["model"])
    kw = {}
    if ed.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(ed["model"], dtype=torch.float16 if ed.get("fp16") else torch.float32, **kw)
    if ed.get("gradient_checkpointing"):
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    resume = _latest(out)
    if resume:
        model = PeftModel.from_pretrained(base, resume, is_trainable=True)
        state = PromptState.load(resume / "prompt_state.json")
    else:
        lora = LoraConfig(r=ed.get("lora_rank", 32), lora_alpha=ed.get("lora_alpha", 64), target_modules="all-linear", task_type="CAUSAL_LM")
        if hasattr(env, "seed_prompts"):
            seeds = env.seed_prompts()
        else:
            from envs.mapcoder.env import load_prompts as seeds_fn

            seeds = seeds_fn()
        model, state = get_peft_model(base, lora), PromptState(original=seeds)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(ed.get("learning_rate", 1e-5)))
    if resume and (resume / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(resume / "optimizer.pt"))
    steps = EditingSteps(state, env, problems, seed=cfg.get("seed", 0), feedback=tr.get("feedback", 8),
                         reward_batch=tr.get("reward_batch", 16), reset_every=tr.get("reset_every", 50),
                         weights=RewardWeights(**cfg.get("reward", {})), log_path=out / "steps.jsonl", choose_agent=choose_agent)  # fmt: skip
    g, dev = ed.get("num_generations", 6), next(model.parameters()).device
    while state.step < tr["steps"]:
        row = steps.next_row()
        prompt_ids = tok.apply_chat_template(row["prompt"], add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(dev)
        model.eval()
        with torch.no_grad():
            gen = model.generate(prompt_ids, do_sample=True, temperature=ed.get("temperature", 1.0), num_return_sequences=g,
                                 max_new_tokens=ed.get("max_completion_length", 1024), pad_token_id=tok.pad_token_id or tok.eos_token_id)  # fmt: skip
        texts = tok.batch_decode(gen[:, prompt_ids.shape[1]:], skip_special_tokens=True)
        rewards = steps.score_step(row["step_id"], texts)
        best = max(range(g), key=lambda i: rewards[i])
        if rewards[best] > 0:  # supervised step on the best edit only, loss on its tokens only
            model.train()
            seq = gen[best : best + 1]
            labels = seq.clone()
            labels[:, : prompt_ids.shape[1]] = -100
            labels[seq == (tok.pad_token_id or tok.eos_token_id)] = -100  # padding after the edit's end
            loss = model(input_ids=seq, labels=labels).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
        with open(out / "rft.jsonl", "a") as f:
            f.write(json.dumps({"step": row["step_id"], "best_reward": rewards[best], "trained": rewards[best] > 0}) + "\n")
        if state.step % tr.get("save_steps", 10) == 0 or state.step >= tr["steps"]:
            ckpt = out / f"checkpoint-{state.step}"
            model.save_pretrained(ckpt)
            torch.save(opt.state_dict(), ckpt / "optimizer.pt")
            state.save(ckpt / "prompt_state.json")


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
    client = LLMClient(base_url=cfg.data.get("executor", {}).get("base_url", "http://127.0.0.1:8000/v1"))
    env = QATeam(client, workers=cfg.data["train"].get("workers", 16))
    problems = split("train")
    if ids := cfg.data["train"].get("problem_ids"):
        problems = [p for p in problems if p["id"] in set(ids)]
    choose = chooser(client, {p["id"]: p for p in problems}, k=cfg.data["train"].get("blame_k", 2), workers=env.workers) \
        if cfg.data["train"].get("choose") == "blame" else None
    train(cfg.data, env, problems, out, choose)


if __name__ == "__main__":
    main(sys.argv[1])
