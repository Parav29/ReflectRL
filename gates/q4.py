"""Gate Q4: RL plumbing on Kaggle (plan.md). GRPO overfits 16 fixed questions; a killed run resumes without repeating or skipping steps.

    CUDA_VISIBLE_DEVICES=1 python -m gates.q4     # Kaggle: executor already serving on GPU 0 (serving/colab_setup.sh)
    python -m gates.q4 --cheap                    # hermetic checks only

The run is configs/qa_grpo_overfit.yaml; it writes runs/train/<run id>/.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from statistics import mean

from common.config import load_config
from gates.runner import ROOT, Check, main

CONFIG = ROOT / "configs" / "qa_grpo_overfit.yaml"
KILL_AFTER = 10  # checkpoint step at which the first process is killed


def _out():
    return ROOT / "runs" / "train" / load_config(CONFIG).run_id


# ---------------------------------------------------------------- hermetic

def overfit_config_uses_training_questions() -> str:
    cfg = load_config(CONFIG).data
    ids = set(cfg["train"]["problem_ids"])
    train = set(json.loads((ROOT / "data" / "splits_qa" / "train.json").read_text()))
    assert len(ids) == 16 and ids <= train, "overfit ids must be 16 training questions"
    assert cfg["train"]["reset_every"] == 1, "edits must be made against the original prompts, so rising reward means a better editor"
    assert cfg["train"]["feedback"] + cfg["train"]["reward_batch"] <= len(ids)
    return f"run {load_config(CONFIG).run_id}: 16 train ids, reset every step"


# ---------------------------------------------------------------- Kaggle

@lru_cache(maxsize=1)
def _train() -> list[dict]:
    """Train, kill the process once checkpoint-KILL_AFTER is saved, start it again, let it finish. Returns the step log."""
    cmd = [sys.executable, "-u", "-m", "editor.grpo", str(CONFIG)]
    shutil.rmtree(_out(), ignore_errors=True)  # a state restored from an earlier job would otherwise be resumed, not retrained
    log = open(ROOT / "runs" / "q4_train.log", "a")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    ckpt = _out() / f"checkpoint-{KILL_AFTER}" / "prompt_state.json"
    while not ckpt.exists():
        assert p.poll() is None, f"training exited (code {p.returncode}) before checkpoint {KILL_AFTER}: see runs/q4_train.log"
        time.sleep(10)
    time.sleep(5)  # let the checkpoint finish writing
    p.kill()
    p.wait()
    rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    assert rc == 0, f"resumed training exited with {rc}: see runs/q4_train.log"
    return [json.loads(l) for l in (_out() / "steps.jsonl").read_text().splitlines()]


def resumes_without_repeats() -> str:
    steps = [s["step"] for s in _train()]
    total = load_config(CONFIG).data["train"]["steps"]
    # TRL logs the step the trainer was on when killed, so steps after the checkpoint may appear twice; that is the one allowed repeat
    first = {}
    for i, s in enumerate(steps):
        first.setdefault(s, i)
    assert sorted(first) == list(range(total)), f"logged steps {sorted(first)} are not 0..{total - 1}"
    repeated = sorted({s for s in steps if steps.count(s) > 1})
    assert all(s > KILL_AFTER - 1 for s in repeated), f"steps up to the checkpoint were redone: {repeated}"
    return f"steps 0..{total - 1} all logged; redone after the kill (lost work, not double-counted): {repeated or 'none'}"


def reward_rises() -> str:
    by_step = {}
    for s in _train():
        by_step[s["step"]] = s  # the last run of a step wins
    rows = [by_step[i] for i in sorted(by_step)]
    early, late = rows[:10], rows[-10:]
    r0, r1 = mean(mean(s["rewards"]) for s in early), mean(mean(s["rewards"]) for s in late)
    f0, f1 = mean(s["bad_format"] for s in early), mean(s["bad_format"] for s in late)
    detail = f"mean reward {r0:+.3f} (first 10 steps) -> {r1:+.3f} (last 10); bad-format edits per step {f0:.1f} -> {f1:.1f}"
    assert r1 > r0, detail
    return detail


def lora_weights_changed() -> str:
    from safetensors.numpy import load_file

    last = max(_out().glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    w = load_file(str(last / "adapter_model.safetensors"))
    b = [abs(v).max() for k, v in w.items() if "lora_B" in k]  # LoRA B starts at zero: any nonzero value means it trained
    assert b and max(b) > 0, "LoRA B matrices are all zero"
    return f"{last.name}: {len(b)} LoRA B matrices, max |w| {max(b):.2e}"


CHECKS = [
    Check("overfit config: 16 training questions, edits against the originals", overfit_config_uses_training_questions),
    Check("a killed run resumes and logs every step", resumes_without_repeats, cheap=False),
    Check("reward rises on the overfit set", reward_rises, cheap=False),
    Check("LoRA weights changed", lora_weights_changed, cheap=False),
]

if __name__ == "__main__":
    raise SystemExit(main("q4", CHECKS))
