"""MapCoder as a MAS-PromptBench team (P4): its RealRunnerAdapter interface over our MapCoderEnv.

MapCoder is not one of the benchmark's teams, so "same protocol" holds only as far as this adapter matches theirs: their APPS
loader (first 20 tests, codeparrot/apps test split, interview) and their scorer read `model_output`, a fenced Python block,
exactly as for their own teams. Roles are MapCoder's five prompts. Imports nothing from MAS-PromptBench, so it is testable alone.
"""

from __future__ import annotations

import os

from envs.mapcoder.env import AGENTS, MapCoderEnv, load_prompts

TRIM = 2000


def _default_env() -> MapCoderEnv:
    from serving.client import LLMClient

    endpoint = (os.environ.get("TASK_ENDPOINTS") or "http://127.0.0.1:8000/v1").split(",")[0].strip()
    return MapCoderEnv(LLMClient(base_url=endpoint, model=os.environ.get("REFLECTRL_EXECUTOR_NAME", "executor")))


def to_problem(task_instance: dict) -> dict:
    io = task_instance["input_output"]
    assert not io.get("fn_name"), "MapCoder solves stdin/stdout problems only; this one is call-based"
    return {"id": int(task_instance["id"]), "question": task_instance["problem"], "inputs": io["inputs"], "outputs": io["outputs"]}


class MapCoderAPPSAdapter:
    topology = "mapcoder"
    dataset = "apps"

    def __init__(self, env: MapCoderEnv | None = None):
        self.env = env or _default_env()
        self.seeds = load_prompts()
        self.prompts = dict(self.seeds)

    def roles(self) -> list[str]:
        return list(AGENTS)

    def get_prompt(self, role: str) -> str:
        return self.prompts[role]

    def set_prompt(self, role: str, text: str) -> None:
        assert role in AGENTS, role
        self.prompts[role] = text

    def reset(self) -> None:
        pass  # no per-run state: every run_example starts from self.prompts

    def run_example(self, example) -> dict:
        inst = example.task_instance if hasattr(example, "task_instance") else example["task_instance"]
        rec = self.env.run_problem(self.prompts, to_problem(inst))
        return {"model_output": f"```python\n{rec['code']}\n```", "trajectory": rec,
                **{f"{a}_calls": [c for c in rec["calls"] if c["agent"] == a] for a in AGENTS}}  # fmt: skip

    def format_role_trace(self, role: str, output) -> str:
        calls = output.get(f"{role}_calls", []) if isinstance(output, dict) else []
        if not calls:
            return f"({role} was not reached)"
        c = calls[0]
        return f"Input:\n{c['input'][-TRIM:]}\n\nOutput:\n{c['output'][:TRIM]}"
