# PromptSmith

Train a small open model (Qwen 1.5B-3B) with GRPO to be the prompt editor inside GEPA-style prompt optimization, for multi-agent systems. The system under optimization is MapCoder (retrieval, planning, coding, debugging agents); the reward is how much the whole system improves on held-out problems after an edit.

Status: phase P0 (repo, CI, literature check). Results table goes here once there are results.

```
make test                       # venv + pytest + cheap gate checks (what CI runs)
python -m gates.p0              # the full P0 gate
python -m common.config configs/*.yaml   # run ids
```

Plan: `RL-trained prompt editor for multi-agent systems project plan.md`. Engineering rules for contributors and Claude Code: `CLAUDE.md`. Gate results: `docs/gates.md`. Prior work and the novelty verdict: `docs/related_work.md`.
