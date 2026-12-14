# PromptSmith

RL-trained prompt editor for multi-agent systems. Full plan: `RL-trained prompt editor for multi-agent systems project plan.md`. Read the phase you are on before you start it.

## How work proceeds

- The build is 15 phases, P0 to P14. Each ends at a gate: `python -m gates.pN` writes `runs/gates/pN.json` and exits non-zero on any red check. A gate is passed only when the script says so.
- Red means stay. Fix a failed check inside the same phase; do not start the next phase on a red gate.
- Log every gate result, failures too, as one line in `docs/gates.md`.
- If a gate is still red after 1.5x its planned time, stop and use the phase's fallback from the plan.
- `make test` is the one command: venv, pytest, and the cheap checks of every `gates/pN.py`. CI runs exactly that.

## Rules that are easy to break

- **Test sets are opened once**, after the final stack is frozen. Every choice is made on dev.
- **One change per ladder rung**, as one config diff and one commit.
- **Run id = hash of the parsed config** (`common/config.py`). Every number in the report traces to a config and a run id. Do not change the hashing: `tests/test_config.py` pins it, because changing it orphans every recorded id.
- **No problem id appears in both the feedback batch and the reward batch** of a step. Executor calls go through one cached client.
- Report negative results and failed runs.

## Layout

Flat top-level packages run from the repo root (no install step): `common/` config loader, `gates/` phase gates, `envs/` (MapCoder env, sandbox), `prompts/mapcoder/`, `data/`, `blame/`, `editor/`, `mpb/` (MAS-PromptBench glue), `serving/`, `eval/`, `configs/` (one YAML per run), `runs/` (gitignored), `docs/`. Later phases fill the empty directories; do not add code to one before its phase.
