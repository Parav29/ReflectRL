# Decisions

What was decided, why, and by whom. Newest last within each part.

## Made while building (any of these can be vetoed)

| Date | Decision | Why |
| --- | --- | --- |
| 2026-12-14 | The claim is the combination: blame-guided editing, an RL-trained editor, held-out reward, transfer to unseen teams | RL-trained editors for a single prompt already exist (`docs/related_work.md`) |
| 2026-12-14 | Sandbox uses Linux namespaces and rlimits, not containers | No container runtime on this machine. It does not hide the filesystem |
| 2026-12-14 | vLLM pinned to 0.19.1 | Driver is CUDA 12.4; the current release needs CUDA 13 |
| 2026-12-14 | Sandbox gate compares against an unsandboxed run of the same code | 19 of 100 sampled reference solutions fail even without the sandbox |
| 2026-12-14 | P1 gate records the batch mismatch rate at temperature 0 instead of requiring zero | Could not make it reproducible on this GPU. **This loosens a gate** (`docs/executor_notes.md`) |

## 2026-12-14: training data, thinking mode, run size (made by the user)

**1. Train on the APPS test split, minus MAS-PromptBench's problems.** Confirmed by the user.
Checked against the benchmark's source (commit ca336b1): it loads `codeparrot/apps` **split=test, difficulty=interview** and fixes 250 problem ids
(150 train, 50 validation, 50 evaluation; `benchmarks/apps/apps_splits.json`). All 250 are saved in `data/mpb_apps_ids.json`.
Our training problems come from the same split but must exclude all 250, not only the 50 evaluation ids, so nothing we tune on overlaps their pool.
The n-gram overlap filter from the plan still applies on top.

**2. Thinking stays off.** The user's rule was: match the benchmark if it is public, otherwise turn thinking on. It is public, and it runs Qwen3.5-9B
with `enable_thinking: False` (`core/llm.py`, `core/settings.py`), so our current setting already matches.

The benchmark's other decoding settings differ from ours, and these matter for comparing numbers:

| Setting | MAS-PromptBench | Ours now |
| --- | --- | --- |
| temperature | 0.0 for evaluation, 0.2 for optimizer rollouts | 0 |
| top_p | 0.9 | server default |
| repetition_penalty | 1.05 | none |
| max output tokens per call | 32,768 | 512 (62% of calls hit it) |
| scoring | first 3 tests per problem in the run protocol (20 in the dataset loader) | not built yet |

The 512-token cap is the one that matters. It truncates most calls and would make our numbers incomparable to theirs. Raising it makes calls slower,
so it is tied to the run-size decision below. Decide it at P2 when the real call length is measured.

**3. Smaller runs for now.** Reward batch and debug rounds are cut to fit one A5000 (GPU 0). Revisit at P5 when the budget is re-done.
