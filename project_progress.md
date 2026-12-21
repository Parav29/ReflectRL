# Progress

> **21 Dec 2026.** Plan `plan.md`: 3-agent HotpotQA team, Qwen2.5-3B executor, Qwen2.5-1.5B editor, no-RL baseline vs six RL policies, transfer. Q0-Q2 passed; Q3 (blame, B1) rerunning on Kaggle with luck-corrected blame, then Q4. Current state and results: `README.md`. Everything below describes the MapCoder build, now unused.

Last updated 2026-12-14 (evening). Plan: `RL-trained prompt editor for multi-agent systems project plan.md`. Gate-by-gate log: `docs/gates.md`. Decisions: `decisions.md`.

PromptSmith trains a small open model (Qwen 1.5B-3B) with GRPO to be the prompt editor inside GEPA-style optimization of a multi-agent system (MapCoder), rewarded by how much the whole system improves on held-out problems.

## Done so far

- Checked the plan against the literature and against this machine, then updated it.
- Built P0: repo skeleton, config loader, gate runner, CI, literature check.
- Built P1: code sandbox, judge, Qwen3.5-9B server script, cached client.
- Pushed to GitHub; the first Actions run is green.
- Settled the training data, thinking mode and run size, and saved MAS-PromptBench's 250 APPS ids in `data/mpb_apps_ids.json`.

## Where we are

| Phase | What | Status |
| --- | --- | --- |
| P0 | Repo, CI, literature check | **Done.** Gate passes |
| P1 | Sandbox and executor | **Done** on the A5000. On Colab's T4 the executor is the 4-bit AWQ model (`decisions.md`); P1's full gate not rerun there |
| P2 | MapCoder environment | **Built, gate running.** Env, vendored original, 5 prompt files (byte-identical to the original), lenient XML fallback, 2,048-token cap. Cheap gate passes; the full gate keeps being cut off by free Colab sessions (about an hour each) and now resumes |
| P3 | Data and splits | **Built, waiting on data.** Splits, 10-gram overlap filter, reference check (running on Colab, resumable), frozen hashes, gate. **Blocked:** Test B is empty (LiveCodeBench ends April 2025; Qwen3.5-9B came out March 2026) |
| P4 | MAS-PromptBench harness | **Glue built:** MapCoder adapter for their bridge, `promptsmith` stub method, launcher that registers both at run time (`mpb/`), pinned fetch script. Not run yet. **Blocked:** the published GEPA rerun needs a reflection model. Their protocol scores on its test split (= our locked Test A), so the stub-equals-R0 check must run on validation ids |
| P5 | Baselines and noise floor | Tools built: noise floor (`eval/noise.py`), optimization loop for any editor (`editor/optimize.py`), stats (`eval/stats.py`). Needs P2-P4 |
| P6 | Reward and editor I/O | **Built.** Reward, editor template, parser, disjoint batches; unit-tested. Model-backed checks need P5 numbers |
| P7 | Blame | **Built.** Oracle swap with pluggable oracles. Needs an oracle model to mean anything |
| P8 | RL plumbing | **Built.** TRL GRPO wired to the env; trains, checkpoints and resumes on a tiny CPU model. Overfit config ready (`configs/editor_overfit.yaml`); needs Kaggle (token pending) |
| P9-P14 | Training, bake-off, final benchmark, write-up | Not started |

About 100 tests; the sandbox ones need Linux (Colab or CI). `make test` runs them and every gate's cheap checks, and CI runs exactly that.

## What exists

- **Config loader** (`common/config.py`): a run id is the hash of the parsed config. Changing the hashing is guarded by a pinned test.
- **Gate runner** (`gates/`): `python -m gates.pN` writes a pass/fail JSON report; `--cheap` is what CI reruns.
- **Sandbox** (`envs/sandbox/`): untrusted Python runs with no network, a wall-clock limit, a CPU limit and a memory limit, built from Linux namespaces and rlimits because there is no container runtime on this machine. A stdin/stdout judge sits on top.
- **Executor** (`serving/`): Qwen3.5-9B served by vLLM on one GPU, bound to localhost, behind a cached client.
- **Literature check** (`docs/related_work.md`): 19 entries, verdict **REFRAMED**.

## What the plan said versus what was measured

- **Novelty.** RL-trained prompt editors already exist for a *single* prompt (DCAPO, RLPE). The claim is now the combination: blame-guided editing, an RL-trained editor, held-out reward, and transfer to unseen multi-agent teams. The search was not exhaustive, and most papers were read only partly.
- **Speed.** One RTX A5000 serves the executor at about 96 calls/min at batch 32, and 62% of test calls hit the 512-token cap, so that is optimistic. A step of about 1,000 fresh calls is roughly 10 minutes, against the plan's 1-2. Caching lowers it by an amount P2 will measure.
- **Reproducibility.** Temperature 0 is exact for the same prompt run twice and for cache hits, but across batches about half of 32 prompts differ between identical batches. Prefix caching off and vLLM's batch-invariant mode did not help on this GPU. The mismatch rate is recorded rather than required to be zero, which is a change to the gate that is open to veto.
- **Data.** In the APPS train split, 1,371 of the 1,376 stdin introductory and interview problems carry exactly one test, and in 85% of those it is the example printed in the statement. The plan's partial-credit reward would be almost binary there. The test split has real hidden tests (median 81 in the part sampled).
- **Reference solutions.** 19 of 100 sampled test-split references fail even without the sandbox (old Python 3.6-era code, or "print any valid answer" problems). P3 needs a reference-verified filter.
- **Driver.** The NVIDIA driver is 550 (CUDA 12.4), so vLLM is pinned to 0.19.1; the current release is built for CUDA 13 and will not start.

Details and caveats: `docs/executor_notes.md`, `docs/data_notes.md`.

## Open decisions

Settled on 2026-12-14 (`decisions.md`): train on the APPS test split minus MAS-PromptBench's 250 ids, thinking stays off (the benchmark runs it off), smaller runs on GPU 0.

1. **Output-token cap.** Our executor caps calls at 512 tokens and 62% hit it; the benchmark allows 32,768. Raising it slows everything, so decide at P2 once real call lengths are measured.
2. **Compute.** Settled 2026-12-14: free T4s only, Colab for development and evaluation, Kaggle (2x T4) for training, with a scaled-down plan (`decisions.md`).

## Known limits

- The sandbox does not hide the filesystem from the program under test, and a fork bomb is stopped only by the wall-clock timeout. Worth closing before an RL-trained editor could learn to exploit it.
- Everything so far runs on one executor GPU. Nothing has been trained yet; there are no results.

## Run it

```
make test                                  # venv, pytest, every gate's cheap checks
bash data/fetch_apps.sh                    # raw APPS (about 1.4 GB, gitignored)
bash serving/setup_serve_env.sh            # vLLM env and Qwen3.5-9B weights (about 19 GB)
bash serving/launch_executor.sh            # then: python -m gates.p1
```
