# Progress

Last updated 2026-12-14. Plan: `RL-trained prompt editor for multi-agent systems project plan.md`. Gate-by-gate log: `docs/gates.md`. Decisions: `decisions.md`.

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
| P0 | Repo, CI, literature check | **Done.** Gate passes, including a real fresh clone running `make test`. GitHub Actions run on b6781a0 is green |
| P1 | Sandbox and executor | **Done.** 7 checks pass (see below) |
| P2 | MapCoder environment | Next. Decisions settled (see "Open decisions"); two smaller ones remain |
| P3 | Data and splits | Not started. Findings in `docs/data_notes.md` change its design |
| P4 | MAS-PromptBench harness | Not started |
| P5 | Baselines and noise floor | Not started. This is the go/no-go for the whole project |
| P6-P8 | Reward, blame, RL plumbing | Not started |
| P9-P12 | Training ladder and algorithm bake-off | Not started |
| P13-P14 | Final benchmark, write-up and release | Not started |

62 tests pass. `make test` runs them and every gate's cheap checks, and CI runs exactly that.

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
2. **Compute beyond one GPU.** GPU 1 is shared (about 16 GB in use by someone else). A second free A5000 would let the executor and the editor training run side by side.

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
