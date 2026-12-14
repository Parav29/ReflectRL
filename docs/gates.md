# Gate log

One line per gate result, failures included, with how each was fixed. A gate is passed only when
`python -m gates.pN` says so (report in `runs/gates/pN.json`, which is gitignored; this file is the record).

| Date | Gate | Result | Note |
| --- | --- | --- | --- |
| 2026-12-14 | P0 (cheap) | FAIL | `docs/related_work.md` did not exist yet. Fixed by writing the literature check |
| 2026-12-14 | P0 (cheap) | PASS | 28 tests green; run-id, related-work and CI-workflow checks pass |
| 2026-12-14 | P0 (full) | PASS | Committed as 1b1a4a4; the fresh-clone check ran `make test` green in a real clone. GitHub Actions has not run (no remote), so the plan's first P0 box stays open until it does |
| 2026-12-14 | P0 (full) | PENDING (superseded by the line above) |
| 2026-12-14 | P1 | FAIL | First install gave vLLM 0.35.0 (CUDA 13 build); torch said the driver (550, CUDA 12.4) is too old. Fixed by pinning vLLM 0.19.1 (CUDA 12 build, torch 2.10+cu128), after checking its wheel for `Qwen3_5` support |
| 2026-12-14 | P1 | FAIL | Sandbox test: set iteration order differed run to run. `python -I` ignores `PYTHONHASHSEED`; dropped `-I` |
| 2026-12-14 | P1 | FAIL | 10/50 reference solutions failed. Not the sandbox: 6 crash at startup on Python-3 incompatibilities and 4 print a different valid answer. Gate changed to a differential test against an unsandboxed control; 19/100 sampled references fail even without the sandbox (`docs/data_notes.md`) |
| 2026-12-14 | P1 | FAIL | Temperature 0 not reproducible across batches (15/32 prompts differ between identical batches). Tried prefix caching off and `VLLM_BATCH_INVARIANT=1`: no effect on this GPU (8.6). **Gate changed:** the plan's literal item (same prompt twice, repeat is a cache hit) stays pass/fail; the batch mismatch rate is now measured and recorded, not required to be zero. Judged at P2's 2-point test (`docs/executor_notes.md`) |
| 2026-12-14 | P0 (full) | PASS | Rerun on P1's commit e161223: the fresh clone's `make test` now also runs P1's tests and cheap checks ("old gates keep running") |
| 2026-12-14 | P1 (full, clean tree at e161223) | PASS | Rerun for the record: 96.5 calls/min, batch mismatch [16, 20] of 32. Its report said `dirty: true` because git state was read after the checks rewrote `executor_record.json`; runner fixed to read it before |
| 2026-12-14 | P0 (CI) | PASS | First GitHub Actions run, on b6781a0: https://github.com/Parav29/ReflectRL/actions/runs/49240085769. All 8 steps succeeded, including the Ubuntu `sysctl` user-namespace workaround and `make test`. Closes the plan's first P0 box |
| 2026-12-14 | P1 | PASS | 7 checks. 96 calls/min at batch 32 (62% of calls hit the 512-token cap, so optimistic); roughly 10 min per 1,000 fresh calls against the plan's 1-2. The cache-hit check read vLLM's own request counter. GitHub Actions still unrun (no remote) | Fresh-clone check passes on a committed scratch copy but cannot run in this repo until the first commit. Not yet run on GitHub Actions (no remote). Negative test: breaking the hash turns the gate red |
