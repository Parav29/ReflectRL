# Gate log

One line per gate result, failures included, with how each was fixed. A gate is passed only when
`python -m gates.pN` says so (report in `runs/gates/pN.json`, which is gitignored; this file is the record).

| Date | Gate | Result | Note |
| --- | --- | --- | --- |
| 2026-12-14 | P0 (cheap) | FAIL | `docs/related_work.md` did not exist yet. Fixed by writing the literature check |
| 2026-12-14 | P0 (cheap) | PASS | 28 tests green; run-id, related-work and CI-workflow checks pass |
| 2026-12-14 | P0 (full) | PASS | Committed as 1b1a4a4; the fresh-clone check ran `make test` green in a real clone. GitHub Actions has not run (no remote), so the plan's first P0 box stays open until it does |
| 2026-12-14 | P0 (full) | PENDING (superseded by the line above) | Fresh-clone check passes on a committed scratch copy but cannot run in this repo until the first commit. Not yet run on GitHub Actions (no remote). Negative test: breaking the hash turns the gate red |
