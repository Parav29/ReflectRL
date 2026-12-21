# RL-trained prompt editor for multi-agent systems: project plan

> **Superseded on 20 Dec 2026 by `plan.md`** (multi-hop QA team, small executor). Kept for the record.

Dec 13, 2026 · @Neeraj Solanki

*Revised 14 Dec 2026 after the P0 literature check (`docs/related_work.md`): the novelty claim is reframed as a combination, transfer is a co-headline, the bake-off starts at four methods, and the "lower cost" resume claim is dropped.*

## Overview

Working name: **PromptSmith**. We train a small open model (Qwen 1.5B–3B) with GRPO to act as the prompt editor inside GEPA-style prompt optimization. The editor reads an agent's failed trajectories plus its current system prompt and writes a better prompt. Its reward is how much the whole multi-agent system improves on held-out problems after the edit.

The main system we optimize is [MapCoder](https://github.com/Md-Ashraful-Pramanik/MapCoder) (ACL 2024). It is a published coding pipeline with four agents: retrieval, planning, coding and debugging. Hidden unit tests grade every answer, so the reward is objective and gives partial credit. We benchmark through [MAS-PromptBench](https://github.com/juyangbai/MAS-PromptBench) (2026), which runs 8 prompt optimizers on multi-agent systems under one protocol. That means PromptSmith is compared against published methods, not baselines we wrote ourselves.

**Research questions**

1. **RQ1 (gap, co-headline):** Does RL training close the gap between a small editor and a frontier editor? Measured as the share of frontier-GEPA's gain that the trained 3B editor recovers, at equal rollout budget. Stretch goal: does the trained editor *exceed* the frontier reflector on MapCoder? GEPA's reflector is never optimized against the real outcome, so it might. If it does not, "gap recovered" is the result.
2. **RQ2 (blame):** Does counterfactual blame (replaying the pipeline with one agent's output corrected) beat editing a random agent or all agents at once? Blame with untrained editors already exists in prior work (CREDIT), so we also run blame with an *untrained* editor (M7) to tell a blame gain apart from a gain from RL.
3. **RQ3 (transfer, co-headline):** Does the trained editor help on agent systems it never saw in training, with no frontier-model calls at deployment? We found no prior work that tests this for an RL-trained editor, and it is the practical reason to train an editor instead of calling a frontier reflector each time.
4. **RQ4 (robustness):** Do the optimized prompts still help when the frozen executor model is swapped?

**What's new compared with prior work.** [GEPA](https://arxiv.org/abs/2507.19457) (ICLR 2026) showed that reflective prompt evolution beats GRPO on model weights, but it relies on an untrained, usually frontier, reflection model. RL-trained prompt editors do exist for a *single* prompt: DCAPO (Aug 2026) and RLPE (Oct 2026) train a small model with GRPO to rewrite prompts from a frozen system's failures and traces. Multi-agent optimizers with credit assignment exist too (CREDIT, CANTANTE, [TRUCE](https://icml.cc/virtual/2026/poster/61502)), but their editors are untrained. PromptSmith combines them: counterfactual blame picks the agent, an RL-trained small editor writes the edit, the reward is measured on held-out problems, and the trained editor is tested on multi-agent teams it never saw. We did not find that combination published as of 14 Dec 2026. The search was not exhaustive (see `docs/related_work.md`); repeat it before the write-up.

## Environment: MapCoder as the system under optimization

MapCoder becomes a gym-style environment. `evaluate(prompts, problems)` returns each problem's hidden-test pass rate and the full trajectories. Nothing else changes between runs, so any score change comes from the prompts.

| Agent | Prompt we optimize | What it decides | Failure we expect to see |
| --- | --- | --- | --- |
| Retrieval | `prompts/mapcoder/retrieval.md` | Recalls k similar problems with solutions and names the algorithm | Recalls the wrong technique (greedy for a DP problem) |
| Planning | `prompts/mapcoder/planning.md` | A step-by-step plan for each exemplar, with a self-scored confidence | Plan skips constraints or edge cases; overconfident score |
| Coding | `prompts/mapcoder/coding.md` | Code from the chosen plan, reading stdin and writing stdout | I/O format mistakes, off-by-one errors |
| Debugging | `prompts/mapcoder/debugging.md` | Fixes the code from failing sample tests, up to t rounds | Patches one symptom and breaks other cases |

Running the sample tests and choosing which plan to try next are code, not prompts.

**Changes we make to MapCoder first**

- **Vendor it.** The authors no longer maintain the repo and point to their successor, CodeSIM. We copy MapCoder in and move its four inline prompts out of `MapCoder.py` into template files.
- **Executor model:** a frozen **Qwen3.5-9B** served with vLLM at temperature 0. This is the same task model MAS-PromptBench uses, so our numbers line up with its published ones.
- **Cap the cost:** k = 2 exemplars and t = 3 debug rounds (the paper's defaults are 3 and 5). That keeps each problem to about 11 calls at most.
- **Sandbox:** generated code runs in a container with no network, plus time and memory limits.
- **Reward signal:** the fraction of hidden tests passed during training (partial credit), and strict pass@1 for reported results.
- **Caching and logging:** scores are cached by (prompt hash, problem id), and each agent's input and output, the test logs and the final verdict are saved as JSONL. These are what the editor reads.

## Method

One training step has four parts: run the system, blame one agent, let the editor propose several edits, and reward each edit by its measured improvement on problems the editor did not see.

&#91;embedded content: PromptSmith training loop · one GRPO step\]

Only the editor's weights change. The executor, solver and blame module stay fixed, and the edit that scores best on unseen problems becomes the agent's new prompt.

**1. Run.** Execute the current prompt set on a *feedback batch* of 8 problems and collect trajectories.

**2. Blame (counterfactual replay).** For each failed problem and each agent *a*, rerun the pipeline with agent *a*'s output swapped for an *oracle output*, then check whether the problem now passes. Oracle outputs come from the same agent role run by a frontier model. For Coding, the dataset's reference solution can also be used. An agent's blame score is the share of failures fixed by swapping its output alone, and the agent with the highest score is the one we edit. Everything upstream of the swapped agent comes from cache, so blame costs about one extra partial run per failure. Oracle outputs are cached once per problem, so the frontier API bill stays fixed.

**3. Edit.** The editor policy πθ gets the target agent's current prompt, up to 4 failed trajectories (trimmed to that agent's input and output plus the solver verdict), and its blame score. It writes a short diagnosis, then the full new prompt between `<prompt>` tags. We sample G = 6 edits for each step.

**4. Reward.** Score each edited prompt set on a separate *reward batch* of 16 problems, drawn fresh each step and never shown to the editor:

```latex
r_i = \big(S(P_i) - S(P_0)\big) - \lambda_{reg}\,\mathrm{Reg}(P_i) - \lambda_{len}\,\max\!\big(0,\ |P_i| - L\big) - \lambda_{fmt}\,\mathbb{1}[\text{bad format}]
```

- S = mean hidden-test pass rate on the reward batch (partial credit per problem).
- Reg = share of problems the old prompt fully solved that the new prompt breaks. This term stops the editor from trading old wins for new ones.
- The length term discourages prompt bloat past L tokens (start with L = 1.5 × the original prompt's length).
- Starting weights to tune: λ\_reg = 0.5, λ\_len = 0.001 per token, λ\_fmt = 1.

**Training.** GRPO over the G edits, with group-mean baseline and no value network. Use LoRA (rank 32) on Qwen2.5-3B-Instruct, KL penalty 0.02 against the starting model, and TRL's `GRPOTrainer` with a custom reward function that calls the environment. Accepted edits are kept with probability proportional to reward, so the prompt state also evolves during training. Every 50 steps we reset to the original prompts so the editor learns to improve both weak and strong prompts.

**Warm start (optional, saves compute).** Before RL, run GEPA with a frontier reflector on the training split and keep its edits that improved the score. Do a short supervised fine-tune of the editor on those (failures → edit) pairs. Report results with and without this warm start, since it is an ablation in its own right.

## Phased build plan with gates

The build runs as 15 phases (P0–P14) over 9 weeks, starting Mon 14 Dec 2026. Each phase ends at a gate: a set of automated checks that must all pass before the next phase starts. Nothing is built in one shot. Each phase adds one layer, tests it, and only then becomes the base for the next.

**How a gate works**

1. **Every gate is a script.** `python -m gates.pN` runs the phase's checks and writes a pass/fail JSON report to `runs/gates/pN.json`. A gate is passed only when the script says so, not when it looks fine.
2. **Red means stay.** A failed check gets fixed inside the same phase. The next phase does not start on a red gate, even partly.
3. **Old gates keep running.** CI reruns the cheap checks of every passed gate on each commit (the expensive ones nightly), so a later change can't silently break an earlier layer.
4. **Write it down.** Each gate result, including failures and how they were fixed, gets one line in `docs/gates.md`. This becomes the project's engineering log.
5. **Timebox.** If a gate is still red after 1.5× its planned time, stop and use the phase's fallback instead of pushing on.

Tick a gate's boxes below as its checks pass.

&#91;embedded content: Phase map · 15 phases in 5 stages, one gate per stage shown\]

Work flows left to right only after a stage's gate turns green. The headline check of each gate is shown; the full checklists follow.

### Stage 1 · Foundation (P0–P4, 14–27 Dec)

The goal of this stage is an environment you can trust: same input, same score, every time. No training happens here.

#### P0 · Repo, CI and literature check (14–15 Dec)

**Build:** the `promptsmith` repo skeleton from the Repo structure section, `pytest` + CI (GitHub Actions), the `gates/` package with an empty `p0` check, a config loader that hashes each YAML into a run id, and `docs/related_work.md`.

**Gate P0**

- [x] CI runs green on a fresh clone with one command (`make test`). *Passes in a real local fresh clone and on GitHub Actions (run 49240085769, commit b6781a0)*
- [x] The same config always gives the same run id, and a one-character change gives a different one
- [x] `related_work.md` lists every RL-trained prompt editor or reflector found. Verdict written: the idea is still new, or the contribution has been reframed. *Verdict: REFRAMED. The script checks structure only; completeness is a human call*

**If it fails:** if prior work already covers the core idea, switch to the fallback framing in Risks before writing any code.

#### P1 · Sandbox and executor (16–17 Dec)

**Build:** the code sandbox (a container with no network, CPU time and memory limits) and the vLLM server for Qwen3.5-9B behind one cached client.

**Gate P1**

- [x] 50 APPS reference solutions pass all their tests in the sandbox (proves the runner is correct). *The 50 come from 100 sampled problems, picked by whether the reference also passes in a plain unsandboxed subprocess; 19 of the 100 failed that control, so P3 needs a reference-verified filter (`docs/data_notes.md`)*
- [x] 50 deliberately broken solutions fail: wrong answer, crash, infinite loop and memory blow-up are each caught and labeled correctly
- [x] A program that tries to open a network socket is blocked
- [x] The same prompt at temperature 0 gives identical output twice, and the second call is a cache hit. *Met for the same prompt run twice. Across batches it is not reproducible on this GPU (17–19 of 32 prompts differ between identical batches); this is recorded, not fixed (`docs/executor_notes.md`), and P2's 2-point test is where it gets judged*
- [x] Throughput is measured and written down (calls per minute at batch 32). This number replaces the guesses in Compute. *96 calls/min; Compute section updated*

**If it fails:** if the sandbox can't be made reliable in 2 days, use the execution harness that ships with APPS or LiveCodeBench instead of a custom one.

#### P2 · MapCoder environment (18–20 Dec)

**Build:** vendor MapCoder, move its 4 prompts into `prompts/mapcoder/*.md`, and wrap it as `Env.evaluate(prompts, problems)` with JSONL trajectory logging.

**Gate P2**

- [ ] Prompts loaded from files are byte-identical to the original inline strings (diff test)
- [ ] Our wrapper and the original MapCoder code give the same pass/fail on 30 problems with the same model
- [ ] 100 APPS problems: two full runs agree to within 2 points of pass@1
- [ ] Every trajectory record passes schema validation (each agent's input and output, test logs, verdict)
- [ ] Rerunning an unchanged prompt set costs zero executor calls (100% cache hits)

**If it fails:** if runs disagree by more than 2 points at temperature 0, look for nondeterminism (vLLM batching, sandbox timeouts) before moving on. That noise would swamp every later result.

#### P3 · Data and splits (21–23 Dec)

**Build:** APPS and LiveCodeBench loaders, the overlap filter, and the frozen split files with their sha256 hashes.

**Gate P3**

- [ ] Train, dev and test ids don't intersect (checked by script, not by eye)
- [ ] No training problem has more than 50% 10-gram overlap with any test problem
- [ ] Every Test B problem's release date is after the executor's training cutoff
- [ ] The split hashes are committed, and a test fails if any split file changes

**If it fails:** too few post-cutoff LiveCodeBench problems means Test B shrinks; report its size and its wider confidence interval.

#### P4 · MAS-PromptBench harness (24–27 Dec)

**Build:** install MAS-PromptBench, register MapCoder as a team, and add the `promptsmith` optimizer stub. Three facts from the P0 check to settle here: MapCoder is *not* part of the benchmark, so "same protocol" holds only if we match its protocol closely; the benchmark's own reflection model is Qwen3.5-122B-A10B-FP8 (per its README), which will not fit on our GPUs, so reproduce with an API-hosted equivalent and record the difference (M2's frontier editor is a separate choice); and its protocol is 600 rollouts per job against our 1,500, so decide whether the transfer cells use 600.

**Gate P4**

- [ ] Our rerun of one published cell (GEPA, sequential APPS team, Qwen3.5-9B) lands within the paper's reported range
- [ ] The stub optimizer returns the base prompts unchanged, and the harness then scores exactly R0
- [ ] MapCoder runs through the harness and through our own `Env` with the same scores

**If it fails:** if the published number won't reproduce, open an issue with the authors, record the gap, and report all results relative to our own rerun.

### Stage 2 · Baselines and noise floor (P5, 28 Dec – 3 Jan)

This stage answers two questions before any RL: is there room to improve, and how big a change can we actually detect? **This is the go/no-go for the whole project.** Without headroom between the untrained 3B editor and frontier GEPA, nothing downstream is relevant, and multi-agent gains are known to be smaller than single-agent ones, so do not assume it. If both the gate and its fallback fail, stop and rethink before spending training compute.

#### P5 · Baselines and noise floor

**Build:** run ladder rungs R0 and R1 and methods M1 and M2 on dev, 3 seeds each. Then measure the noise floor: score the *same* prompt set 10 times on different random reward batches, and once more by re-running a fixed batch.

**Gate P5**

- [ ] All four baselines finished 3 seeds each, and the dev pass@1 spread across seeds is recorded
- [ ] Headroom: M2 (frontier GEPA) beats R1 (untrained 3B GEPA) by at least 3 points on dev
- [ ] Noise floor written down: the standard deviation of reward for an unchanged prompt on a 16-problem batch, and on a 32-problem batch
- [ ] The noise floor is clearly smaller than the M2−R1 gap (target: under a third of it). Otherwise the reward can't tell good edits from lucky ones
- [ ] The ledger's R0 and R1 rows are filled in

**If it fails:** too little headroom → move training and dev to APPS interview and competition problems and rerun P5. Too much noise → raise the reward batch to 32, or use paired scoring on a fixed batch per step, then rerun the noise check.

### Stage 3 · RL readiness (P6–P8, 4–10 Jan)

Every part of the training loop gets tested on its own before they're joined. Most failed RL projects fail here: the reward is wrong or the plumbing is broken, and it only shows up after days of training.

#### P6 · Reward function and editor I/O (4–5 Jan)

**Build:** the reward function, the editor prompt template, and the parser that pulls the new prompt out of the editor's output. No training yet.

**Gate P6**

- [ ] Unchanged prompt → reward within the P5 noise floor of zero
- [ ] Deliberately damaged prompt (a key instruction deleted) → clearly negative reward
- [ ] A known-good frontier-GEPA edit from P5 → positive reward
- [ ] An edit that breaks previously solved problems is pulled down by the regression term
- [ ] Oversized and unparseable outputs get the length and format penalties
- [ ] Untrained 3B editor on 100 inputs: under 5% of outputs fail to parse
- [ ] No problem id ever appears in both the feedback batch and the reward batch (assertion on 1,000 sampled steps)

**If it fails:** if the untrained editor's outputs often won't parse, simplify the output format (only `<prompt>` tags, no diagnosis) before doing anything else.

#### P7 · Blame module (6–7 Jan)

**Build:** oracle-swap replay, with oracle outputs generated once and cached.

**Gate P7**

- [ ] Injected-fault test: damage one agent's prompt at a time (20 faults per agent). Blame names the damaged agent at least 80% of the time
- [ ] On base prompts, blame scores are written down for each agent (this shows where MapCoder actually fails)
- [ ] Cost per blame call measured, and it fits the per-step budget

**If it fails:** below 80% means blame falls back to a simpler rule (the first agent whose oracle swap fixes the problem), and rung R8 compares that rule against round-robin.

#### P8 · RL plumbing smoke test (8–10 Jan)

**Build:** environment reward wired into TRL, checkpointing, logging to Weights & Biases.

**Gate P8**

- [ ] **Overfit test:** train on 4 fixed problems for 50 steps; reward rises clearly. If the loop can't overfit a tiny set, something is broken
- [ ] Loss-scale unit test passes for every loss type used in the bake-off (catches the GSPO trap)
- [ ] Stop and resume from a checkpoint gives the same next-step loss as an uninterrupted run
- [ ] One full step at the real size (6 edits × 16 problems) is timed, and 300 steps fit the compute plan
- [ ] A run killed midway leaves no corrupted cache or log files

**If it fails:** if the overfit test fails, check the reward sign, the advantage calculation and whether the LoRA weights actually change, in that order.

### Stage 4 · Training (P9–P12, 11–31 Jan)

This stage walks up the improvement ladder one rung at a time. Each rung already has its own keep-or-revert rule. Each phase gate adds health checks on the runs, so a number that looks good can't come from a broken run.

**Health checks on every training run (part of every Stage 4 gate)**

- KL to the reference stays under the set limit, and policy entropy doesn't collapse toward zero
- No more than 30% of groups have zero reward variance (otherwise the run isn't learning from them)
- Mean edit length stays under the cap, and a sample of 20 edits is read by hand for reward hacking (for example prompts that special-case sample tests)
- A run that fails any of these is marked failed in the ledger, even if its dev score went up

#### P9 · Ladder R2–R6: reward and setup (11–17 Jan)

**Gate P9**

- [ ] R2 (vanilla GRPO) beats R1 on dev beyond the noise floor. If plain RL can't beat the untrained editor, stop and go back to P6
- [ ] Rungs R3–R6 each screened (2 seeds), and every keeper confirmed (3 seeds)
- [ ] Ledger rows R2–R6 filled, with a one-line reason for each revert
- [ ] Health checks pass on every kept run

#### P10 · Ladder R7–R9: editing behavior (18–21 Jan)

**Gate P10**

- [ ] Rungs R7–R9 screened and decided
- [ ] The R9 stack is frozen as the base for the bake-off: config hash recorded
- [ ] Health checks pass on every kept run

#### P11 · Algorithm bake-off (22–28 Jan)

**Gate P11**

- [ ] A1, A4, A5 and A7 screened on the R9 stack at the same executor-call budget (2 seeds each); A2, A3, A6 and A8 only if budget remains after the RQ3 transfer cells
- [ ] Top 3 confirmed on the 3B editor (3 seeds each)
- [ ] Winner chosen by dev pass@1. GRPO stays the default unless the winner beats it beyond the noise floor
- [ ] Bake-off table filled: final score, sample efficiency, seed spread, collapses, GPU-hours

#### P12 · Ladder R10–R12 and freeze (29–31 Jan)

**Gate P12**

- [ ] Rungs R10–R12 decided
- [ ] Final stack frozen: one config file, its hash and the editor checkpoint tagged in git
- [ ] The final stack beats R1 on dev in all 3 seeds
- [ ] Ledger complete; the waterfall chart can be drawn from it

**If a Stage 4 gate fails:** a rung that can't be made to work in 1.5× its time is reverted and logged, and the ladder moves on. A rung failing is a result; skipping the gate is not.

### Stage 5 · Evaluation and release (P13–P14, 1–14 Feb)

The test sets are opened exactly once, here, with every method's configuration already frozen.

#### P13 · Final benchmark (1–7 Feb)

**Build:** run M0–M7 on Test A and Test B, then the MAS-PromptBench transfer cells, the model-swap test and the ablations. Every run starts from a frozen config hash.

**Gate P13**

- [ ] Every planned run finished, or its failure is logged with the reason
- [ ] Sanity check: R0's test score sits near its dev score (a big gap points to a split or harness bug)
- [ ] `eval/stats.py` produces every results table and plot from the raw run files with one command
- [ ] Confidence intervals and McNemar tests computed for M5 vs M2 and M5 vs M3
- [ ] Test sets were used only once per method (checked from the run logs)

#### P14 · Write-up and release (8–14 Feb)

**Gate P14**

- [ ] A fresh clone on a clean machine reproduces one headline number by following only the README
- [ ] Editor LoRA on Hugging Face with a model card
- [ ] `docs/report.md` covers RQ1–RQ4, the bake-off, the ladder waterfall, failed rungs and 20 before/after prompt examples
- [ ] Someone who hasn't seen the project reads the report and can say what the main result is
- [ ] Resume line filled with the real X, Y and N

## Benchmarks

Training uses only APPS problems run through MapCoder, drawn from the APPS test split with MAS-PromptBench's 250 problem ids removed (`decisions.md`). Every claim is tested on data the editor never touched: MAS-PromptBench's fixed evaluation ids, fresh LiveCodeBench problems, and multi-agent teams the editor never saw.

| Split / task | System | Source | Used for |
| --- | --- | --- | --- |
| Train | MapCoder | APPS **test** split, stdin problems, excluding the 250 MAS-PromptBench ids in `data/mpb_apps_ids.json` (the train split has one test per problem; see `docs/data_notes.md`) | Feedback and reward batches during RL and GEPA |
| Dev | MapCoder | MAS-PromptBench's APPS optimization split | Picking checkpoints and hyperparameters |
| Test A (locked) | MapCoder | MAS-PromptBench's APPS evaluation ids | Headline numbers, comparable with the paper |
| Test B (locked) | MapCoder | LiveCodeBench problems released after Qwen3.5-9B's training cutoff | Checks the gains aren't from memorized problems |
| Near transfer | MAS-PromptBench's own coding teams (sequential and centralized) | APPS, LiveCodeBench | RQ3: same domain, different agents and prompts |
| Far transfer | MAS-PromptBench sequential teams | BFCL and ToolHop (tool calling), HotpotQA (reasoning) | RQ3: different domains entirely |

**Why this setup holds up**

- **Objective reward.** Hidden unit tests decide pass or fail, with no LLM judge in the loop.
- **Comparable numbers.** Test A uses the benchmark's own ids and task model, so our GEPA rerun can be checked against the paper.
- **Contamination check.** Test B only contains problems published after the executor's cutoff. A gain that shows up on APPS but vanishes on Test B points to memorization.
- **Overlap check.** We remove any APPS training problem whose statement nearly matches a test problem (by n-gram overlap) before freezing the splits.

## Experiments

Every method gets the same optimization budget: **1,500 full pipeline runs**, counting blame replays. The cost of training the editor is reported separately, because it is paid once and reused on new systems.

**Main comparison (RQ1)**

| # | Method | Editor | Why it's here |
| --- | --- | --- | --- |
| M0 | Base MapCoder prompts | none | Floor |
| M1 | MAS-MIPRO + one more MAS-PromptBench optimizer (MASPO or MAPRO) | as in the benchmark | Published methods under the same protocol |
| M2 | MAS-GEPA | frontier (Claude Sonnet or GPT-class via API) | Ceiling we try to approach |
| M3 | MAS-GEPA | Qwen2.5-3B, untrained | What a small editor does without RL |
| M4 | MAS-GEPA | Qwen2.5-3B, SFT warm start only | Separates imitation from RL |
| M5 | MAS-GEPA | **PromptSmith 3B (SFT + GRPO)** | Main method |
| M6 | MAS-GEPA | PromptSmith 3B (GRPO only) | Is the warm start needed? |
| M7 | MAS-GEPA + counterfactual blame | Qwen2.5-3B, untrained | Separates the effect of blame from the effect of RL (blame with untrained editors already exists in prior work) |

Headline metric, the **gap recovered**: (M5 − M3) / (M2 − M3).

Stretch metric: M5 − M2 on Test A (paired bootstrap, Holm-corrected). A positive value beyond the noise floor means the trained editor beat the frontier reflector.

**Ablations (RQ2, reward design)**

- Choosing the agent to edit: counterfactual blame vs. a random agent vs. all agents at once vs. GEPA's round-robin. Run with the trained editor and, for blame vs. random, also with the untrained editor (M7).
- Reward: with and without the regression penalty Reg, and showing the feedback batch to the editor vs. hiding it, to measure overfitting to seen failures.
- Reward batch: scored on fresh unseen problems (planned) vs. on the same problems the editor was shown (RLPE's design), to measure how much held-out scoring matters.
- Editor size: 1.5B vs. 3B, if compute allows.

**Transfer (RQ3)**

The trained PromptSmith editor is frozen and run as a MAS-PromptBench optimizer on teams it never saw: the benchmark's own sequential and centralized coding teams, then its tool-calling and HotpotQA teams. Compare it against M2 and M3 run on the same cells at the same budget. The benchmark reports that gains shrink as teams grow, so we also check whether the editor holds up at 8 agents.

**Model swap (RQ4)**

Take the final MapCoder prompts from M2, M3 and M5 and run them unchanged on executors they were not tuned for: Llama-3.1-8B-Instruct (MAS-PromptBench's second task model), a smaller Qwen model and one API model. Report how much of each method's gain survives. Prompts that only fit Qwen3.5-9B's quirks will show up here.

## RL algorithm bake-off

We compare up to eight ways of training the editor under one fixed setup and carry the winner forward. Compute is tight (see Compute), so screen A1, A4, A5 and A7 first and run A2, A3, A6 and A8 only if budget remains after the transfer cells (RQ3) are done. Every method sees the same environment, reward, editor model, data order and rollout budget, so only the learning rule changes.

| # | Method | What changes vs. the one above | How we run it | Why include it |
| --- | --- | --- | --- | --- |
| A1 | Rejection-sampling fine-tuning (expert iteration) | No policy gradient: sample edits, keep the top-reward ones, SFT on them, repeat | `SFTTrainer` in a loop | The simplest strong baseline; RL has to beat it |
| A2 | Offline DPO | Pairs of best vs. worst edit from the same group, trained once | `DPOTrainer` | Cheap preference baseline that reuses logged rollouts |
| A3 | REINFORCE + batch-mean baseline | On-policy gradient, simplest form | Custom (\~50 lines) | Floor for the policy-gradient family |
| A4 | RLOO | Leave-one-out baseline per group | `RLOOTrainer` | Lower-variance baseline, no reward scaling |
| A5 | GRPO | Group-normalized advantage, token-level clipped ratio, KL to reference | `GRPOTrainer`, `loss_type="grpo"` | The default most papers use |
| A6 | Dr. GRPO | Drops std normalization and length normalization | `loss_type="dr_grpo"` | Removes the bias toward long edits |
| A7 | DAPO-style | Clip-higher, token-level loss, no KL, and dynamic sampling (drop groups where all edits score the same) | `loss_type="dapo"`; dynamic sampling written by us | Dynamic sampling should matter a lot here, because many groups have zero reward variance |
| A8 | GSPO | Sequence-level importance ratio instead of token-level | `importance_sampling_level="sequence"` with `loss_type="grpo"` | Tests whether whole-prompt ratios are more stable for long outputs |

PPO with a value head is optional (A9, only if budget remains), since TRL marks its PPO trainer as experimental and a value model doubles memory.

**Protocol**

- **Screening:** a 1.5B editor, reward batch of 8, 150 steps, 2 seeds per method. This is cheap enough to run A1, A4, A5 and A7; the other four wait for spare budget.
- **Confirmation:** the top 3 methods rerun on the 3B editor with the full setup (reward batch 16, 300 steps, 3 seeds).
- **Same budget:** every method is stopped at the same number of executor calls, not the same number of steps, since A1 and A2 use rollouts differently.

**What we record for each method**

- Final dev pass@1 of the evolved MapCoder prompts (the deciding number).
- Sample efficiency: executor calls needed to reach 50% and 90% of the method's final gain.
- Stability: spread across seeds, plus the number of runs that collapsed (reward falls and stays down).
- Training health: KL to the reference, policy entropy, share of zero-variance groups, mean edit length.
- Cost: GPU-hours and wall-clock time.

**Known config trap:** with GSPO, keep `loss_type="grpo"`. A 2026 write-up on RL post-training reports that GSPO under `loss_type="dapo"` silently scales every advantage by the token count (TRL issue #3823). Add a unit test that checks the loss scale.

## Improvement ladder: baseline to best

We start from the simplest working RL setup and add one change at a time, keeping a change only if dev pass@1 shows it helped. The ledger below is the project's lab notebook: fill in each row as the run finishes, and the final report's main chart is built from it.

**Rules for every rung**

1. **One change per rung,** written as a single config diff and a git commit, so every gain can be traced to its cause.
2. **Screen, then confirm.** Screen with 2 seeds × 150 steps. Changes that pass get a 3-seed confirmation before the next rung builds on them.
3. **Keep rule.** Keep a change if the 95% paired-bootstrap interval of its dev pass@1 gain is above zero, or if it matches the score at 20% or less cost. Otherwise revert it and write one line on why it didn't work.
4. **Order matters.** Fix the reward and the setup first (R2–R8), then compare algorithms (R10), then scale (R12). An algorithm comparison on a broken reward tells you nothing.
5. **Dev only.** Test sets are never touched until the final stack is frozen.

| Rung | Change (one config diff) | Hypothesis | Dev pass@1 (%) | Gain vs. best kept (pts) | Decision |
| --- | --- | --- | --- | --- | --- |
| R0 | Base MapCoder prompts, no optimizer | Floor |  |  | Not run |
| R1 | MAS-GEPA with the untrained 3B editor | Starting point that RL has to beat |  |  | Not run |
| R2 | Vanilla GRPO: binary reward (did pass@1 rise?), random target agent, direct edit, 6 edits per group | Even crude RL beats R1. Roughly the DCAPO/RLPE recipe, so this rung doubles as our comparison with them |  |  | Not run |
| R3 | Partial-credit reward (hidden-test pass rate) | Denser signal, fewer zero-variance groups |  |  | Not run |
| R4 | Paired reward on a hidden batch: old and new prompts scored on the same unseen problems | Removes difficulty noise and overfitting to shown failures |  |  | Not run |
| R5 | Regression penalty | Edits stop trading old wins for new ones |  |  | Not run |
| R6 | Length cap and format penalty | Stops prompt bloat; fewer unparseable edits |  |  | Not run |
| R7 | Diagnose-then-edit output (short diagnosis before the new prompt) | Reasoning first gives more targeted edits |  |  | Not run |
| R8 | Counterfactual blame picks the target agent, instead of random | Edits land on the agent that actually caused the failure |  |  | Not run |
| R9 | SFT warm start on frontier-GEPA edits | Faster start, higher ceiling |  |  | Not run |
| R10 | Swap GRPO for the bake-off winner (bake-off runs on the R9 stack) | A better learning rule on a fixed setup |  |  | Not run |
| R11 | Dynamic sampling plus a difficulty curriculum (APPS introductory → interview) | Every batch carries learning signal |  |  | Not run |
| R12 | Scale one knob: 12 edits per group, or 8 failure trajectories in context | Gains from more compute, once the recipe is right |  |  | Not run |

The last kept rung is PromptSmith (M5 in the main comparison). The final report shows the ladder as a waterfall chart, one bar per kept rung from R0 to the final stack. Reverted rungs are listed below it, because negative results are part of the story.

## Metrics and statistics

The headline number is pass@1 on the locked test sets. Its confidence interval and significance test are reported alongside it, and so is the cost it took to reach it.

| Metric | Definition | Why |
| --- | --- | --- |
| pass@1 | Share of problems whose final code passes every hidden test | Main score, same as MAS-PromptBench |
| Test pass rate | Mean share of hidden tests passed | Partial credit; the training reward |
| Failure mix | Share of failures by type: wrong answer, runtime error, timeout, I/O format | Shows what an edit fixed, not just whether it helped |
| Gap recovered | (M5 − M3) / (M2 − M3) | RQ1 headline |
| Gain retained under swap | Gain on new executor / gain on Qwen3.5-9B | RQ4 |
| Cost | Pipeline runs, executor and editor tokens, GPU-hours, API dollars | So the comparison is fair |
| Prompt length | Tokens in the final prompts | Bloat check |

**Statistics**

- 3 seeds per method. Report mean and the range across seeds.
- 95% confidence intervals by paired bootstrap over test problems (10,000 resamples).
- M5 vs. M3 and M5 vs. M2: paired McNemar test on per-problem correctness. Use Holm correction across all pairwise tests.
- Learning curves: dev accuracy against pipeline runs used, so the budget comparison can be seen, not just asserted.

**Honesty rules**

- The test split is scored once per final method. Every choice is made on dev.
- Report failed runs and negative results in the write-up.
- Keep 20 before/after prompt pairs in the appendix so readers can see what the editor actually changes.

## Compute and cost

One 80 GB GPU (A100 or H100) is the comfortable choice. The frozen 9B executor and the 3B editor being trained share it, and a 48 GB L40S works if the editor is trained in 4-bit. Our machine has two 24 GB RTX A5000s (checked 14 Dec 2026), so the working plan is the executor on one GPU and the editor on the other. A 9B model in bf16 is about 18 GB, which leaves little for the KV cache on a 24 GB card, so P1 must measure whether it fits with a capped context or needs a quantized copy. All figures below are rough estimates, to be replaced with measured numbers after week 1.

| Phase | Where | Approx. GPU-hours | Approx. other cost |
| --- | --- | --- | --- |
| Environment + harness (weeks 1–2) | Laptop / Kaggle for code; GPU for test runs and the GEPA reproduction | 10 | Frontier reflector for the reproduction: about $10–20 |
| Baselines (week 3) | GPU executor; API for frontier GEPA | 20–30 | Frontier API: about $30–60 |
| Blame module + plumbing (week 4) | GPU; oracle outputs from the API, cached | 5 | Oracle outputs: about $10–20, one time |
| Ladder screening, R2–R12 (weeks 5–7) | GPU; 1.5B editor, reward batch 8 | 45–65 | none |
| Bake-off screening, 8 methods × 2 seeds (week 6) | GPU; 1.5B editor | 30–50 | none |
| Confirmation runs on the 3B editor (weeks 6–7) | GPU | 60–90 | none |
| Final runs + transfer + swap (week 8) | GPU + API | 20–30 | About $20–40 |

**Rough total:** about 190–280 GPU-hours, about two-thirds of it for the ladder and bake-off training runs, which each pay MapCoder's up to 11 executor calls per problem on a 9B model. On RunPod or Vast.ai that is roughly $300–700 (about ₹25,000–60,000), depending on the GPU and spot pricing. Check your college or lab cluster first.

**Why one RL step fits:** 6 edits × 16 reward problems × up to 11 calls is about 1,000 executor calls, plus running the sandboxed tests. vLLM batches the calls and the tests run in parallel on the CPU. The target is 1–2 minutes per step, so 300 steps take 5–10 hours per seed. If steps run slower, cut the reward batch to 12 or set t = 2.

**Measured at P1 (14 Dec 2026, replaces the guess above):** one RTX A5000 serves Qwen3.5-9B at about 96 calls/min at batch 32, and 62% of the test calls hit the 512-token cap, so real calls will be longer. A step of about 1,000 *fresh* calls would take roughly 10 minutes, not 1–2, and 300 steps about 50 hours per seed. Caching makes the true figure lower (unchanged agents and the old-prompt baseline are free); P2 will measure how much. Re-budget this section at P5. Details and caveats: `docs/executor_notes.md`.

**Ways to save:**

- Cache every (prompt hash, problem) score.
- Use a 1.5B editor for debugging runs.
- Do all development on Kaggle and rent the big GPU only for the weeks 5–7 runs.

## Repo structure

This is a new repo, `promptsmith`. MapCoder is vendored in as the training environment, and MAS-PromptBench is a pinned dependency that PromptSmith plugs into as an optimizer.

```
promptsmith/
  envs/
    base.py            # Env interface: agents(), evaluate(prompts, problems) -> scores, trajectories
    mapcoder/          # vendored MapCoder, prompts loaded from files
    sandbox/           # containerised code runner with time + memory limits
  prompts/mapcoder/    # retrieval.md, planning.md, coding.md, debugging.md (v0 = originals)
  data/                # APPS / LiveCodeBench loaders, overlap filter, frozen split ids + hashes
  blame/oracle_swap.py
  editor/
    prompt_template.py # what the editor sees
    sft.py             # warm start
    grpo.py            # TRL GRPOTrainer + env reward
  mpb/                 # MAS-PromptBench glue: MapCoder team spec + optimizers/promptsmith/integration.py
  serving/             # vLLM launch scripts for executor + editor
  eval/                # final_eval.py, stats.py (bootstrap, McNemar), plots.py
  configs/             # one YAML per run; the run id = hash of the config
  runs/                # gitignored: logs, trajectories, checkpoints
  docs/                # related_work.md, results.md, report.md
```

**Engineering rules**

- Every number in the report traces to a config file and a run id.
- `pytest` covers the generator, ground-truth checks, the reward function and the blame module on injected faults.
- Executor calls go through one cached client, and an assertion checks that no problem id appears in both the feedback batch and the reward batch of the same step.
- A `CLAUDE.md` spec like the one in OptiRAG, so Claude Code can build each phase.

## Risks and fallbacks

The biggest risk is a reward too noisy to learn from. The plan checks for it early (week 3) and has a cheaper fallback that still produces a publishable result.

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Reward too noisy: a 16-problem batch can't separate a good edit from a lucky one | Same edit scored twice disagrees by more than its gain | Use partial-credit test pass rate (planned), raise the reward batch to 32, and stratify batches by APPS difficulty |
| Little or no gap between 3B and frontier GEPA | Week-3 check fails | Move to interview and competition-level problems, or use a 1.5B editor so the gap is larger |
| The editor games the reward (for example prompts that special-case sample tests) | Sample tests pass while hidden tests don't improve; odd prompt text | Reward only on hidden tests, hidden reward batches, length cap, and manual reading of 20 edits per checkpoint |
| Executor ceiling: Qwen3.5-9B can't solve some problems whatever the prompt | Frontier GEPA plateaus well below 100% | Report the ceiling and measure gains against it, not against 100% |
| Can't reproduce MAS-PromptBench's published GEPA number | Week-2 check fails | Contact the authors or open an issue. Meanwhile report everything relative to our own rerun, and say so |
| Sandbox is slow or flaky | Test time dominates step time | Run tests in a process pool with a strict timeout, and cache results by (code hash, test id) |
| GPU budget runs out | Week-5 cost tracking | Cut in this order: PPO (A9), then the optional bake-off methods A2, A3, A6, A8, then confirm only the top 2 methods, then M6. Keep the ladder, M0–M5, M7 and all the transfer cells (RQ3 is a headline) |
| Prior work appears covering the same idea | Week-1 literature check | Triggered at P0 (DCAPO and RLPE, see `docs/related_work.md`): the claim is now the combination of blame-guided editing, an RL-trained editor and transfer. CREDIT overlaps with blame, so blame alone is not the claim |

**Negative-result plan:** if RL doesn't beat SFT alone (M5 ≈ M4), that is still a result worth writing up: "imitation of a frontier reflector is enough." Write it up with the same rigor.

## Deliverables

The project ends with a public repo, a written report with real numbers, and a released editor model. Together they back up the resume line.

- [ ] `promptsmith` repo: reproducible from configs, tests pass, README with a results table at the top
- [ ] Trained editor LoRA on Hugging Face, with a model card covering training data, reward and known limits
- [ ] `docs/report.md`: method, all of RQ1–RQ4 with confidence intervals, ablations, failures, and 20 before/after prompt examples
- [ ] Blog post or arXiv-style PDF, if the results hold up
- [ ] Short demo: the editor fixing a broken MapCoder prompt live, with blame shown

**Resume line, numbers filled in after week 7** (the earlier "Z× lower optimization cost" is dropped: the editor does not reduce executor rollouts, so only reflector API dollars could be compared, and only if we measure them):

> PromptSmith: trained a 3B prompt editor with RL (unit-test rewards, counterfactual blame) that recovers X% of a frontier reflector's gain when optimizing MapCoder, a 4-agent code-generation system. Benchmarked N RL methods (from RFT, RLOO, GRPO, DAPO and others) and built the final recipe through a 12-step ablation ladder. Evaluated on MAS-PromptBench against its published optimizers, it transfers to unseen multi-agent teams (+Y pts pass@1) with no frontier-model calls at deployment.

## Sources

- [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457), ICLR 2026
- [TRUCE: Credit Assignment for Multi-Agent Prompt Optimization](https://icml.cc/virtual/2026/poster/61502), ICML 2026
- [MapCoder: Multi-Agent Code Generation for Competitive Problem Solving](https://arxiv.org/abs/2405.11403), ACL 2024 · [code](https://github.com/Md-Ashraful-Pramanik/MapCoder)
- [MAS-PromptBench](https://juyangbai.github.io/MAS-PromptBench/), 2026 · [paper](https://arxiv.org/abs/2606.23664) · [code](https://github.com/juyangbai/MAS-PromptBench)
- [MapCoder-Lite](https://arxiv.org/abs/2509.17489): related work that distils MapCoder into one 7B model by fine-tuning weights, not prompts
- [DCAPO, in Capo](https://arxiv.org/abs/2608.16068) and [RLPE](https://arxiv.org/abs/2610.19062): the closest prior work, RL-trained prompt editors for a single prompt
- [CREDIT](https://arxiv.org/abs/2607.23982) and [CANTANTE](https://arxiv.org/abs/2605.13295): multi-agent prompt optimization with counterfactual or contrastive credit, untrained editors
- Full list and the novelty verdict: `docs/related_work.md`
