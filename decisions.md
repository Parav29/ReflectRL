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
| 2026-12-14 | Development compute moves to a Colab T4 with a 4-bit AWQ Qwen3.5-9B executor in fp16 | bf16 9B does not fit in 15 GB and T4 has no bf16. **Numbers from it are not comparable to bf16**; Signed off by the user the same day: every arm (no-RL baseline, each RL policy) runs on this same executor, so comparisons between arms stand; absolute numbers are not comparable to MAS-PromptBench, which touches P4's rerun check (`docs/executor_notes.md`) |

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

## 2026-12-14: MapCoder environment (P2, made by the user)

**1. Lenient XML fallback.** In the P2 pilot (5 problems, Qwen3.5-9B-AWQ) every problem crashed before any code was written:
Qwen writes slightly broken XML in MapCoder's retrieval and verification replies (`</confidence>95`, a missing `</explanation>`),
and the original parser raises on it, which fails the whole problem. The vendored original crashes identically, so this is MapCoder's,
not the port's. Our env keeps the original parser and, only where it would raise, recovers the fields by regex (confidence = last
number after `<confidence>`, else 0). Each recovery is counted in the record (`parse_fallbacks`). `MapCoderEnv(lenient=False)` is exactly the original.
**This loosens a gate check:** "same pass/fail as the original on 30 problems" now compares only the problems where the original does not crash,
and reports how many it crashed on.

**2. Output cap of 2,048 tokens per call.** The original has none. In the pilot, verifications (which only need a 0-100 score) ran to 5,000 tokens,
and one call ran into the 8,192-token context. When prompt + cap overflow the context, the call is retried uncapped, so the server uses what is left.
Truncated calls are counted in `docs/mapcoder_record.json`. This settles open decision 1 in `project_progress.md` (the P1 probe's 512-token cap).

**3. k = 2 exemplars, t = 3 debug rounds**, as the plan already said ("Cap the cost"), not the original's 3 and 5.

## 2026-12-14: compute is free T4s only (made by the user)

The only GPUs are Google's free Tesla T4s (15 GB): **Colab** (one T4, short sessions, no compute units) and **Kaggle** (2x T4, about 30 GPU-hours
a week, batch notebooks up to 12 hours). The plan's budget (190-280 GPU-hours on A5000/A100-class cards, one 9B executor beside a 3B editor in training)
does not fit, so the project is scaled down:

- Colab: development, tests, gate runs and evaluation (`serving/colab_sync.sh`, `serving/colab_setup.sh`).
- Kaggle 2x T4: long batch jobs, chiefly RL training, with the executor on one T4 and the editor on the other (the plan's two-GPU layout).
- Editor: 0.5B-1.5B trained with QLoRA, not a full 3B. One seed, 3-4 RL methods in the bake-off instead of 8, shorter runs, smaller reward batches.
  The exact cuts are fixed at P5, when the budget is re-done with measured numbers.
- Every long job checkpoints and resumes; results leave the VM (Drive, Kaggle output, or pulled to the Mac) because sessions end without warning.
- Rough estimate (to be replaced at P5): 250-400 T4-hours, about 2.5-3.5 months, ending around late March to April 2027 instead of 14 Feb.

## 2026-12-15: Retrieval replies cut by the cap are asked again uncapped (P2)

**Decision.** If the retrieval reply stops at the 2,048-token cap and no exemplar can be read from it, even leniently, the env asks once more
with no cap. Only retrieval, only in lenient mode; strict mode still behaves exactly like the original (it crashes).

**Why.** On the first session's replies, 4 of 22 retrieval calls (about 18%) wrote a first exemplar longer than 2,048 tokens. Those problems
scored 0 without ever reaching the coder, which measures the cap, not MapCoder. The cap stays for every other call, and for retrieval replies
that still carry a usable exemplar.

**Cost.** One extra long call on about 1 problem in 5. The 5 P2 records made before this change are discarded
(`runs/p2_old/`); their cached executor replies still replay.

**User.** Proposed on 2026-12-15; the user answered "continue". Easy to undo: delete the retry in `MapCoderEnv._solve`.

## 2026-12-20: re-scope to a small multi-hop QA team (made by the user)

**Decision.** MapCoder on a 9B executor is dropped. New plan: `plan.md`. A 3-agent HotpotQA team (Decomposer → Selector → Answerer) on a frozen
Qwen2.5-1.5B executor, editor Qwen2.5-1.5B + LoRA. Dev and eval on the Mac (Ollama), RL training on Kaggle.
No frontier models: the baseline is the untrained editor (no RL), compared with several RL policies (RFT, RLOO, GRPO, Dr. GRPO, DAPO; GSPO optional).
Transfer: 2WikiMultiHopQA, other team shapes, GSM8K as stretch (chosen by Claude on the user's request).

**Why.** Rough estimate: one GRPO step on MapCoder with the AWQ 9B on a T4 is 30-60 min, so a single 300-step run is 150-300 h against Kaggle's
~30 h/week. The plan needed about 40 runs. The P2 gate never completed. The user's aim is to understand how RL improves the prompts of a multi-agent
system and whether it transfers, which a smaller system answers.

**Kept.** Reward, editor template, GRPO plumbing, optimization loop, stats, configs, cached client, gate runner. MapCoder, APPS and MAS-PromptBench
code stay in the repo, unused.

## 2026-12-20: QA data comes from HotpotQA's official dev set only (Q2)

**Decision.** Train 4,405 / dev 1,000 / test 2,000, split once with seed 0 from the 7,405 distractor dev questions (`data/hotpot.py`,
pinned Hub revision and sha256). Agents' output formats live in the fixed user message; only the system prompts are editable.
**Why.** The original CMU download host no longer resolves; the Hub copy of the train split is 330 MB and mixes easy/medium/hard, while dev is all hard.
RL needs a few thousand questions, not 90k. Keeping the format out of the editable prompt means an edit changes behavior, not the parser's input.
**User.** Not asked; made by Claude in Q2. Easy to undo: change `data/hotpot.py` and rebuild the splits before any result exists.

## 2026-12-21: edit-spread test before any RL (made by the user)

**Decision.** After Q2 stayed red at 300 questions (hand Decomposer edit: +0.07 on comparison questions, -0.02 on bridge, net 0), run
`eval/edit_spread.py` on Kaggle: 12 edits fixed before scoring (6 hand-written, 6 from the untrained 1.5B editor), each scored against the
base prompts on 300 dev questions, on a 1.5B and a 3B executor at once. Rule fixed beforehand: signal = some edit beats 0 at Bonferroni
alpha 0.05/12; spread = SD of gains across edits > typical SE of one gain. The result decides the executor and whether RL starts.
**Options not taken.** Switch to 3B without measuring; start RL with a large reward batch and hope.

## 2026-12-21: executor becomes Qwen2.5-3B; Q2's required check changes (made by the user, on Claude's recommendation)

**Decision.** Executor Qwen2.5-3B-Instruct (fp16) everywhere; the editor stays Qwen2.5-1.5B (the RL starting point), served as `editor`
on GPU 1 for B1 and evaluation. Reward batch 64. vLLM concurrency raised to 128.
**Why.** Edit-spread test (docs/edit_spread_result.json, 300 dev questions, 9 edits): on the 1.5B, edits differ by less than the noise
(SD of gains 0.010 vs SE 0.019): nothing for RL to rank. On the 3B, base F1 0.43 and edits differ beyond noise (0.056 vs 0.021), though the
only significant edits are harmful (-0.18, -0.08) and none is significantly positive. Whether RL finds positive edits is now the result.
**Gate change, loosening Q2:** "one hand edit moves F1 beyond noise" is recorded, not required; "edits differ beyond noise" is required.
**Also.** The default response cache file is named after the weights the server reports (`runs/cache/llm-<port>-<weights>.sqlite`),
because the served name `executor` now covered two models on the same port.

## 2026-12-21: agents are edited round robin; blame becomes a later ablation (made by the user, on Claude's recommendation)

**Decision.** B1 and every RL run pick the agent to edit round robin. Blame vs round robin is an ablation at Q6, on the best policy.
The Q3 gate checks blame only on an injected Answerer fault, after checking that the fault lowers F1 by at least 0.05.
**Why.** Blame could not be validated on all three agents: the 3B executor ignores harmful instructions for the Decomposer and the
Selector. Absurd fault prompts were obeyed 0/8 (system role or task message); plausible harmful ones even raised F1 on 12 questions
(0.41 -> 0.59, 0.61), while a verbose-answer Answerer fault lowered it (0.41 -> 0.20). Two Kaggle Q3 runs failed on faults that did not
break the agent (docs/gates.md). Also a finding for the write-up: the 3B follows the task, not the prompt, when they disagree.

## 2026-12-21: one GRPO run before the other policies (made by the user, on Claude's recommendation)

**Decision.** Q5 starts with P3 GRPO alone (configs/qa_grpo.yaml: 100 steps, reward batch 32, 6 edits per step, lr 2e-5, 1 seed),
evaluated exactly like B1 (configs/qa_grpo_eval.yaml: same loop, budget 2,000, 300 dev questions; the LoRA served by vLLM as "editor").
The other five policies run only after seeing it. **Why.** One policy is ~4.5 h of Kaggle T4; all six are ~27 h, nearly a week's free
quota. If GRPO does not beat B1, that is learned for 4.5 h, and what to change is decided before the rest.
**Known gap.** The editor trains on a 4-bit base and is served on the fp16 base; the small mismatch applies equally to every RL arm.
