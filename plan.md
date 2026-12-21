# PromptSmith-QA: plan (v2)

20 Dec 2026. Replaces `RL-trained prompt editor for multi-agent systems project plan.md` (MapCoder, 9B executor), which did not fit free T4s
(`decisions.md`, 2026-12-20). Same idea, smaller system.

## Aim

Understand how RL can improve the system prompts of a multi-agent system, and whether what it learns transfers.
A small model (the **editor**) reads one agent's failures and its current prompt and writes a better prompt. It is trained with RL, rewarded by
how much the whole team improves on problems it was not shown. The executor that runs the agents stays frozen.

## Questions

1. **Q1, does RL help?** The same editor, untrained vs RL-trained, at the same executor-call budget.
2. **Q2, which RL policy?** Several policies under one setup, budget and seed count.
3. **Q3, does it transfer?** Frozen editors run on teams and datasets they never trained on.
4. **Q4, what did RL learn?** What the rewarded edits look like, how prompts change over training, which agents get edited.

No frontier models anywhere: the baseline is no RL.

## The system: a multi-hop QA team

HotpotQA, distractor setting: each question comes with 10 paragraphs, 2 of them gold. No retrieval index is needed.

| Agent | Prompt | Input | Output |
| --- | --- | --- | --- |
| Decomposer | `prompts/qa/decomposer.md` | question | 1-3 sub-questions |
| Selector | `prompts/qa/selector.md` | sub-questions + 10 titled paragraphs | ids of the supporting sentences |
| Answerer | `prompts/qa/answerer.md` | question, sub-questions, selected sentences | short final answer |

3 executor calls per question. Plumbing (parsing, which paragraphs are shown, answer normalization) is code, not prompts.

- **Score:** answer F1 against the gold answer (partial credit, the reward signal); exact match and F1 both reported.
  Selector also gets supporting-fact F1 from HotpotQA's labels: free intermediate metric for Q4.
- **Executor:** Qwen2.5-3B-Instruct, temperature 0, frozen (1.5B until 2026-12-21: edits made no difference beyond noise on it, `decisions.md`). Ollama on the Mac (dev and eval), vLLM on Kaggle/Colab (training), same weights.
  Small models are prompt-sensitive, so edits move the score. Gate: base F1 must sit in 20-70% on dev, else change model size (0.5B / 3B).
- **Editor:** Qwen2.5-1.5B-Instruct + LoRA (3B only if 1.5B learns nothing). Trained on Kaggle, executor on one T4 and editor on the other.

## Method (unchanged from v1, reused code)

One step: run the current prompts on a feedback batch (8), pick an agent, sample G edits of its prompt, score each on a fresh reward batch (24)
the editor never sees. Reward = F1 gain over the current prompt − regression penalty − length penalty − format penalty (`editor/reward.py`).
Batches are disjoint (`draw_batches`). Accepted edits update the prompt state; reset to the originals every 50 steps.

**Choosing the agent (blame, no frontier oracle):**
- Selector: swap in the gold supporting sentences; a fix blames the Selector.
- Decomposer and Answerer: resample that agent (k = 4, temperature 0.7) with everything upstream fixed; the share of failures some resample fixes
  is its blame. Upstream calls come from cache.
- Ablation: random agent instead.

## Baselines and RL policies

| # | Arm | Editor |
| --- | --- | --- |
| B0 | Original prompts, no optimizer | none |
| B1 | Optimization loop, untrained editor (**the no-RL baseline**) | Qwen2.5-1.5B |
| P1 | Rejection-sampling fine-tuning (keep top edits, SFT, repeat) | trained |
| P2 | RLOO | trained |
| P3 | GRPO | trained |
| P4 | Dr. GRPO | trained |
| P5 | DAPO-style (clip-higher, no KL, drop zero-variance groups) | trained |
| P6 | GSPO (optional, if budget remains) | trained |

Each policy trains for the same number of executor calls, 2 seeds. Each trained editor is then run in the B1 loop (same budget) and scored on
the HotpotQA test set. Report per policy: final test EM/F1 with paired bootstrap CI vs B1, reward curve, sample efficiency, seed spread,
collapses, KL, entropy, zero-variance-group share, edit length.

Ablations, on the best policy only: blame vs random agent; reward on held-out batch vs on the shown failures; with vs without regression penalty.

## Transfer (Q3)

Frozen editors (B1's untrained one vs each policy's trained one), run in the same optimization loop, same budget, on things never trained on:

| Level | Target | What changes |
| --- | --- | --- |
| T1 | 2WikiMultiHopQA, same 3-agent team | dataset |
| T2 | HotpotQA with a 2-agent team (Reader → Answerer) and a 4-agent team (adds a Verifier) | team shape |
| T3 (stretch) | GSM8K with a Solver → Critic → Reviser team | task and team |

Transfer score = trained editor's gain over B1 on the target, as a share of its gain on HotpotQA.

## Data

- HotpotQA's official dev set only (7,405, all "hard"; its test set has no labels), split once, seeded: train 4,405, dev 1,000, test 2,000
  (locked, opened once at the end). `data/hotpot.py`, ids in `data/splits_qa/` with hashes. One difficulty level throughout, no 330 MB download.
- 2WikiMultiHopQA dev and GSM8K test for transfer only. Never used for any choice.
- Frozen ids and hashes, as in v1.

## Phases and gates

Gates work as before (`python -m gates.qN`, red means stay, log in `docs/gates.md`).

| Phase | What | Gate (headline) |
| --- | --- | --- |
| Q0 | Re-scope: this plan, decisions, docs. MapCoder code left in place, unused | Docs updated |
| Q1 | Executor on Mac (Ollama) and on Kaggle (vLLM) behind `serving/client.py` | Same 20 prompts give the same answers twice on each; speed measured |
| Q2 | QA team env, data, splits, scoring | B0 dev F1 in 20-70%; same-prompt rerun noise measured; one hand-written prompt edit moves F1 beyond the noise |
| Q3 | Blame + B1 (untrained editor loop) | Blame on injected faults picks the faulted agent; B1 result on dev |
| Q4 | RL plumbing on Kaggle | GRPO overfits a 4-question set; checkpoint and resume work |
| Q5 | Policy bake-off P1-P5 | All runs finished or their failure logged |
| Q6 | Ablations on the best policy | |
| Q7 | Transfer T1, T2 (T3 stretch) | |
| Q8 | Test set, analysis (Q4), write-up | Every number traces to a config and run id |

## Compute (estimate, replace at Q1/Q2)

~3 calls and ~2.5k prompt / 300 completion tokens per question. One step (6 edits × 24 questions) ≈ 2-3 min on a T4, so 150 steps ≈ 6-8 h, one
Kaggle session. Bake-off 5 policies × 2 seeds ≈ 70 h, ablations + transfer ≈ 40 h: about 4 weeks of Kaggle's ~30 h/week. Mac does development and eval.

## Risks

| Risk | Fallback |
| --- | --- |
| Reward too noisy at 24 questions | **Seen at Q2 (Mac, 100 q):** an edit flips ~28% of questions both ways; paired SE of one edit's gain ≈ 0.40/√batch, 0.08 at 24. The reward batch is set from Q2's measured SE (likely 96+, affordable on vLLM) |
| Base F1 too low/high for edits to matter | Change executor size |
| Editor games the reward (answers in the prompt, sample-specific rules) | Held-out reward batches, length cap, read 20 edits per checkpoint |
| Most groups have zero reward variance | DAPO-style dynamic sampling; harder questions |
| RL does not beat B1 | Still a result; report it with the same rigor |
