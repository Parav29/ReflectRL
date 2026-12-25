# PromptSmith

How can reinforcement learning improve the system prompts of a multi-agent system, and does what it learns transfer to other teams?

A small model, the **editor** (Qwen2.5-1.5B + LoRA), reads one agent's failures and its current prompt, then writes a better prompt.
It is trained with RL, and rewarded by how much the whole team improves on questions it was never shown. The model that runs the agents,
the **executor** (Qwen2.5-3B), stays frozen. No frontier models anywhere: the baseline is the same editor without RL.

## The team

A 3-agent multi-hop QA team on HotpotQA (distractor setting: 10 paragraphs per question, 2 relevant):

| Agent | Does | Editable |
| --- | --- | --- |
| Decomposer | splits the question into 1-3 sub-questions | `prompts/qa/decomposer.md` |
| Selector | picks the supporting sentences from the 10 paragraphs | `prompts/qa/selector.md` |
| Answerer | writes the short final answer | `prompts/qa/answerer.md` |

Only the system prompts are editable; output formats are fixed code, so an edit changes behaviour, not the parser. Score: HotpotQA's
answer F1 (partial credit, the reward), plus exact match and supporting-sentence F1.

## What is compared

| Arm | Editor |
| --- | --- |
| B0 | none: the original prompts |
| B1 | the untrained editor in the optimization loop (the no-RL baseline) |
| P1-P6 | the editor trained with RFT, RLOO, GRPO, Dr. GRPO, DAPO, GSPO, at the same executor-call budget |

Then transfer: the frozen editors on 2WikiMultiHopQA (new data), 2- and 4-agent QA teams (new team shapes), and a GSM8K math team (stretch).

## Results so far

All on 300 HotpotQA dev questions, Kaggle T4, temperature 0.

| What | Number |
| --- | --- |
| B0, original prompts (3B executor) | F1 **0.433**, EM 0.343, supporting-sentence F1 0.428 |
| B1, untrained editor, 2,000 rollouts, agents in turn | F1 0.433 -> **0.436**, 1 of 24 edits accepted |
| P3 GRPO (100 steps), same loop and budget | F1 0.433 -> **0.444**, 1 of 14 edits accepted; 0 of 14 edits broken (B1: 21 of 24). Gap to B1 (+0.008) is within noise |
| A prompt edit's footprint | changes 20-25% of answers, in both directions |
| 1.5B executor | edits made no difference beyond noise: dropped for the 3B |
| 3B executor, 9 hand/editor edits | edits differ beyond noise; the only significant ones are harmful (-0.18, -0.08) |

Negative results and failed gates are kept: `docs/gates.md`.

## Status

| Phase | What | State |
| --- | --- | --- |
| Q0 | Re-scope from MapCoder to the QA team | done |
| Q1 | Executor on the Mac (Ollama) and Kaggle (vLLM) | passed on both |
| Q2 | Team, data, scoring; is there a learnable signal? | passed (after moving to the 3B) |
| Q3 | Blame (which agent to edit) and B1 | passed; agents are edited in turn, blame is a Q6 ablation (the 3B ignores harmful Decomposer/Selector prompts, so blame is only testable on the Answerer) |
| Q4 | RL plumbing: overfit 16 questions, kill and resume | passed: reward -0.47 -> -0.09 on the overfit set, resume loses no step |
| Q5 | Policy bake-off P1-P6 | code ready for all six |
| Q6-Q8 | Ablations, transfer, test set and write-up | not started |

## Run it

```
make test                                   # venv, pytest, every gate's cheap checks (what CI runs)
python -m data.hotpot build                 # fetch HotpotQA (pinned, hash-checked); the split ids are committed

# Mac: Ollama serves the executor and the untrained editor
ollama create executor -f serving/ollama/Modelfile
ollama create editor -f serving/ollama/Modelfile.editor
python -m gates.q1                          # executor checks; gates.q2 / q3 work the same way

# Kaggle (2x T4): executor on GPU 0, editor or trainer on GPU 1
bash serving/kaggle_job.sh <name> "<command>"           # e.g. "export EXECUTOR_URL=http://127.0.0.1:8000/v1; .venv/bin/python -m gates.q2"
python -m editor.optimize configs/qa_b1.yaml            # an optimization run (B1)
python -m editor.grpo configs/qa_grpo_overfit.yaml      # RL training; editor.rft for RFT
python -m common.config configs/*.yaml                  # run ids: every number traces to a config and its run id
```

## Where things are

`plan.md` the plan · `decisions.md` what was decided and why · `docs/gates.md` every gate result · `CLAUDE.md` engineering rules ·
`envs/qa/` the team · `blame/qa.py` which agent to edit · `editor/` editor template, reward, optimization loop, GRPO/RLOO and RFT trainers ·
`eval/` statistics and the edit-spread test · `gates/q*.py` the phase gates · `configs/` one YAML per run.

The earlier MapCoder build (APPS, 9B executor) is still in the repo, unused: it did not fit free T4s (`decisions.md`, 2026-12-20).
