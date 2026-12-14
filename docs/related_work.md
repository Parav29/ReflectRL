# Related work and novelty check

Searched 2026-12-14 (P0). Web search plus reading the closest papers; see "Limits" for what that does and does not cover.

**Verdict: REFRAMED**

The plan says RL on the editor itself is "a combination we did not find published". That sentence does not survive. RL-trained prompt editors that read a frozen system's behaviour and write a better prompt are published for a **single prompt** (DCAPO, RLPE; PRL and TAPR are weaker matches). What I did not find is the combination PromptSmith actually proposes. The contribution should be stated as that combination, which is the plan's own fallback framing ("blame-guided editing plus transfer analysis"), with one correction: counterfactual blame is not new by itself (CREDIT), so the claim is the combination, not any one part.

## What is taken and what is open

| Piece of PromptSmith | Status in the literature I found |
| --- | --- |
| RL (GRPO) on a small editor, frozen executor, reward from task score | **Taken** for single prompts: DCAPO, RLPE, PRL, TAPR |
| Editor reads failed trajectories plus the current prompt and writes a revision | **Taken** by DCAPO (iterative, system prompt); RLPE reads traces but writes a fresh prompt |
| Counterfactual replay to decide which agent is at fault | **Taken, untrained**: CREDIT (counterfactual replay for multi-agent prompt optimization), CANTANTE (LLM-judged contrast). A *trained* blame model exists too (AgenTracer) but it does not rewrite prompts |
| RL-trained editor inside a multi-agent pipeline with several prompts | **Not found** |
| Blame-selected target agent feeding an RL-trained editor | **Not found** |
| Reward on held-out problems with a regression penalty | **Not found**. RLPE rewards the advisor on the same questions it was shown; DCAPO uses a constrained (dual) reward |
| Trained editor frozen and transferred to unseen multi-agent teams on MAS-PromptBench | **Not found** (RLPE transfers across task models and one benchmark, single prompt) |
| "Gap recovered" against a frontier reflector at equal rollout budget | **Not found** |

"Not found" means not found by this search, not absent.

## What I suggest changing in the plan (your call)

1. **Overview paragraph "What's new".** Replace the "we did not find published" sentence with something like: *Single-prompt RL editors exist (DCAPO, RLPE, PRL, TAPR) and multi-agent optimizers with counterfactual or contrastive credit exist (CREDIT, CANTANTE, TRUCE), but their editors are untrained. PromptSmith combines them: counterfactual blame picks the agent, an RL-trained small editor writes the edit, the reward is measured on held-out problems, and the trained editor is tested on teams it never saw.*
2. **Cite and differentiate DCAPO and RLPE** in the write-up. Ladder rung R2 (vanilla GRPO) is roughly their recipe, so the ladder doubles as the comparison. The existing ablation "show the feedback batch to the editor vs hide it" is exactly what separates the reward design from RLPE's.
3. **Add one cell to RQ2:** an *untrained* 3B editor with blame vs without. Without it, a blame gain cannot be told apart from a gain from RL.
4. **Read CREDIT in full before claiming anything about blame.** I only saw search snippets for it.

## Prior work found

| Work | Class | What it does | Overlap with PromptSmith | Evidence |
| --- | --- | --- | --- | --- |
| [DCAPO (in Capo)](https://arxiv.org/abs/2608.16068), Aug 2026 | RL-trained editor | Qwen3-8B rewriter, SFT then pool-based GRPO. Input: original prompt, previous prompt, the frozen agent's execution trajectories and failures, critic summaries. Output: a revised system prompt. Frozen task agent, one prompt, iterative, reward is a task score under constraints. No agent-level blame | **High.** Nearest neighbour for "RL on a trajectory-reading prompt editor" | Read (first ~40k chars verbatim, rest via summary) |
| [RLPE](https://arxiv.org/abs/2610.19062), Oct 2026 | RL-trained editor | 9B advisor (Qwen-3.5-9B), GRPO with LoRA r32. Reads traces (question, response, correctness) under a baseline prompt and writes a fresh prompt. Reward is the frozen task model's accuracy on those same questions. One advisor per benchmark. Iterative revision is evaluated but not trained (small gains). Transfers to other task models and one unseen benchmark | **High** on the RL-on-trace-reading-advisor part; single prompt, no blame | Read (partial) |
| [PRL](https://arxiv.org/abs/2505.14412), May 2025 (v2 Apr 2026) | RL-trained generator | GRPO Qwen2.5-7B refines a base prompt. No failure traces in its input. One generator per task, single LLM call | Low-medium | Read (partial) |
| [TAPR](https://arxiv.org/abs/2607.28657), Jul 2026 (workshop) | RL-trained rewriter | GRPO rewriter (Phi-4-mini, Llama-3.2-3B, Qwen3-4B) sees only the original prompt. Reward mixes task score and an LLM-judged prompt quality. Single frozen task model, one-shot | Low | Read (partial) |
| [RLPrompt](https://arxiv.org/abs/2205.12548), [QPO](https://arxiv.org/abs/2408.10504), [MAPO](https://arxiv.org/abs/2407.04118) | RL-trained generators (older) | RL for prompt generation or query-dependent prompting with a small policy and a larger frozen target. Single call | Low | Search snippets only |
| [W4S](https://arxiv.org/abs/2504.04785), Apr 2025 | RL-trained meta-agent | 7B weak meta-agent trained with RLAO (multi-turn) designs and refines workflows for stronger frozen executors using execution feedback | Medium: RL-trained weak editor, frozen executors, but it edits workflow code, not agent prompts, and has no blame step | Search snippets only |
| [FlowReasoner](https://arxiv.org/abs/2504.15257), [MetaAgent-X](https://arxiv.org/abs/2605.14212) | RL for multi-agent design | RL-trained meta-agent that designs a multi-agent workflow per query; MetaAgent-X also trains the executors | Low-medium | Search snippets only |
| [AgenTracer](https://arxiv.org/abs/2509.03312), Sep 2025 | RL-trained failure attributor | 8B model trained with GRPO to name the failure-responsible agent and step. Does not rewrite prompts | Medium on blame: a *trained* alternative to oracle-swap replay | Search snippets only |
| [GEPA](https://arxiv.org/abs/2507.19457), ICLR 2026 (oral) | Untrained reflector | Reflective prompt evolution with a fixed LLM reflector. Authors list combining it with weight-space RL as future work | The method whose editor we train | Search results and abstract |
| [CREDIT, "Moral Hazard in Multi-Agent Language Models"](https://arxiv.org/abs/2607.23982), 2026 | Multi-agent prompt optimizer, untrained | Counterfactual replay to credit each agent; GEPA is only a replaceable candidate generator | **High on blame.** Untrained | Search snippets only. Read before claiming blame is new |
| [CANTANTE](https://arxiv.org/abs/2605.13295), May 2026 | Multi-agent prompt optimizer, untrained | A prompted LLM attributer gives each agent a credit in [-1, +1] by contrasting candidate joint configurations. Updates all agents at once. MBPP, GSM8K, HotpotQA | Medium on blame; no RL | Read (partial) |
| [TRUCE](https://icml.cc/virtual/2026/poster/61502), ICML 2026 | Multi-agent prompt optimizer | Credit assignment from outcomes to prompt rules. The plan says it trains nothing; I did not verify that | Medium on blame | Search snippets only |
| [MAS-PromptBench](https://arxiv.org/abs/2606.23664), Jun 2026 | Benchmark | See "Plan claims checked" below | The evaluation harness | Read (project page, README, abstract) |
| [MAPRO](https://arxiv.org/abs/2510.07475), [MASPO](https://arxiv.org/abs/2605.06623), [MASPOB](https://arxiv.org/abs/2603.02630), [CEPO](https://arxiv.org/abs/2610.34722) | Multi-agent prompt optimizers, untrained | Multi-agent prompt optimization by MAP inference, joint optimization, bandits with GNNs, and a general framework | Baselines; none trains its editor | Search snippets only |
| [Learning, Fast and Slow](https://arxiv.org/abs/2605.12484), May 2026 | RL on weights plus GEPA | RL updates the task model; GEPA with a **frozen** gpt-5.2 reflector updates a text context. No multi-agent system, no blame | Low: shows the two can be combined, but the reflector is not trained | Read (partial) |
| [From Agent Failures to Text Policies](https://arxiv.org/abs/2607.20668), Jul 2026 | Text-rule learning, no RL | A frozen 7B actor proposes rules from trajectories; TextWorld-style tasks | Low | Read (partial) |
| [Reflection in the Dark](https://arxiv.org/abs/2603.18388), Mar 2026 | GEPA analysis | Why black-box reflection fails; no training | Low | Search snippets only |
| [CCPO](https://arxiv.org/abs/2603.21563), [C3](https://arxiv.org/abs/2603.06859), [COSAC](https://arxiv.org/abs/2604.17693) | RL on agent weights | Counterfactual credit used to train model weights in multi-agent teams, not prompts | Low (blame idea only) | Search snippets only |
| [MapCoder-Lite](https://arxiv.org/abs/2509.17489) | Distillation | Distils MapCoder into one 7B model by fine-tuning weights (the plan's own citation) | Low | Not re-read |

Not located: **PRewrite** (Google), an RL-trained prompt rewriter. A blog post describes it; I did not find the paper. Find it before the write-up.

## Findings that bear on the plan

- **Small reflectors may not leave much headroom, or may fail outright.** The GEPA paper reports a Qwen3-8B reflector still giving about +9% on GPT-4.1-mini, while a practitioner write-up (Decagon) found a GPT-4o-mini reflector left the prompt essentially unchanged. The P5 headroom check (M2 beats R1 by at least 3 points) is the right place to find out which side a 3B editor on MapCoder falls on.
- **Cold-start for small editors.** R³L reports a 1.5B model initially struggles to write actionable self-corrections. That supports the SFT warm start and is a warning for the 1.5B screening runs.
- **RLPE's untrained iteration gains were small** (a few points). Treat multi-round editing as an open question, not a given.

## Plan claims checked (MAS-PromptBench and neighbours)

- GEPA at ICLR 2026 (oral): confirmed. TRUCE at ICML 2026 with the plan's title: confirmed. "Trains nothing": not verified.
- MAS-PromptBench evaluates **eight** optimizers per its project page and GitHub README: MAS-GEPA, MAS-MIPRO, HiveMind, MAPRO, MASPO, MASPOB, MAMUT-GEPA and an eighth that the **page calls TRUCE and the README calls TAVO**. The arXiv abstract only mentions two. The README says the code was refactored on 2026-10-22, so the page and v1 of the paper may describe different sets. Check which before the resume line says "8 published optimizers".
- Task models: Qwen3.5-9B (default) and Llama-3.1-8B-Instruct (a subset of cells): confirmed. Tasks include APPS, LiveCodeBench, BFCL, ToolHop and HotpotQA: confirmed. Topologies: single, independent, sequential, centralized, decentralized. Team sizes 2, 4, 8, 10.
- **MapCoder is not in MAS-PromptBench.** P4 registers it as a new team, so "the same protocol as the published methods" holds only if we match their protocol closely.
- **The benchmark's own reflection model is Qwen3.5-122B-A10B-FP8** (per the README), not a frontier API model. The plan's M2 uses "Claude Sonnet or GPT-class". For the P4 reproduction use the benchmark's reflector; M2 is a separate choice and should be labelled as such.
- **Budget mismatch:** the benchmark's protocol is 600 rollouts per job; the plan's budget is 1,500 pipeline runs. Decide at P4 whether the transfer cells use 600 for comparability.
- **No published GEPA number for a sequential APPS cell could be read**; the per-cell tables did not extract. The project page's ablation (HotpotQA, LiveCodeBench, BFCL) shows MAS-GEPA at +12.0 on sequential, which is not the APPS cell P4 needs. Find the number in the paper's tables.
- Plug-in point for P4: `optimizers/<method>/integration.py`. The repo is MIT licensed (not verified from the LICENSE file).

## Search log

Eleven web searches and four paper-reading passes (one on MAS-PromptBench, three on the closest papers) on 2026-12-14. Queries, in order:

1. RL-trained small prompt optimizer, GRPO, frozen LLM
2. GEPA reflector trained with RL
3. Multi-agent prompt optimization, credit assignment, counterfactual replay
4. MAS-PromptBench optimizers
5. TRUCE credit assignment
6. Small LLM trained with RL to edit system prompts from failure trajectories
7. RL-trained meta-agent for multi-agent workflows (FlowReasoner, ScoreFlow, W4S)
8. Learned prompt optimizer, GRPO, generalization to unseen tasks and models
9. CREDIT counterfactual replay, GEPA, moral hazard
10. Fine-tuning the optimizer LLM itself with RL (current prompt plus feedback in, revision out)
11. Distilling or training a small GEPA reflector by SFT or RL

## Limits

- Web search is not exhaustive. No Google Scholar, OpenReview or conference-proceedings sweep was done, and no citation-chasing from DCAPO or RLPE. Do that before the write-up (the plan allots week 1).
- Most of these papers are dated 2026 and I could not check them against anything I knew beforehand. "Read (partial)" means the first ~40k characters of the HTML page plus a machine summary of the rest; "snippets only" means a search-result excerpt. Neither is a full read. Treat every number here as unverified until read in the paper.
- `python -m gates.p0` checks that this file has a verdict and that every entry carries a link. It cannot check completeness. That is a human judgement, and this verdict is mine to propose, not yours to take on trust.
