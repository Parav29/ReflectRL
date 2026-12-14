# Executor and sandbox notes (P1)

Measured 2026-12-14. Raw numbers: `docs/executor_record.json`. Rerun with `python -m gates.p1` (start the server first).

## Setup

- Executor: `Qwen/Qwen3.5-9B`, bf16, served by vLLM on **GPU 0 only**, bound to `127.0.0.1` (shared machine).
  `bash serving/setup_serve_env.sh` builds `.venv-serve`; `bash serving/launch_executor.sh` starts it.
- **vLLM is pinned to 0.19.1.** The driver here is 550 (CUDA 12.4). vLLM 0.35.0 ships a CUDA 13 build and torch refuses to start on it
  ("driver too old"). 0.19.1 is a CUDA 12 build (torch 2.10+cu128), knows the `Qwen3_5` architecture, and runs. Raise the pin only after
  a driver upgrade, then rerun the gate.
- Context is capped at 8,192 tokens and the KV cache holds only about 24k-37k tokens (it varied between launches): the weights take 19 of the
  24 GB. Long prompts therefore cut real concurrency below the nominal batch of 32.
- **Thinking mode is off.** MapCoder makes several calls per problem, so thinking would multiply the cost. Whether MAS-PromptBench runs
  Qwen3.5-9B with thinking has not been checked. Settle it at P4: it changes how comparable our numbers are with the paper.
- GPU 1 is **not free**: another process was holding about 16 GB of its 24 GB when I started. Editor training on that card has about 8 GB
  to work with unless that changes. I did not touch it.

## Temperature 0 is not reproducible across batches

The plan's P1 item is met: the same prompt run alone twice gives identical output, and a repeat call is a cache hit that never reaches the
server (checked against vLLM's own request counter). But with batching, the output for a prompt depends slightly on what else is in the batch,
so two *identical* batches of 32 disagree on many prompts (200-token generations; the numbers are rounds 2 and 3 against round 1):

| Server configuration | Prompts that differ, of 32 |
| --- | --- |
| default (prefix caching on) | 11 and 13 in the probe; 15, then 17 and 19, in gate runs |
| prefix caching off | 8 and 15 |
| prefix caching off + `VLLM_BATCH_INVARIANT=1` + FLASH_ATTN | 10 and 10 |

No configuration removed it. Reading vLLM's source, its invariant matmul kernels are enabled only for compute capability 8.0, 8.9 and 10.x;
this GPU is 8.6 and gets only the cuBLAS split-K workaround. That is an inference from the code, not something tested on other hardware.
Serving one request at a time would be deterministic but roughly an order of magnitude slower (not measured).

**What this means:**

1. The cache makes any re-evaluation of the same prompt on the same problem exact. Unchanged calls in a paired comparison are free and identical.
2. A *fresh* call (cache miss) for an unchanged prompt can still differ slightly. That is real reward noise. The P5 noise-floor run on a fixed batch
   must **bypass the cache** (`use_cache=False`) or it will measure zero and prove nothing.
3. The plan's own tolerance is P2's "two full runs agree within 2 points pass@1". That, not bitwise equality, is where this gets judged.
4. If it turns out too noisy: an A100 or H100 (capability 8.0/9.0) is where vLLM's batch-invariant mode is built to work.

## Throughput (one RTX A5000, batch 32, 100 distinct prompts, `max_tokens=512`)

96 calls/min, about 670 completion tokens/s; mean prompt 574 tokens, mean completion 419 tokens.
**62 of 100 completions hit the 512-token cap**, so real MapCoder calls will be longer than this and the number is optimistic.

**Against the plan:** its Compute section assumed 1-2 minutes for a step of about 1,000 executor calls. At 96 calls/min that is roughly 10 minutes if
every call were fresh, so 300 steps would be about 50 hours per seed on one card, not 5-10. Not every call is fresh (edits change one agent, so
upstream calls and the old-prompt baseline come from the cache; many problems stop before the debugger), so the true figure is lower. How much
lower is unknown until P2 measures real MapCoder traffic. Re-budget the Compute table at P5, and expect to cut the reward batch or the debug rounds.

## Sandbox (`envs/sandbox/`)

Namespaces and rlimits, because there is no container runtime here: `unshare -rn` (own user and network namespace, no interfaces) plus
`prlimit` (address space, CPU, output size). The wall clock kills the whole session. A program that tries to connect is refused, loopback included.

Known limits: the filesystem is still **readable** by the program under test, so a program could in principle read data files on disk; a fork bomb is
stopped only by the wall-clock timeout. Neither matters for the planned use (the executor writes ordinary solutions), but the first one is worth closing
before an RL-trained editor can learn to exploit it.

If namespaces are unavailable the runner raises `SandboxUnavailable` instead of running unisolated. On Ubuntu 24.04 that needs
`sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`; CI does this, **untested until the first GitHub Actions run**.

Python's `-I` flag is deliberately not used: it ignores `PYTHONHASHSEED`, which made solutions that print a set differ run to run (caught by a test).
