#!/usr/bin/env bash
# Serve the frozen executor (Qwen3.5-9B) with vLLM on one GPU, OpenAI-compatible API on 127.0.0.1 only
# (this is a shared machine, so it is never bound to a public interface).
#   bash serving/launch_executor.sh                      # GPU 0, port 8000
#   CUDA_VISIBLE_DEVICES=1 PORT=8001 bash serving/launch_executor.sh
#
# Thinking mode is OFF by default (ENABLE_THINKING=1 to turn it on). MapCoder makes several calls per
# problem, so thinking would multiply the cost. Whether MAS-PromptBench runs Qwen3.5-9B with thinking is
# not yet checked; settle it at P4, because it changes how comparable our numbers are with the paper.
set -euo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
THINK=false
MODEL="${EXECUTOR_MODEL:-Qwen/Qwen3.5-9B}"
MM=(); [[ "$MODEL" == *Qwen3.5* ]] && MM=(--limit-mm-per-prompt '{"image": 0, "video": 0}')  # text-only models reject it
[ "${ENABLE_THINKING:-0}" = "1" ] && THINK=true

exec .venv-serve/bin/vllm serve "$MODEL" \
  --served-model-name "${SERVED_NAME:-executor}" \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN:-8192}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.92}" \
  --max-num-seqs "${MAX_NUM_SEQS:-32}" \
  --seed 0 \
  --default-chat-template-kwargs "{\"enable_thinking\": $THINK}" \
  "${MM[@]}" \
  ${EXTRA_ARGS:-}  # e.g. EXTRA_ARGS="--no-enable-prefix-caching"; env vars such as VLLM_BATCH_INVARIANT pass straight through
