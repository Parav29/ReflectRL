#!/usr/bin/env bash
# Rebuild a fresh Colab T4 VM for this repo and start the executor; run ON the VM from /content/ReflectRL
# (after serving/colab_sync.sh). Colab's /content does not survive a session, so this redoes everything; each step skips if done.
#   bash serving/colab_setup.sh          # executor log: $LOGDIR/executor.log (default /content)
# The executor is Qwen2.5-3B-Instruct in fp16 (plan.md, decisions.md 2026-12-21); T4 has no bf16. EDITOR_SERVE=1 also serves the
# untrained editor (Qwen2.5-1.5B-Instruct, name "editor") on GPU 1, port 8001: for B1 and evaluation, not while training. The old MapCoder executor was EXECUTOR_MODEL=QuantTrio/Qwen3.5-9B-AWQ.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${EXECUTOR_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
LOG="${LOGDIR:-/content}"  # Kaggle: LOGDIR=/kaggle/working
# EXECUTOR_DP=2 (Kaggle's 2x T4): one model copy per GPU behind the same port; falls back to one GPU if that fails to start.
DP="${EXECUTOR_DP:-1}"

[ -f .venv/.stamp ] || { uv venv -q --clear --seed .venv && .venv/bin/pip install -q -r requirements-dev.txt && touch .venv/.stamp; }
[ -x .venv-serve/bin/vllm ] || EXECUTOR_MODEL=$MODEL bash serving/setup_serve_env.sh
[ "${FETCH_APPS:-0}" = 1 ] && bash data/fetch_apps.sh  # APPS is only for the old MapCoder build

start() {  # $1 = data-parallel size
  local gpus=0; [ "$1" -gt 1 ] && gpus=$(seq -s, 0 $(($1 - 1)))
  CUDA_VISIBLE_DEVICES=$gpus MAX_NUM_SEQS=128 EXECUTOR_MODEL=$MODEL EXTRA_ARGS="--dtype half --attention-backend TRITON_ATTN --data-parallel-size $1" \
    setsid nohup bash serving/launch_executor.sh > "$LOG/executor.log" 2>&1 < /dev/null &
  local pid=$!
  for _ in $(seq 1 120); do
    curl -sf 127.0.0.1:8000/health >/dev/null && return 0
    if grep -q "Engine core initialization failed" "$LOG/executor.log" || ! kill -0 "$pid" 2>/dev/null; then
      tail -20 "$LOG/executor.log"; return 1
    fi
    sleep 10
  done
  return 1
}
if ! curl -sf 127.0.0.1:8000/health >/dev/null; then
  if ! start "$DP" && [ "$DP" -gt 1 ]; then
    echo "data-parallel $DP failed; falling back to one GPU"
    pkill -9 -f -- "[-]-served-model-name executor" || true; sleep 15
    start 1 || true
  fi
fi
curl -sf 127.0.0.1:8000/health >/dev/null && echo "executor ready"
if [ "${EDITOR_SERVE:-0}" = 1 ] && ! curl -sf 127.0.0.1:8001/health >/dev/null; then
  # EDITOR_LORA=<adapter dir>: serve the trained editor as "editor" (the base model is then "editor-base")
  LORA=${EDITOR_LORA:+--enable-lora --max-lora-rank 64 --lora-modules editor=$EDITOR_LORA}
  NAME=editor; [ -n "${EDITOR_LORA:-}" ] && NAME=editor-base
  CUDA_VISIBLE_DEVICES=1 PORT=8001 SERVED_NAME=$NAME MAX_NUM_SEQS=64 EXECUTOR_MODEL="${EDITOR_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
    EXTRA_ARGS="--dtype half --attention-backend TRITON_ATTN $LORA" setsid nohup bash serving/launch_executor.sh > "$LOG/editor.log" 2>&1 < /dev/null &
  for _ in $(seq 1 120); do curl -sf 127.0.0.1:8001/health >/dev/null && echo "editor ready" && break; sleep 10; done
fi
