#!/usr/bin/env bash
# Build the serving venv (kept apart from the light dev venv) and fetch the executor weights.
#   bash serving/setup_serve_env.sh            # Qwen/Qwen3.5-9B
#   EXECUTOR_MODEL=Qwen/... bash serving/setup_serve_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${EXECUTOR_MODEL:-Qwen/Qwen3.5-9B}"
# vLLM is pinned to 0.19.1 on purpose. This machine's NVIDIA driver is 550 (CUDA 12.4). vLLM 0.35.0 ships a
# CUDA 13 build (torch 2.14+cu130) and torch refuses to start on it: "driver too old". 0.19.1 is a CUDA 12 build
# (kernels link libcudart.so.12, torch 2.10) and already knows the Qwen3_5 architecture. Raise this only after
# the driver is upgraded, and rerun gates.p1 when you do.
VLLM_VERSION="${VLLM_VERSION:-0.19.1}"

rm -rf .venv-serve
uv venv --python 3.11 .venv-serve
uv pip install --python .venv-serve/bin/python "vllm==$VLLM_VERSION"

.venv-serve/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda runtime", torch.version.cuda, "| gpu available", torch.cuda.is_available())
PY

.venv-serve/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"
