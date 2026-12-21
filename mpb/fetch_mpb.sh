#!/usr/bin/env bash
# Fetch MAS-PromptBench at the commit our ids and notes were checked against (data/mpb_apps_ids.json).
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=ca336b14bed6d8be963914f36495ad309f332eb0
[ -d third_party/MAS-PromptBench/.git ] || git clone -q https://github.com/juyangbai/MAS-PromptBench.git third_party/MAS-PromptBench
git -C third_party/MAS-PromptBench checkout -q "$COMMIT"
echo "MAS-PromptBench at $(git -C third_party/MAS-PromptBench rev-parse --short HEAD)"
