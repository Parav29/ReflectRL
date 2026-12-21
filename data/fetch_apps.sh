#!/usr/bin/env bash
# Fetch the raw APPS splits as JSONL (train 107 MB, test 1.3 GB). The real loader, overlap filter and
# frozen split ids arrive in P3; these are only the raw files.
# NOTE (see docs/data_notes.md): in this release the train split's stdin problems carry one test each,
# the example from the statement. The test split has the real hidden tests (median ~80 per problem).
set -euo pipefail
cd "$(dirname "$0")/.."

dest=data/raw/apps
mkdir -p "$dest"
for split in train test; do
  [ -s "$dest/$split.jsonl" ] || curl -fL --retry 3 -o "$dest/$split.jsonl" "https://huggingface.co/datasets/codeparrot/apps/resolve/main/$split.jsonl"
  (command -v sha256sum >/dev/null && sha256sum "$dest/$split.jsonl" || shasum -a 256 "$dest/$split.jsonl") | tee "$dest/$split.jsonl.sha256"
done
