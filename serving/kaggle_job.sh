#!/usr/bin/env bash
# Run a command as a Kaggle batch job on 2x T4 (executor data-parallel on both GPUs, then the command). Needs `kaggle` logged in.
#   bash serving/kaggle_job.sh <name> "<command>" [previous-kernel-slug-to-resume-from]
#   bash serving/kaggle_job.sh p2 "(nice -n 19 .venv/bin/python -m data.splits verify &) ; .venv/bin/python -u -m gates.p2"
# Code (+ runs/colab_state.tgz as state.tgz, if present) goes up as the private dataset <user>/reflectrl-code.
# Watch: kaggle kernels status <user>/reflectrl-<name>   Fetch: kaggle kernels output <user>/reflectrl-<name> -p runs/kaggle/<name>
set -euo pipefail
NAME="${1:?job name}"; CMD="${2:?command}"; PREV="${3:-}"
cd "$(dirname "$0")/.."
U=$(kaggle config view | sed -n 's/^- username: //p'); [ -n "$U" ] || { echo "kaggle: not logged in"; exit 1; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

mkdir -p "$tmp/code"
git ls-files -co --exclude-standard | while IFS= read -r f; do [ -e "$f" ] && printf '%s\n' "$f"; done \
  | COPYFILE_DISABLE=1 tar --no-xattrs -czf "$tmp/code/reflectrl_src.tgz" -T -
[ -f runs/colab_state.tgz ] && cp runs/colab_state.tgz "$tmp/code/state.tgz"
printf '{"title": "reflectrl-code", "id": "%s/reflectrl-code", "licenses": [{"name": "other"}]}\n' "$U" > "$tmp/code/dataset-metadata.json"
if kaggle datasets status "$U/reflectrl-code" >/dev/null 2>&1; then
  kaggle datasets version -p "$tmp/code" -m "$(date -u +%FT%TZ)" -q
else
  kaggle datasets create -p "$tmp/code" -q   # private by default
fi
for _ in $(seq 60); do [ "$(kaggle datasets status "$U/reflectrl-code" 2>/dev/null)" = ready ] && break; sleep 10; done

mkdir -p "$tmp/kernel"
CMD="$CMD" python3 -c 'import json,os,sys; s=open(sys.argv[1]).read(); print(s.replace("\"__JOB__\"", json.dumps(os.environ["CMD"])), end="")' \
  serving/kaggle/job.py > "$tmp/kernel/job.py"
SOURCES=$([ -n "$PREV" ] && printf '"%s"' "$PREV" || true)
cat > "$tmp/kernel/kernel-metadata.json" <<JSON
{"id": "$U/reflectrl-$NAME", "title": "reflectrl-$NAME", "code_file": "job.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$U/reflectrl-code"], "kernel_sources": [$SOURCES], "competition_sources": []}
JSON
kaggle kernels push -p "$tmp/kernel" --accelerator NvidiaTeslaT4  # = "GPU T4 x2"
echo "status: kaggle kernels status $U/reflectrl-$NAME   output: kaggle kernels output $U/reflectrl-$NAME -p runs/kaggle/$NAME"
