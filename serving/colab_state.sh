#!/usr/bin/env bash
# Keep a Colab VM's work alive across lost sessions: Colab's /content dies with the session.
#   COLAB_SESSION=<name> bash serving/colab_state.sh pull   # VM runs/ + split progress -> runs/colab_state.tgz on this machine
#   COLAB_SESSION=<name> bash serving/colab_state.sh push   # put runs/colab_state.tgz back onto a fresh VM (before colab_setup.sh)
# Pull snapshots each SQLite cache with SQLite's backup API, so a cache being written while it is copied is never torn.
set -euo pipefail
S="${COLAB_SESSION:?set COLAB_SESSION (see: colab sessions)}"
cd "$(dirname "$0")/.."
LOCAL=runs/colab_state.tgz
case "${1:-}" in
  pull)
    colab ssh -s "$S" -- 'cd /content/ReflectRL && rm -rf /content/state && mkdir -p /content/state && python3 - <<PY
import pathlib, shutil, sqlite3
src, dst = pathlib.Path("runs"), pathlib.Path("/content/state/runs")
for f in src.rglob("*") if src.exists() else []:
    if f.is_dir() or f.suffix in (".sqlite-wal", ".sqlite-shm"):
        continue
    out = dst / f.relative_to(src); out.parent.mkdir(parents=True, exist_ok=True)
    if f.suffix == ".sqlite":
        with sqlite3.connect(f) as a, sqlite3.connect(out) as b:
            a.backup(b)
    else:
        shutil.copy2(f, out)
p = pathlib.Path("data/splits/verify_progress.jsonl")
if p.exists():
    (pathlib.Path("/content/state/data/splits")).mkdir(parents=True, exist_ok=True); shutil.copy2(p, "/content/state/data/splits/")
PY
tar czf /content/state.tgz -C /content/state .' </dev/null
    mkdir -p runs && colab download -s "$S" /content/state.tgz "$LOCAL.tmp" >/dev/null
    tar -tzf "$LOCAL.tmp" >/dev/null || { echo "pull: corrupt download, kept the old backup"; exit 1; }
    # A VM whose restore failed would otherwise replace a big backup with an empty one.
    if [ -f "$LOCAL" ] && [ "$(wc -c < "$LOCAL.tmp")" -lt "$(( $(wc -c < "$LOCAL") / 2 ))" ]; then
      echo "pull: new snapshot is under half the old backup's size; kept the old one ($LOCAL.tmp left for inspection)"; exit 1
    fi
    mv "$LOCAL.tmp" "$LOCAL"
    echo "pulled $(du -h "$LOCAL" | cut -f1) to $LOCAL" ;;
  push)
    [ -f "$LOCAL" ] || { echo "no $LOCAL yet"; exit 0; }
    colab upload -s "$S" "$LOCAL" /content/state.tgz >/dev/null
    colab ssh -s "$S" -- 'mkdir -p /content/ReflectRL && tar xzf /content/state.tgz -C /content/ReflectRL && echo restored' </dev/null ;;
  *) echo "usage: colab_state.sh pull|push"; exit 2 ;;
esac
