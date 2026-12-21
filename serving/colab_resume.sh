#!/usr/bin/env bash
# On a fresh Colab session: push code and the last state backup, then launch setup -> (reference check || P2 gate), all detached.
#   COLAB_SESSION=promptsmith bash serving/colab_resume.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${COLAB_SESSION:?set COLAB_SESSION}"
bash serving/colab_sync.sh
bash serving/colab_state.sh push
colab ssh --force -s "$COLAB_SESSION" -- 'cd /content/ReflectRL && (setsid nohup bash -c "bash serving/colab_setup.sh > /content/setup.log 2>&1; echo EXIT=\$? >> /content/setup.log; (nice -n 19 .venv/bin/python -u -m data.splits verify > /content/verify.log 2>&1; echo EXIT=\$? >> /content/verify.log) & grep -q \"executor ready\" /content/setup.log && .venv/bin/python -u -m gates.p2 > /content/p2.log 2>&1; echo EXIT=\$? >> /content/p2.log; wait" > /dev/null 2>&1 < /dev/null &); echo launched' </dev/null
