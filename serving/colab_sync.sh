#!/usr/bin/env bash
# Push the local working tree (tracked + untracked, minus .gitignore'd) to a Colab VM at /content/ReflectRL.
# Code is edited locally only; the VM just runs it. runs/ and venvs on the VM are left alone.
#   COLAB_SESSION=f6864f bash serving/colab_sync.sh
# ponytail: files deleted locally are not deleted on the VM; wipe /content/ReflectRL if that ever matters.
set -euo pipefail
S="${COLAB_SESSION:?set COLAB_SESSION (see: colab sessions)}"
cd "$(dirname "$0")/.."
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git ls-files -co --exclude-standard | while IFS= read -r f; do [ -e "$f" ] && printf '%s\n' "$f"; done | COPYFILE_DISABLE=1 tar --no-xattrs -czf "$tmp/src.tgz" -T -
colab upload -s "$S" "$tmp/src.tgz" /content/src.tgz
echo '!mkdir -p /content/ReflectRL && tar xzf /content/src.tgz -C /content/ReflectRL && rm /content/src.tgz && echo synced' \
  | colab exec -s "$S"
