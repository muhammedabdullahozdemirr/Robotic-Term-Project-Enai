#!/usr/bin/env bash
# Usage: scripts/make_zip.sh [--list] [OUT.zip]
# Tracked files + MAPF-GPT source at the pinned commit (with LICENSE, no weights).
set -euo pipefail
cd "$(dirname "$0")/.."
LIST=0
if [ "${1:-}" = "--list" ]; then LIST=1; shift; fi
OUT="${1:-../EnAi_MAPF_code.zip}"
UP=third_party/MAPF-GPT
PIN=d6307447ddc6bc2b7bf5da4f81d4e0707fbc8fa3

[ "$(git -C $UP rev-parse HEAD)" = "$PIN" ] || { echo "MAPF-GPT is not at $PIN" >&2; exit 1; }
git -C $UP diff --quiet HEAD || { echo "MAPF-GPT has local changes" >&2; exit 1; }

files() {
  git ls-files | grep -vx "$UP"
  git -C $UP ls-files | sed "s#^#$UP/#"
}
keep() {
  grep -v -E '(^|/)(CLAUDE\.md|\.claude/|local/|\.git/)' |
    grep -v -E '\.md$|_detect\.jsonl$|\.(pt|pth|ckpt|safetensors)$|(^|/)weights/' || true
  printf 'README.md\n%s/README.md\n' "$UP"
}

if [ $LIST = 1 ]; then files | keep | sort -u; exit 0; fi
TMP=$(mktemp)
files | keep | sort -u > "$TMP"
rm -f "$OUT"
zip -X -q "$OUT" -@ < "$TMP"
rm -f "$TMP"
echo "$OUT: $(wc -c < "$OUT" | tr -d ' ') bytes"
