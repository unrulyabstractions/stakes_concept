#!/usr/bin/env bash
# The cloud box guard's progress adapter: .claude/box_progress.sh <provider> <id>
# The guard reads the last line: progress <s> | ended <why> | unreachable <why> | unknown.
# Every box the registry (out/boxes/registry.json of the main checkout) does not list as live is `unknown`:
# other projects' boxes bill on the same accounts, and claiming one would get it torn down. When the answer
# cannot be computed at all, it is `unknown` too: the guard escalates a box no project claims, and never acts on it.
# scripts/box/progress.py computes the answer and documents each line.
cd "$(dirname "$0")/.." || { echo "unknown"; exit 0; }
last=$(python3 -m scripts.box.progress "${1:-}" "${2:-}" 2>/dev/null | tail -1)
case "$last" in
  progress\ *|ended\ *|unreachable\ *|unknown) echo "$last" ;;
  *) echo "unknown" ;;
esac
