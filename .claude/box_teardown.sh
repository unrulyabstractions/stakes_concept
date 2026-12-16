#!/usr/bin/env bash
# The cloud box guard's teardown adapter: .claude/box_teardown.sh <provider> <id>
# Exits 0 only after scripts/box/teardown.py proved every file of the box has a same-size copy here and the box is
# gone from two complete listings. Any failed step leaves the box alone and exits non-zero.
cd "$(dirname "$0")/.." || exit 1
exec python3 -m scripts.box.teardown "${1:-}" "${2:-}"
