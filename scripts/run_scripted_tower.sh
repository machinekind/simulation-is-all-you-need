#!/usr/bin/env bash
# Build a tower with the scripted wrist-camera pipeline; restart from level 0 (up to 3x) when the script reports a
# failed tower (exit code 3: it already took the remains apart).
cd "$(dirname "$0")/.."
LEVELS=${LEVELS:-4}
for attempt in 1 2 3 4; do
  echo "=== attempt $attempt"
  .venv/bin/python -u scripts/scripted_tower.py --start-level 0 --levels $LEVELS --tries 14 "$@"
  rc=$?
  [ $rc -eq 3 ] || exit $rc
done
