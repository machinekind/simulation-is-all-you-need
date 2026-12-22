#!/usr/bin/env bash
# Build an N-block Jenga tower on the real SO-101 arm using the pre-trained grasp and place policies.
# Usage:
#   N=3 PLACE=policy scripts/run_tower.sh
#   N=3 PLACE=scripted scripts/run_tower.sh
set -u
cd "$(dirname "$0")/.."
START=${START:-0}
N=${N:-3}
TRIES=${TRIES:-6}
PLACE=${PLACE:-policy}
GRASP=${GRASP:-weights/jenga/grasp.pt}
PLACE_CKPT=${PLACE_CKPT:-weights/jenga/place.pt}
LOGDIR=${LOGDIR:-data/hw_eval/tower_logs}
mkdir -p "$LOGDIR"

EXTRA=""
[ "$PLACE" = "scripted" ] && EXTRA="--scripted-place"
[ -n "${SO101_PORT:-}" ] && EXTRA="$EXTRA --port $SO101_PORT"

for ((lvl=START; lvl<N; lvl++)); do
  ok=0
  for ((t=1; t<=TRIES; t++)); do
    L="$LOGDIR/$(date +%H%M%S)_lvl${lvl}_try${t}.log"
    printf '\n0\n0\nauto tower run\n' | .venv/bin/python scripts/hw_eval.py chain \
      --ckpt "$GRASP" --place-ckpt "$PLACE_CKPT" --place-level "$lvl" \
      --end-home --trials 1 --grip-velocity 900 $EXTRA \
      > "$L" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "level $lvl try $t: hw_eval.py exited with code $rc (log: $L):"
      tail -n 15 "$L"
      exit $rc
    fi
    if grep -aq "SAFETY STOP" "$L"; then
      echo "level $lvl try $t: SAFETY STOP -> $(grep -a 'SAFETY STOP' "$L" | head -1) (log: $L)"
    fi
    if grep -aq "picked the BASE block" "$L"; then
      echo "level $lvl try $t: picked the tower block, put back"
      continue
    fi
    if grep -aq "LIFT DETECTED" "$L" && { grep -aq "scripted place at" "$L" || grep -aq "RELEASE" "$L"; }; then
      echo "level $lvl try $t: lifted + placed"
      ok=1
      break
    fi
    echo "level $lvl try $t: no lift (log: $L)"
  done
  [ $ok = 1 ] || { echo "level $lvl: gave up after $TRIES tries"; exit 1; }
done
echo "TOWER: $N levels placed"
