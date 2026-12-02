#!/usr/bin/env bash
# Build an N-block tower on the real arm: per level, stage-1 (learned) picks a block -- retried up to TRIES times --
# and the put-down is either SCRIPTED (default) or the stage-2 policy (PLACE=policy). The arm ends each attempt
# raised at the start pose (--end-home) so it never folds onto the tower. Training processes listed in PAUSE_PIDS
# are paused (SIGSTOP) while the arm runs so they can't slow the 10 Hz control loop.
#   N=2 TRIES=6 PLACE=scripted PAUSE_PIDS="123 456" scripts/run_tower.sh
set -u
cd "$(dirname "$0")/.."
START=${START:-0}; N=${N:-2}; TRIES=${TRIES:-6}; PLACE=${PLACE:-scripted}
GRASP=${GRASP:-runs/vast_da10/hw_trial.pt}; PLACE_CKPT=${PLACE_CKPT:-runs/mac_s2floor/latest.pt}
LOGDIR=${LOGDIR:-data/hw_eval/tower_logs}; mkdir -p "$LOGDIR"
EXTRA=""; [ "$PLACE" = "scripted" ] && EXTRA="--scripted-place"
[ -n "${PAUSE_PIDS:-}" ] && kill -STOP $PAUSE_PIDS 2>/dev/null
trap '[ -n "${PAUSE_PIDS:-}" ] && kill -CONT $PAUSE_PIDS 2>/dev/null' EXIT
for ((lvl=START; lvl<N; lvl++)); do
  ok=0
  for ((t=1; t<=TRIES; t++)); do
    L="$LOGDIR/$(date +%H%M%S)_lvl${lvl}_try${t}.log"
    printf '\n4\n0\nauto tower run, relabel from logs/video\n' | timeout 600 .venv/bin/python scripts/hw_eval.py chain \
      --ckpt "$GRASP" --place-ckpt "$PLACE_CKPT" --place-level $lvl --end-home --trials 1 --grip-velocity 900 $EXTRA \
      > "$L" 2>&1
    if grep -aq "SAFETY STOP" "$L"; then echo "level $lvl try $t: SAFETY STOP -> $(grep -a 'SAFETY STOP' "$L" | head -1)"; fi
    if grep -aq "picked the BASE block" "$L"; then echo "level $lvl try $t: picked the tower block, put back"; continue; fi
    if grep -aq "LIFT DETECTED" "$L" && { grep -aq "scripted place at" "$L" || grep -aq "release" "$L"; }; then
      echo "level $lvl try $t: lifted + put down ($(grep -a 'scripted place at' "$L" | head -1))"; ok=1; break
    fi
    echo "level $lvl try $t: no lift"
  done
  [ $ok = 1 ] || { echo "level $lvl: gave up after $TRIES tries"; exit 1; }
done
echo "TOWER: $N levels placed"
