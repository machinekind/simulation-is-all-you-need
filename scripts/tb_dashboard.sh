#!/usr/bin/env bash
# Live training dashboard: metrics.jsonl -> TensorBoard bridge + TensorBoard server.
#
# Usage (from anywhere):
#   scripts/tb_dashboard.sh            # http://localhost:6006, polls logs every 30 s
#   PORT=6007 INTERVAL=60 scripts/tb_dashboard.sh
# Ctrl-C stops both. Both run at low priority (nice 10) so training keeps the CPU.
# Every runs/<name>/metrics.jsonl (train.py, dagger.py, build_dagger.py) appears
# automatically; filter runs in the TensorBoard sidebar regex box (e.g. "mac_build").
# See scripts/tb_sync.py for the tag layout.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
PORT=${PORT:-6006}
INTERVAL=${INTERVAL:-30}
NICE="nice -n 10"; $NICE true 2>/dev/null || NICE=""

$NICE $PY scripts/tb_sync.py --interval "$INTERVAL" &
SYNC=$!
trap 'kill $SYNC 2>/dev/null' EXIT INT TERM
$NICE .venv/bin/tensorboard --logdir runs/_tb --host 127.0.0.1 --port "$PORT" \
    --reload_interval "$INTERVAL" --load_fast=false
