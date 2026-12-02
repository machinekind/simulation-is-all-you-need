#!/usr/bin/env bash
# Live W&B dashboard: streams live runs' runs/<name>/metrics.jsonl to W&B, project "simulation-is-all-you-need".
# Credentials: WANDB_API_KEY (+ WANDB_BASE_URL) in the repo's .env, or `wandb login`.
#
# Usage (from anywhere):
#   scripts/wandb_dashboard.sh             # syncs every 30 s
#   INTERVAL=60 scripts/wandb_dashboard.sh
# Ctrl-C stops it. Runs at low priority (nice 10). Leave it running: any training that starts
# writing a metrics.jsonl shows up on its own. Past (not running) runs are never uploaded.
# Report with charts + glossary: `.venv/bin/python scripts/wandb_sync.py --report` (once).
# See scripts/wandb_sync.py for details.
set -euo pipefail
cd "$(dirname "$0")/.."
INTERVAL=${INTERVAL:-30}
NICE="nice -n 10"; $NICE true 2>/dev/null || NICE=""
exec $NICE .venv/bin/python scripts/wandb_sync.py --interval "$INTERVAL"
