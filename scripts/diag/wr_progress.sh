#!/usr/bin/env bash
# One progress snapshot of the vast.ai wrist run: pull, plot, render one rollout of the latest checkpoint.
#   scripts/diag/wr_progress.sh [RUN] [SSH_HOST] [SSH_PORT]
cd "$(dirname "$0")/../.."
RUN=${1:-vast_da3}; HOST=${2:-root@74.126.26.42}; PORT=${3:-40438}
rsync -az -e "ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p $PORT" "$HOST:/root/soarm101/runs/$RUN/" "runs/$RUN/" 2>/dev/null
MPLCONFIGDIR=${TMPDIR:-/tmp} .venv/bin/python scripts/diag/run_progress.py "runs/$RUN"
.venv/bin/python scripts/render_rollouts.py --policy "runs/$RUN/latest.pt" --task lift --max-seconds 8 --seeds 2 \
  --seed0 9700000 --tag _progress 2>&1 | grep -v ARB_clip | grep mp4
