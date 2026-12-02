#!/usr/bin/env bash
# Render a short clip of each training run's latest checkpoint every INTERVAL seconds into
# reports/videos/progress/ (file names carry the run name and step count). Needs OpenGL.
#   scripts/progress_videos.sh [INTERVAL=2700] [UNTIL_EPOCH]
cd "$(dirname "$0")/.."
INTERVAL=${1:-2700}
UNTIL=${2:-$(( $(date +%s) + 8*3600 ))}
mkdir -p reports/videos/progress
while [ "$(date +%s)" -lt "$UNTIL" ]; do
  for run in runs/vast_mvbc3_grasp runs/vast_mvbc3_place runs/mvcur3_grasp runs/mvcur3_place; do
    ck="$run/latest.pt"; [ -f "$ck" ] || continue
    case "$run" in
      *grasp*) args="--task lift --max-seconds 8" ;;
      *place*) args="--task place --in-hand 0.02 --max-seconds 14" ;;
    esac
    .venv/bin/python scripts/render_rollouts.py --policy "$ck" $args --seeds 1 --seed0 9700000 --tag _progress >/dev/null 2>&1 \
      && echo "$(date +%H:%M) rendered $run"
  done
  mv reports/videos/*_progress_*.mp4 reports/videos/progress/ 2>/dev/null
  sleep "$INTERVAL"
done
