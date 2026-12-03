#!/usr/bin/env bash
# One build-student DAgger variant on one rented vast.ai GPU machine: rent -> upload code + init checkpoint + Depth
# Anything weights -> train a fixed step budget -> pull results every 10 min -> DESTROY (finished, or at the cost cap).
# The vastai CLI must already be logged in (no keys read here). Nothing from .env / data / runs is uploaded except the
# init checkpoint.
#
#   scripts/remote/vast_build.sh NAME MAX_USD STEPS_TOTAL -- <extra build_dagger.py args>
#   scripts/remote/vast_build.sh vb_ctrl 1.0 2250000 -- --batch 16
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
NAME=$1; MAXUSD=$2; STEPS=$3; shift 3; [ "${1:-}" = "--" ] && shift
EXTRA="$*"
INIT=${INIT:-runs/mac_build_s0/best_home_1p74M.pt}
LOG=runs/logs/$NAME.vast.log
mkdir -p runs/logs
exec >>"$LOG" 2>&1
echo "== $(date) $NAME max \$$MAXUSD steps $STEPS extra: $EXTRA"

Q='num_gpus=1 cpu_cores_effective>=24 cpu_ram>=48 reliability>0.98 inet_down>200 disk_space>=40 cuda_vers>=12.1 dph<=0.45 gpu_ram>=20'
OFFER=$(vastai search offers "$Q" -o dph --raw | python3 -c '
import json, sys
import os
skip = set(os.environ.get("SKIP_OFFERS", "").split())
o = [x for x in json.load(sys.stdin) if x.get("gpu_name") in ("RTX 3090", "RTX 4090", "RTX A5000", "RTX 3090 Ti", "A40", "RTX A6000")
     and str(x["id"]) not in skip and x.get("inet_up", 0) >= 100]
print(o[0]["id"], o[0]["dph_total"], o[0]["cpu_cores_effective"], o[0]["gpu_name"].replace(" ", "_"), int(o[0]["cpu_ram"] / 1024)) if o else print("")')
[ -n "$OFFER" ] || { echo "no offer"; exit 1; }
read -r OID DPH CORES GPU RAM <<<"$OFFER"
echo "offer $OID $GPU cores $CORES ram ${RAM}G \$$DPH/h"
IID=$(vastai create instance "$OID" --image pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime --disk 40 --ssh --direct --raw \
      | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("new_contract","") if d.get("success") else "")')
[ -n "$IID" ] || { echo "create failed"; exit 1; }
echo "instance $IID"
echo "$IID" > "runs/logs/$NAME.vast.iid"
START=$(date +%s)
DEADLINE=$(python3 -c "print(int($START + ($MAXUSD / $DPH) * 3600))")
destroy() { echo "destroying $IID ($(date))"; echo y | vastai destroy instance "$IID"; }
trap destroy EXIT

for _ in $(seq 1 90); do
  ST=$(vastai show instance "$IID" --raw 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("actual_status",""))' 2>/dev/null)
  [ "$ST" = "running" ] && break; sleep 10
done
[ "$ST" = "running" ] || { echo "never started ($ST)"; exit 1; }
SSHURL=$(vastai ssh-url "$IID"); HP=${SSHURL#ssh://}; HOST=${HP%:*}; PORT=${HP##*:}
S() { ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$PORT" "$HOST" "$@"; }
R() { rsync -az -e "ssh -o StrictHostKeyChecking=no -p $PORT" "$@"; }
for _ in $(seq 1 30); do S true 2>/dev/null && break; sleep 10; done

# explicit allow-list (never the whole folder: other sessions' worktrees, videos, data, .env live there)
S "mkdir -p /root/soarm101"
R -R --exclude '__pycache__' --exclude '*.bak*' --exclude '*.mp4' stacking scripts config urdf \
  calibration/robots/so_follower/my_follower.json "$HOST:/root/soarm101/" || { echo "upload failed"; exit 1; }
S "mkdir -p /root/soarm101/runs/mac_build_s0 /root/.cache/huggingface/hub"
R "$INIT" "$HOST:/root/soarm101/$INIT"
for _try in 1 2 3; do
  R -L "$HOME/.cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Small-hf" "$HOST:/root/.cache/huggingface/hub/" && \
    S "find /root/.cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Small-hf -name config.json | grep -q ." && break
  echo "DA weights upload try $_try failed"; sleep 15
done
S "find /root/.cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Small-hf -name model.safetensors | grep -q ." || { echo "upload failed (DA weights)"; exit 1; }
R "$INIT" "$HOST:/root/soarm101/$INIT" && S "test -s /root/soarm101/$INIT" || { echo "upload failed (init)"; exit 1; }
S 'bash -s' <<'REMOTE'
set -e
apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglib2.0-0 tmux rsync >/dev/null
pip install -q "mujoco==4.0.1" scipy pyyaml opencv-python-headless "gymnasium>=1.0" tensorboard "transformers==4.46.3"
cd /root/soarm101 && mkdir -p runs/logs
MUJOCO_GL=egl python -c "import mujoco; r=mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'),8,8); print('EGL ok')"
REMOTE
NC=$(S nproc); RAMG=$(S "free -g | awk '/Mem/ {print \$2}'")
E=$(python3 -c "print(max(8, min($NC - 4, int(($RAMG - 22) / 1.3), 24)))")
E=$(( E / 2 * 2 ))
echo "remote nproc $NC ram ${RAMG}G -> $E envs"
E=$(( E - 6 ))      # room for the curriculum controller's evaluation envs
S "cd /root/soarm101 && mkdir -p runs/$NAME && tmux new -d -s run 'export MUJOCO_GL=egl HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; python scripts/build_dagger.py --name $NAME --init $INIT --envs $E --groups 2 --steps $STEPS --device cuda --ckpt-every 25 --curriculum runs/$NAME/curriculum_stage.json $EXTRA > runs/logs/$NAME.log 2>&1; touch runs/$NAME.FINISHED'"
S "cd /root/soarm101 && tmux new -d -s cur 'export MUJOCO_GL=egl HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1; python scripts/diag/build_curriculum.py --name $NAME --file runs/$NAME/curriculum_stage.json > runs/$NAME/curriculum.log 2>&1'"
pull() { R "$HOST:/root/soarm101/runs/$NAME" "$ROOT/runs/" ; R "$HOST:/root/soarm101/runs/logs/$NAME.log" "$ROOT/runs/logs/" ; }
while true; do
  sleep 600
  NOW=$(date +%s)
  echo "$(date +%H:%M) spent ~\$$(python3 -c "print(round(($NOW-$START)/3600*$DPH, 2))") last: $(S "tail -c 300 /root/soarm101/runs/$NAME/metrics.jsonl 2>/dev/null | tail -1 | cut -c1-120")"
  pull
  if S "test -e /root/soarm101/runs/$NAME.FINISHED"; then echo finished; pull; break; fi
  if ! S "tmux has-session -t run" 2>/dev/null; then echo "tmux gone"; pull; S "tail -30 /root/soarm101/runs/logs/$NAME.log"; break; fi
  [ "$NOW" -ge "$DEADLINE" ] && { echo "cost cap reached"; pull; break; }
done
