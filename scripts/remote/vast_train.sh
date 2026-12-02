#!/usr/bin/env bash
# Rent one vast.ai machine, train the multi-view depth skills there, copy results back, DESTROY the machine.
# Run it YOURSELF (it reads your API key from .env; the key is passed to the vastai CLI only, never uploaded):
#
#   scripts/remote/vast_train.sh            # defaults: BUDGET=3.00 USD, 2 parallel runs (grasp + place skills)
#   BUDGET=2.50 scripts/remote/vast_train.sh
#
# Safety:
#  * hard budget: max runtime = (BUDGET - 0.30 margin) / hourly price; the machine is destroyed at that deadline
#    even if training is still running (results copied every 15 min, and once more before destroying);
#  * Ctrl-C at any time also destroys the machine (trap);
#  * .env, .venv, data/, runs/, third_party/ and .git are never uploaded.
# Needs: .env with VAST_API_KEY=... (or VASTAI_API_KEY / VAST_KEY), an SSH key in ~/.ssh registered on vast.ai,
#        rsync, and the vastai CLI (.venv/bin/vastai, installed).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
BUDGET=${BUDGET:-3.00}
MARGIN=0.30
STEPS=${STEPS:-6e7}
set -a; source .env; set +a
KEY=${VAST_API_KEY:-${VASTAI_API_KEY:-${VAST_KEY:-}}}
[ -n "$KEY" ] || { echo "no VAST_API_KEY in .env"; exit 1; }
V() { .venv/bin/vastai --api-key "$KEY" "$@"; }

echo "Searching offers (RTX 3090 or cheaper GPU, >= 24 CPU cores, reliable, <= \$0.35/h)..."
QUERY='num_gpus=1 cpu_cores_effective>=24 reliability>0.98 dph<=0.35 inet_down>200 disk_space>=30 cuda_vers>=12.1'
OFFER=$(V search offers "$QUERY gpu_name=RTX_3090" -o 'dph' --raw | python3 -c 'import json,sys; o=json.load(sys.stdin); print(o[0]["id"], o[0]["dph_total"], o[0]["cpu_cores_effective"], o[0]["gpu_name"]) if o else print("")')
if [ -z "$OFFER" ]; then
  OFFER=$(V search offers "$QUERY" -o 'dph' --raw | python3 -c 'import json,sys; o=json.load(sys.stdin); print(o[0]["id"], o[0]["dph_total"], o[0]["cpu_cores_effective"], o[0]["gpu_name"]) if o else print("")')
fi
[ -n "$OFFER" ] || { echo "no suitable offer right now"; exit 1; }
read -r OID DPH CORES GPU <<<"$OFFER"
HOURS=$(python3 -c "print(max(0.0, ($BUDGET-$MARGIN)/$DPH))")
echo "Offer $OID: $GPU, $CORES cores, \$$DPH/h -> max runtime ${HOURS} h within \$$BUDGET (incl. \$$MARGIN margin)"
read -r -p "Rent it? [y/N] " ok; [ "$ok" = "y" ] || exit 0

IID=$(V create instance "$OID" --image pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime --disk 30 --ssh --direct --raw \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["new_contract"])')
echo "instance $IID created"
cleanup() { echo "destroying instance $IID"; V destroy instance "$IID" || true; }
trap cleanup EXIT INT TERM
START=$(date +%s)
DEADLINE=$(python3 -c "print(int($START + $HOURS*3600))")

for _ in $(seq 1 60); do
  ST=$(V show instance "$IID" --raw | python3 -c 'import json,sys; print(json.load(sys.stdin).get("actual_status",""))')
  [ "$ST" = "running" ] && break; sleep 10
done
SSHURL=$(V ssh-url "$IID")            # ssh://root@HOST:PORT
HOSTPORT=${SSHURL#ssh://}; HOST=${HOSTPORT%:*}; PORT=${HOSTPORT##*:}
SSH="ssh -o StrictHostKeyChecking=no -p $PORT $HOST"
for _ in $(seq 1 30); do $SSH true 2>/dev/null && break; sleep 10; done

echo "uploading code (no .env / data / runs / venv)..."
rsync -az -e "ssh -o StrictHostKeyChecking=no -p $PORT" --exclude .venv --exclude data --exclude runs --exclude .env \
  --exclude '*.env' --exclude third_party --exclude .git --exclude .cache --exclude reports/videos ./ "$HOST:/root/soarm101/"
$SSH 'bash -s' <<'REMOTE'
set -e
apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglib2.0-0 tmux rsync >/dev/null
pip install -q "mujoco==4.0.1" scipy pyyaml "opencv-python-headless" "gymnasium>=1.0" tensorboard
cd /root/soarm101 && mkdir -p runs/logs
NC=$(nproc); E=$(( NC / 2 - 1 ))
export MUJOCO_GL=egl
python -c "import mujoco; r=mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'),8,8); print('EGL ok')"
REMOTE
NC=$($SSH nproc); E=$(( NC / 2 - 1 ))
$SSH "cd /root/soarm101 && MUJOCO_GL=egl tmux new -d -s grasp 'python scripts/train.py --obs depth --rand full --viewpoint wide --views 2 --name vast_mv_grasp --envs $E --steps $STEPS --seed 20 --stage 1 --max-stage 1 --ent 0.002 --lr 3e-4 --lr-final 5e-5 --target-kl 0.02 --ckpt-every 100 > runs/logs/vast_mv_grasp.log 2>&1'"
$SSH "cd /root/soarm101 && MUJOCO_GL=egl tmux new -d -s place 'python scripts/train.py --obs depth --rand full --viewpoint wide --views 2 --name vast_mv_place --envs $E --steps $STEPS --seed 21 --stage 2 --max-stage 2 --reverse-prob 1.0 --reverse-r0 0.02 --ent 0.002 --lr 3e-4 --lr-final 5e-5 --target-kl 0.02 --ckpt-every 100 > runs/logs/vast_mv_place.log 2>&1'"
echo "training started ($E envs per run). Copying results back every 15 min until the deadline."

pull() { rsync -az -e "ssh -o StrictHostKeyChecking=no -p $PORT" "$HOST:/root/soarm101/runs/" "$ROOT/runs/" || true; }
while true; do
  NOW=$(date +%s)
  SPENT=$(python3 -c "print(round(($NOW-$START)/3600*$DPH, 2))")
  RUNNING=$($SSH "tmux ls 2>/dev/null | wc -l" || echo 0)
  echo "$(date +%H:%M) spent ~\$$SPENT, tmux sessions running: $RUNNING"
  pull
  [ "$NOW" -ge "$DEADLINE" ] && { echo "budget deadline reached"; break; }
  [ "$RUNNING" -eq 0 ] && { echo "training finished"; break; }
  sleep 900
done
pull
echo "results in runs/vast_mv_grasp and runs/vast_mv_place; destroying the instance now."
