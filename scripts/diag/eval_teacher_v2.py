"""Deterministic evaluation of a state teacher (policy mean) on table starts, with grasp-centring statistics.

Per episode: success, hang (lifted block hanging), grasp offset |s| and tilt of the held block when it first
reaches 3 cm (the stage-1 -> stage-2 handover moment), number of loose blocks.

  .venv/bin/python scripts/diag/eval_teacher_v2.py runs/teacher_s1_v2/best.pt --stage 1 --task task_v2 --rand-cfg randomization_v2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stacking.env import StackingEnv  # noqa: E402
from stacking.ppo import ActorCritic  # noqa: E402

KEYS = ["proprio", "goal", "priv"]

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--stage", type=int, default=2)
ap.add_argument("--task", default="task_v2")
ap.add_argument("--rand-cfg", default="randomization_v2")
ap.add_argument("--episodes", type=int, default=60)
ap.add_argument("--in-hand", action="store_true", help="stage 2: allow the usual in-hand / reverse starts")
ap.add_argument("--seed", type=int, default=10_000)
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
a = ck["args"]
env = StackingEnv(stage=args.stage, obs_mode="state", rand="full", seed=args.seed, servo=a.get("servo", "sysid"),
                  grip=a.get("grip", "binary"), ctrl_i=a.get("ctrl_i", 0.3), block_steps=a.get("block_steps") or 250,
                  calib_noise=True, calib_dz=a.get("calib_dz", 0.004), full_lift_horizon=True, eval_mode=True,
                  task_cfg=args.task, rand_cfg=args.rand_cfg)
model = ActorCritic(env.observation_space, 5, "state")
model.load_state_dict(ck["model"], strict=False)
model.eval()
rows = []
for ep in range(args.episodes):
    opts = {"stage": args.stage}
    if not args.in_hand:
        opts["no_in_hand"] = True
    o, _ = env.reset(seed=args.seed + ep, options=opts)
    hand = None
    while True:
        with torch.no_grad():
            act = model.dist({k: torch.as_tensor(o[k])[None] for k in KEYS}).mean[0].numpy()
        o, r, te, tr, info = env.step(act)
        if hand is None:
            touch, _, _ = env._contacts()
            h = env._held_block(touch)
            if h is not None:
                p, _, _ = env._block_state(h)
                if p[2] - env.bsize[h][2] / 2 - env.table_dz > 0.03:
                    _, s, tilt = env._grasp_quality(h)
                    hand = (s, tilt)
        if te or tr:
            break
    st = info["episode_stats"]
    rows.append({"success": bool(st.success), "hang": st.hangs > 0, "grasped": st.grasps > 0, "loose": env.n_loose,
                 "s_mm": None if hand is None else hand[0] * 1000,
                 "tilt_deg": None if hand is None else float(np.rad2deg(hand[1])),
                 "err_mm": [x * 1000 for x in st.place_err_xy]})
S = [r["s_mm"] for r in rows if r["s_mm"] is not None]
T = [r["tilt_deg"] for r in rows if r["tilt_deg"] is not None]
by_loose = {k: float(np.mean([r["success"] for r in rows if r["loose"] == k])) for k in sorted({r["loose"] for r in rows})}
out = {"ckpt": args.ckpt, "stage": args.stage, "task": args.task, "rand": args.rand_cfg, "episodes": len(rows),
       "in_hand_starts": args.in_hand,
       "success": float(np.mean([r["success"] for r in rows])), "grasped": float(np.mean([r["grasped"] for r in rows])),
       "hang": float(np.mean([r["hang"] for r in rows])),
       "lifted_3cm": len(S), "offset_mm_median": float(np.median(S)) if S else None,
       "offset_le_10mm": float(np.mean(np.array(S) <= 10)) if S else None,
       "tilt_deg_median": float(np.median(T)) if T else None, "success_by_loose": by_loose,
       "place_err_mm_median": float(np.median([e for r in rows for e in r["err_mm"]])) if any(r["err_mm"] for r in rows) else None}
print(json.dumps(out), flush=True)
