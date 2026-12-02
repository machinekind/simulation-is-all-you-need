"""Prepare a state checkpoint trained WITHOUT loose blocks for a task_v2 / randomization_v2 env.

Rows of the priv vector for blocks that were never active in training (stage 1-2: rows 2-5) have a normaliser std
of ~0, so a loose block there turns into a +-10 clipped garbage input (DAgger loss ~9000 at the first iteration,
2026-11-29). Re-estimate mean/var of those dims from expert rollouts in the new env and zero their first-layer input
weights in actor and critic: the network behaves exactly as before (those inputs were 0 after normalisation) and
learns to use them in DAgger / PPO.

  .venv/bin/python scripts/diag/widen_norm.py runs/init/teacher_s2_dagger6.pt runs/init/teacher_s2_dagger6_v2norm.pt
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stacking.env import StackingEnv  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
task = sys.argv[3] if len(sys.argv) > 3 else "task_v2"
rcfg = sys.argv[4] if len(sys.argv) > 4 else "randomization_v2"
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["model"]
std = sd["norms.priv.var"].sqrt()
P = []
for stage in (1, 2):
    e = StackingEnv(stage=stage, obs_mode="state", rand="full", seed=3 + stage, servo="sysid", calib_noise=True,
                    calib_dz=0.004, ctrl_i=0.3, grip="binary", block_steps=250, expert=True, expert_grasp=True,
                    full_lift_horizon=True, task_cfg=task, rand_cfg=rcfg)
    for ep in range(30):
        o, _ = e.reset(seed=ep, options={"stage": stage, "reverse_prob": 0.3, "reverse_radius": 0.15})
        done = False
        while not done:
            P.append(o["priv"])
            o, r, te, tr, _ = e.step(o["expert"][:5])
            done = te or tr
P = np.array(P)
new_std = P.std(0)
dead = torch.where((std < 1e-3) & torch.as_tensor(new_std > 1e-3))[0]     # constant in training, varies now
n_off = sd["norms.proprio.mean"].numel() + sd["norms.goal.mean"].numel()
for d in dead.tolist():
    sd["norms.priv.mean"][d] = float(P[:, d].mean())
    sd["norms.priv.var"][d] = float(P[:, d].var())
    for k in ("actor.0.weight", "critic.0.weight"):
        sd[k][:, n_off + d] = 0.0
print(f"{len(P)} states; re-estimated + zeroed {len(dead)} priv dims:", dead.tolist(), flush=True)
torch.save(ck, dst)
