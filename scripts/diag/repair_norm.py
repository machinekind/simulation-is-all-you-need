"""Repair a state checkpoint whose priv normaliser was inflated by a garbage observation (rows 0-5: nearest block):
re-estimate those dims' mean/var from fresh rollouts and zero their first-layer input weights in actor and critic,
so the network behaves exactly as before (those inputs were ~0 after the broken normalisation) and can learn to use
them.   .venv/bin/python scripts/diag/repair_norm.py in.pt out.pt"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stacking.env import StackingEnv  # noqa: E402
from stacking.expert import ScriptedExpert  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["model"]
std = sd["norms.priv.var"].sqrt()
bad = torch.where(std > 5)[0]
print("inflated priv dims:", bad.tolist(), std[bad].numpy().round(0).tolist())
e = StackingEnv(stage=2, obs_mode="state", rand="full", seed=3, servo="sysid", calib_noise=True, ctrl_i=0.3,
                grip="binary", block_steps=250)
x = ScriptedExpert(e)
P = []
for ep in range(40):
    o, _ = e.reset(seed=ep, options={"stage": 2, "reverse_prob": 0.3, "reverse_radius": 0.15})
    x.reset()
    done = False
    while not done:
        P.append(o["priv"])
        o, r, te, tr, _ = e.step(x.act())
        done = te or tr
P = np.array(P)
n_off = sd["norms.proprio.mean"].numel() + sd["norms.goal.mean"].numel()
for d in bad.tolist():
    sd["norms.priv.mean"][d] = float(P[:, d].mean())
    sd["norms.priv.var"][d] = float(P[:, d].var())
    for k in ("actor.0.weight", "critic.0.weight"):
        sd[k][:, n_off + d] = 0.0
print("new std:", sd["norms.priv.var"][bad].sqrt().numpy().round(3).tolist(), "from", len(P), "states; zeroed input cols",
      [n_off + d for d in bad.tolist()])
torch.save(ck, dst)
