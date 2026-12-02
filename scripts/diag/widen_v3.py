"""Prepare a state teacher trained with 6 block slots (priv 84 = 6 x 12 + 12) for task_v3 (12 blocks, priv 156).

Old block rows keep their weights; the 6 new rows and every input that was constant in the old training (normaliser
std ~0: unused rows, the goal's tower level / height) get normaliser stats re-estimated from v3 expert rollouts and
ZERO first-layer weights, so the network starts out acting exactly as before and learns the new inputs in DAgger.

  .venv/bin/python scripts/diag/widen_v3.py runs/init/teacher_s2_floor3.pt runs/init/teacher_s2_floor3_v3.pt
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stacking.env import StackingEnv  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["model"]
ROW, EXTRA = 12, 12
P, G = [], []
for stage in (1, 2):
    e = StackingEnv(stage=stage, obs_mode="state", rand="full", seed=11 + stage, servo="sysid", calib_noise=True,
                    calib_dz=0.004, ctrl_i=0.3, grip="binary", block_steps=250, expert=True, expert_grasp=True,
                    full_lift_horizon=True, task_cfg="task_v3", rand_cfg="randomization_v3")
    for ep in range(40):
        o, _ = e.reset(seed=500 + ep)
        done = False
        while not done:
            P.append(o["priv"])
            G.append(o["goal"])
            o, r, te, tr, _ = e.step(o["expert"][:5])
            done = te or tr
P, G = np.array(P), np.array(G)
n_new = P.shape[1]
n_old = sd["norms.priv.mean"].numel()
rows_old = (n_old - EXTRA) // ROW
idx = list(range(rows_old * ROW)) + list(range(n_new - EXTRA, n_new))   # old dim k -> new dim idx[k]
n_pro, n_goal = sd["norms.proprio.mean"].numel(), sd["norms.goal.mean"].numel()
old_std = sd["norms.priv.var"].sqrt()

mean = torch.as_tensor(P.mean(0), dtype=torch.float32)
var = torch.as_tensor(np.maximum(P.var(0), 1e-4), dtype=torch.float32)
keep = torch.zeros(n_new, dtype=torch.bool)
for k, j in enumerate(idx):
    if old_std[k] > 1e-3:                      # an input the old network really used: keep its scaling
        mean[j], var[j] = sd["norms.priv.mean"][k], sd["norms.priv.var"][k]
        keep[j] = True
gvar = sd["norms.goal.var"]
g_dead = torch.where(gvar < 1e-4)[0]
for d in g_dead.tolist():
    sd["norms.goal.mean"][d] = float(G[:, d].mean())
    sd["norms.goal.var"][d] = float(max(G[:, d].var(), 1e-4))

for name in ("actor.0.weight", "critic.0.weight"):
    W = sd[name]
    Wn = torch.zeros(W.shape[0], n_pro + n_goal + n_new, dtype=W.dtype)
    Wn[:, :n_pro + n_goal] = W[:, :n_pro + n_goal]
    for k, j in enumerate(idx):
        if keep[j]:
            Wn[:, n_pro + n_goal + j] = W[:, n_pro + n_goal + k]
    Wn[:, n_pro + g_dead] = 0.0
    sd[name] = Wn
sd["norms.priv.mean"], sd["norms.priv.var"] = mean, var
ck.setdefault("args", {}).update(task="task_v3", rand_cfg="randomization_v3")
torch.save(ck, dst)
print(f"{len(P)} states; priv {n_old} -> {n_new} (kept {int(keep.sum())} used dims, "
      f"{n_new - int(keep.sum())} zero-weight); goal dims re-estimated + zeroed: {g_dead.tolist()}")
