"""Widen a depth+wrist STUDENT checkpoint trained with 6 block slots (priv 84) to task_v3's 12 (priv 156).

Changed tensors: priv / goal normaliser stats (re-estimated from v3 expert rollouts where the old ones were ~0
or new), pf_idx / geo_idx buffers, actor.0 (the priv-fade block inputs: old slots keep their weights, new slots get
zero weights), geo.2 (aux geometry head outputs: old rows kept, new rows zero), critic.0 (proprio+goal+priv, as the
teachers). Everything image-related is untouched, so the student acts exactly as before at the start.

  .venv/bin/python scripts/diag/widen_student_v3.py runs/init/vast_s2student_4p79M.pt runs/init/vast_s2student_v3.pt
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stacking.env import StackingEnv  # noqa: E402
from stacking.ppo import priv_fade_index  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["model"]
ROW, EXTRA = 12, 12
P, G = [], []
for stage in (1, 2):
    e = StackingEnv(stage=stage, obs_mode="state", rand="full", seed=21 + stage, servo="sysid", calib_noise=True,
                    calib_dz=0.004, ctrl_i=0.3, grip="binary", block_steps=250, expert=True, expert_grasp=True,
                    full_lift_horizon=True, task_cfg="task_v3", rand_cfg="randomization_v3")
    for ep in range(30):
        o, _ = e.reset(seed=800 + ep)
        done = False
        while not done:
            P.append(o["priv"])
            G.append(o["goal"])
            o, r, te, tr, _ = e.step(o["expert"][:5])
            done = te or tr
P, G = np.array(P), np.array(G)
n_old, n_new = sd["norms.priv.mean"].numel(), P.shape[1]
rows_old = (n_old - EXTRA) // ROW
pmap = list(range(rows_old * ROW)) + list(range(n_new - EXTRA, n_new))          # old priv dim -> new
old_std = sd["norms.priv.var"].sqrt()
mean = torch.as_tensor(P.mean(0), dtype=torch.float32)
var = torch.as_tensor(np.maximum(P.var(0), 1e-4), dtype=torch.float32)
for k, j in enumerate(pmap):
    if old_std[k] > 1e-3:
        mean[j], var[j] = sd["norms.priv.mean"][k], sd["norms.priv.var"][k]
for d in torch.where(sd["norms.goal.var"] < 1e-4)[0].tolist():
    sd["norms.goal.mean"][d] = float(G[:, d].mean())
    sd["norms.goal.var"][d] = float(max(G[:, d].var(), 1e-4))

pf_old, pf_new = priv_fade_index(n_old).tolist(), priv_fade_index(n_new).tolist()
pf_map = [pf_new.index(pmap[i]) for i in pf_old]                                 # old pf position -> new position
n_pro, n_goal, n_cam = (sd[f"norms.{k}.mean"].numel() for k in ("proprio", "goal", "cam"))
head = n_pro + n_goal + n_cam + 256 + 256                                       # vec keys, depth latent, wrist latent
W = sd["actor.0.weight"]
extra_tail = W.shape[1] - head - (len(pf_old) + 1)                              # hist (if any) after pf
Wn = torch.zeros(W.shape[0], head + len(pf_new) + 1 + extra_tail, dtype=W.dtype)
Wn[:, :head] = W[:, :head]
for i, j in enumerate(pf_map):
    Wn[:, head + j] = W[:, head + i]
Wn[:, head + len(pf_new)] = W[:, head + len(pf_old)]                            # availability flag
if extra_tail:
    Wn[:, -extra_tail:] = W[:, -extra_tail:]
sd["actor.0.weight"] = Wn
if "geo.2.weight" in sd:
    G2, b2 = sd["geo.2.weight"], sd["geo.2.bias"]
    G2n = torch.zeros(len(pf_new), G2.shape[1], dtype=G2.dtype)
    b2n = torch.zeros(len(pf_new), dtype=b2.dtype)
    for i, j in enumerate(pf_map):
        G2n[j], b2n[j] = G2[i], b2[i]
    sd["geo.2.weight"], sd["geo.2.bias"] = G2n, b2n
C = sd["critic.0.weight"]
Cn = torch.zeros(C.shape[0], n_pro + n_goal + n_new, dtype=C.dtype)
Cn[:, :n_pro + n_goal] = C[:, :n_pro + n_goal]
for k, j in enumerate(pmap):
    if old_std[k] > 1e-3:
        Cn[:, n_pro + n_goal + j] = C[:, n_pro + n_goal + k]
sd["critic.0.weight"] = Cn
for b in ("pf_idx", "geo_idx"):
    if b in sd:
        sd[b] = torch.tensor(pf_new, dtype=torch.long)
sd["norms.priv.mean"], sd["norms.priv.var"] = mean, var
ck.setdefault("args", {}).update(task="task_v3", rand_cfg="randomization_v3")
torch.save(ck, dst)
print(f"{len(P)} states; priv {n_old}->{n_new}, pf {len(pf_old)}->{len(pf_new)}, actor in {W.shape[1]}->{Wn.shape[1]}")
