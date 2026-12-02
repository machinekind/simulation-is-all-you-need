"""Noise-free stage-2 state-teacher eval, split by episode type: floor (empty stack spot, block goes on the table)
vs base (one base block). Starts as configured by the env (in hand for floor; 20 % in hand for base).

  .venv/bin/python scripts/diag/eval_floor_place.py runs/teacher_s2_floor2/latest.pt [n_eps_per_type]
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stacking.env import StackingEnv  # noqa: E402
from stacking.ppo import ActorCritic  # noqa: E402
from stacking.vecenv import SubprocVecEnv  # noqa: E402

KEYS = ["proprio", "goal", "priv"]
def main():
    ck_path = sys.argv[1]
    n_eps = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)

    for kind, prob in (("floor (in hand)", 1.0), ("base (20% in hand)", 0.0)):
        kw = dict(stage=2, obs_mode="state", rand="full", calib_noise=True, servo="sysid", ctrl_i=0.3, grip="binary",
                  block_steps=250, calib_dz=0.004, full_lift_horizon=True, floor_place_prob=prob)
        probe = StackingEnv(**kw, seed=0)
        model = ActorCritic(probe.observation_space, 5, "state")
        model.load_state_dict(ck["model"], strict=False)
        model.eval()
        del probe
        venv = SubprocVecEnv(16, kw, seed=123)
        obs = venv.reset()
        res = []
        while len(res) < n_eps:
            with torch.no_grad():
                mu = model.dist({k: torch.as_tensor(obs[k]) for k in KEYS}).mean.numpy()
            obs, r, outs = venv.step(np.clip(mu, -1, 1))
            for o in outs:
                if o and "episode" in o:
                    res.append(o["episode"])
        venv.close()
        res = res[:n_eps]
        al = np.mean([e["aligned"] > 0 for e in res])
        errs = [x for e in res for x in e["place_err_xy"]]
        print(f"{kind:18s}: aligned {al:.0%} of {len(res)}, placed {np.mean([e['placed'] > 0 for e in res]):.0%}, "
              f"median xy err {np.median(errs) * 1000 if errs else float('nan'):.1f} mm", flush=True)


if __name__ == "__main__":
    main()
