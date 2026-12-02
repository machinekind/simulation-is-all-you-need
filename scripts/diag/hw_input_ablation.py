"""Which real input drives a wrong action? Takes the newest hardware probe (robot at the start pose), swaps each
policy input with its counterpart from simulated start states, and reports how the action changes.
   .venv/bin/python scripts/diag/hw_input_ablation.py runs/vast_da3/hw_trial.pt"""
import sys, glob, numpy as np
sys.path.insert(0, "scripts"); ck = sys.argv[1]; sys.argv = ["x"]
from hw_eval import load_policy
from stacking.env import StackingEnv
from stacking.da_obs import DAProcessor
act = load_policy(ck)
R = dict(np.load(sorted(glob.glob("data/hw_eval/pilot/probe/*/probe.npz"))[-1]))
KEYS = ("proprio", "goal", "depth", "cam", "wrist")
real = {k: R[k][0] for k in KEYS}
dap = DAProcessor(px=act.da_px)
e = StackingEnv(stage=1, obs_mode="depth", rand="full", viewpoint="wide", n_views=1, wrist=True, da=True, full_lift_horizon=True, seed=0)
sims = []
for s in range(16):
    o, _ = e.reset(seed=4400000 + s, options={"stage": 1, "vp_scale": 1.0, "no_in_hand": True})
    p = dap.single({k: o[k] for k in KEYS + ("kinect_rgb", "wrist_rgb")})
    sims.append({k: p[k] for k in KEYS})
np.set_printoptions(precision=2, suppress=True)
names = ["dx", "dy", "dz", "dyaw", "grip"]
print("action order", names, "(grip < 0 = close)")
print(f"{'real inputs':28s}", act(real))
print(f"{'sim start states (mean)':28s}", np.mean([act(s) for s in sims], 0))
for k in KEYS:
    a = np.mean([act({**real, k: s[k]}) for s in sims], 0)
    print(f"{'real, but sim ' + k:28s}", a)
for k in KEYS:
    a = np.mean([act({**s, k: real[k]}) for s in sims], 0)
    print(f"{'sim, but REAL ' + k:28s}", a)
# proprio detail
ps = np.stack([s["proprio"] for s in sims]); pr = real["proprio"]
z = (pr - ps.mean(0)) / (ps.std(0) + 1e-6)
print("proprio dims with |z| > 3:", {int(i): (round(float(pr[i]), 3), round(float(ps[:, i].mean()), 3)) for i in np.where(np.abs(z) > 3)[0]})
print("goal real", real["goal"], "sim", sims[0]["goal"])
print("cam real", real["cam"][-1], "(age)", "pose part zero:", bool(np.allclose(real["cam"][:16], 0)))
