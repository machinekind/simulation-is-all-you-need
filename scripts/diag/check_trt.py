"""DAProcessor with TensorRT vs eager on real rendered observations (training box)."""
import sys
import numpy as np
import torch
sys.path.insert(0, "/root/soarm101")
from stacking.env import StackingEnv
from stacking.da_obs import DAProcessor
env = StackingEnv(seed=3, stage=1, obs_mode="depth", rand="full", viewpoint="wide", n_views=2, wrist=True, da=True,
                  full_lift_horizon=True, calib_noise=True)
obs = []
for i in range(22):
    o, _ = env.reset(seed=100 + i); obs.append(o)
B = {k: np.stack([o[k] for o in obs]) for k in obs[0]}
e = DAProcessor("cuda", px=196, wrist_px=364)
t = DAProcessor("cuda", px=196, wrist_px=364, trt=True)
ref = e({k: v.copy() for k, v in B.items()})
for i in range(4):
    out = t({k: v.copy() for k, v in B.items()})
for k in ("wrist", "depth", "depth_b"):
    d = np.abs(out[k] - ref[k])
    print(k, "nan", int(np.isnan(out[k]).sum()), "max diff", float(np.nanmax(d)), "mean diff", float(np.nanmean(d)),
          "ref std", float(ref[k].std()))
