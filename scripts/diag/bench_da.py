"""Depth Anything cost breakdown on one training group (N envs): wrist pass, Kinect pass (all views), fill, normalize,
host transfers; eager vs torch.compile vs CUDA graphs.   python scripts/diag/bench_da.py [N] [views]"""
import sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent))
from stacking.env import StackingEnv  # noqa: E402
from stacking.da_obs import DAProcessor  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 22
V = int(sys.argv[2]) if len(sys.argv) > 2 else 2
env = StackingEnv(seed=2, stage=1, obs_mode="depth", rand="full", viewpoint="wide", n_views=V, wrist=True, da=True,
                  full_lift_horizon=True, calib_noise=True)
o, _ = env.reset(seed=2)
OBS = {k: np.repeat(np.asarray(v)[None], N, 0) for k, v in o.items()}
dev = "cuda"

def T(f, k=10):
    for _ in range(3): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(k): f()
    torch.cuda.synchronize(); return (time.time() - t) / k * 1000

for comp in (False, True):
    dap = DAProcessor(dev, px=196, S=env.observation_space["depth"].shape[-1], wrist_px=364, compile=comp)
    wr = OBS["wrist_rgb"]; kr = np.concatenate([OBS[k] for k in OBS if k.startswith("kinect_rgb")])
    r = {}
    r["full call"] = T(lambda: dap({k: v.copy() for k, v in OBS.items()}))
    r[f"wrist net {N}x364"] = T(lambda: dap.rel_inv(wr, px=364))
    r[f"kinect net {len(kr)}x196"] = T(lambda: dap.rel_inv(kr))
    rel = dap.rel_inv(kr); d = torch.as_tensor(OBS["depth"], device=dev).float()
    r["fill (1 view)"] = T(lambda: dap.fill(d, rel[:N]))
    rw = dap.rel_inv(wr, px=364)
    r["normalize"] = T(lambda: dap.normalize(rw))
    if not comp:
        ref = rw.clone()
    else:
        print("  compiled vs eager wrist max abs diff", float((rw - ref).abs().max()), "rel scale", float(ref.abs().max()))
    print(f"compile={comp}: " + ", ".join(f"{k} {v:.1f} ms" for k, v in r.items()), flush=True)
    print(f"  peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
