"""Depth Anything call time alone vs while 22 env workers simulate + render on the same GPU."""
import sys, threading, time
import numpy as np
import torch
sys.path.insert(0, "/root/soarm101")
from stacking.env import StackingEnv
from stacking.da_obs import DAProcessor
from stacking.vecenv_shm import SharedVecEnv
KW = dict(stage=1, obs_mode="depth", rand="full", viewpoint="wide", n_views=2, wrist=True, da=True, full_lift_horizon=True, calib_noise=True)


def main():
    env = StackingEnv(seed=3, **KW)
    o, _ = env.reset(seed=3)
    B = {k: np.repeat(np.asarray(v)[None], 22, 0) for k, v in o.items()}
    dap = DAProcessor("cuda", px=196, wrist_px=364, trt=True)
    def bench(k=20):
        for _ in range(4): dap({kk: v.copy() for kk, v in B.items()})
        torch.cuda.synchronize(); t = time.time()
        for _ in range(k): dap({kk: v.copy() for kk, v in B.items()})
        torch.cuda.synchronize(); return (time.time() - t) / k * 1000
    print(f"alone: {bench():.1f} ms", flush=True)
    v = SharedVecEnv(22, KW, env.observation_space, seed=4, groups=1); v.reset()
    stop = [False]; n = [0]
    def sim():
        while not stop[0]:
            v.step(np.random.uniform(-1, 1, (22, 5)).astype(np.float32)); n[0] += 1
    th = threading.Thread(target=sim); th.start(); time.sleep(3)
    t0 = time.time(); n0 = n[0]
    print(f"with 22 envs rendering: {bench():.1f} ms  (sim {(n[0] - n0) / (time.time() - t0):.1f} steps/s meanwhile)", flush=True)
    stop[0] = True; th.join(); v.close()


if __name__ == "__main__":
    main()
