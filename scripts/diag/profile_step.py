"""Where does training time go? (1) one env in-process under cProfile; (2) pure env throughput of N worker
processes, no GPU work; (3) Depth Anything + policy on a group batch; (4) one PPO update.
   python scripts/diag/profile_step.py [N_list e.g. 22,44,64]"""
import cProfile, io, pstats, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent))
from stacking.env import StackingEnv  # noqa: E402

KW = dict(stage=1, obs_mode="depth", rand="full", channels="depth_mask", viewpoint="wide", n_views=2, wrist=True,
          da=True, full_lift_horizon=True, calib_noise=True)

def one_env():
    env = StackingEnv(seed=1, **KW); env.reset(seed=1)
    a = np.zeros(5, np.float32)
    for _ in range(5): env.step(a)
    pr = cProfile.Profile(); t = time.time(); pr.enable()
    n = 0
    for _ in range(60):
        _, _, te, tr, _ = env.step(np.random.uniform(-1, 1, 5).astype(np.float32)); n += 1
        if te or tr: env.reset()
    pr.disable(); dt = (time.time() - t) / n
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14); print(s.getvalue()[:3500])
    print(f"single env: {dt * 1000:.1f} ms/step")
    return env.observation_space

def throughput(space, ns):
    from stacking.vecenv_shm import SharedVecEnv
    for n in ns:
        v = SharedVecEnv(n, KW, space, seed=3, groups=1); v.reset()
        a = np.random.uniform(-1, 1, (n, 5)).astype(np.float32)
        for _ in range(3): v.step(a)
        t = time.time(); k = 20
        for _ in range(k): v.step(np.random.uniform(-1, 1, (n, 5)).astype(np.float32))
        dt = (time.time() - t) / k
        print(f"pure sim {n:3d} envs: {dt * 1000:6.0f} ms/step  -> {n / dt:6.0f} env-steps/s", flush=True)
        v.close()

def gpu(space, n):
    from stacking.da_obs import DAProcessor
    dev = torch.device("cuda")
    env = StackingEnv(seed=2, **KW); o, _ = env.reset(seed=2)
    obs = {k: np.repeat(np.asarray(v)[None], n, 0) for k, v in o.items()}
    for comp in (False, True):
        try:
            dap = DAProcessor(dev, px=196, S=env.observation_space["depth"].shape[-1], wrist_px=364, compile=comp)
            for _ in range(4): dap(obs)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(10): dap(obs)
            torch.cuda.synchronize(); print(f"DA batch {n} compile={comp}: {(time.time() - t) / 10 * 1000:.0f} ms "
                                            f"(peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
        except Exception as e:
            print("DA compile", comp, "failed:", repr(e)[:300])

if __name__ == "__main__":
    ns = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "22,44").split(",")]
    sp = one_env()
    if torch.cuda.is_available():
        gpu(sp, ns[0])
    throughput(sp, ns)
