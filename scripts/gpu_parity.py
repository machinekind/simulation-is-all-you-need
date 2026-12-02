"""Parity checks for the MuJoCo Warp port against the validated CPU env.

  .venv/bin/python scripts/gpu_parity.py --worlds 4
Checks: (1) per-world randomized scenes uploaded to the GPU batch render the same depth as their CPU
generator (camera, sizes, poses all per world); (2) open-loop physics replay drift CPU vs Warp.
On a Mac, Warp runs on the CPU (slow, correctness only); speed is measured on an NVIDIA GPU.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking.gpu.warp_batch import WarpBatch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    np.random.seed(0)
    t = time.time()
    wb = WarpBatch(args.worlds, pool=args.worlds, env_kwargs={"stage": 5})
    print(f"device {wb.device}; built in {time.time() - t:.1f}s")
    wb.reset_worlds(range(args.worlds), options={"n_pre": 2})
    depth = wb.render_depth().numpy()
    # 1) depth parity: generator k produced world k (pool == worlds, round robin)
    worst = 0.0
    for i, g in enumerate(wb.gens):
        cpu = g._render_depth()
        d = np.abs(depth[i] - cpu)
        worst = max(worst, float(np.mean(d > 0.005)))
        print(f"world {i}: depth px differing >5 mm {np.mean(d > 0.005):.2%}, max {d.max() * 1000:.2f} mm")
    # 2) physics replay: hold each world's reset ctrl, compare after N control steps
    for g in wb.gens:
        for _ in range(args.steps * g.n_sub):
            import mujoco
            mujoco.mj_step(g.model, g.data)
    t = time.time()
    wb.step(args.steps * wb.gens[0].n_sub)
    el = time.time() - t
    q = wb.qpos()
    drift = [float(np.abs(q[i] - g.data.qpos).max()) for i, g in enumerate(wb.gens)]
    print(f"physics drift after {args.steps} control steps (max |qpos| diff): {np.round(drift, 5)}")
    print(f"warp: {args.worlds * args.steps / el:.1f} control-steps/s total on {wb.device}")
    ok = worst < 0.001 and max(drift) < 1e-3
    print("PARITY", "OK" if ok else "CHECK")


if __name__ == "__main__":
    main()
