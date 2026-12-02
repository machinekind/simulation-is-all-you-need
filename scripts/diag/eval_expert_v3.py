"""Scripted expert on task_v3 / randomization_v3: success, tower touches, pushed loose blocks, collapses, by stage."""
import sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stacking.env import StackingEnv  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
for stage in (1, 2):
    e = StackingEnv(stage=stage, obs_mode="state", rand="full", calib_noise=True, servo="sysid", ctrl_i=0.3, grip="binary",
                    block_steps=250, expert=True, expert_grasp=True, calib_dz=0.004, full_lift_horizon=True,
                    task_cfg="task_v3", rand_cfg="randomization_v3", seed=0)
    rows = []
    for ep in range(n):
        o, _ = e.reset(seed=9000 + ep)
        pre, piles = e.n_pre, e._n_pile_blocks
        done = False
        while not done:
            o, r, t, tr, info = e.step(o["expert"][:5])
            done = t or tr
        st = info["episode_stats"]
        rows.append((pre, piles > 0, st.success, st.tower_touch > 0, st.other_moved, st.collapse))
    R = np.array(rows, dtype=float)
    print(f"stage {stage}: success {R[:,2].mean():.0%}  with piles {R[R[:,1]==1,2].mean():.0%} (n={int(R[:,1].sum())})  "
          f"episodes touching tower {R[:,3].mean():.0%}  pushed blocks/ep {R[:,4].mean():.2f}  collapses {int(R[:,5].sum())}")
    by = collections.defaultdict(list)
    for r_ in rows:
        by[int(r_[0])].append(r_[2])
    print("   by tower height:", {k: f"{int(sum(v))}/{len(v)}" for k, v in sorted(by.items())}, flush=True)
