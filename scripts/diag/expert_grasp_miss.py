"""Why does the scripted expert miss table grasps? Rolls the expert on stage-1 table starts and, per episode, records
the first moment the target block is disturbed BEFORE a grasp (moved > 3 mm or tilted > 8 deg) with the TCP / yaw
error and phase at that step, plus the episode outcome.

  .venv/bin/python scripts/diag/expert_grasp_miss.py [n_eps] [task] [rand_cfg]
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stacking.control import wrap_pi2  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402

n_eps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
task = sys.argv[2] if len(sys.argv) > 2 else "task_v2"
rcfg = sys.argv[3] if len(sys.argv) > 3 else "randomization_v2"
e = StackingEnv(stage=1, obs_mode="state", rand="full", calib_noise=True, servo="sysid", ctrl_i=0.3, grip="binary",
                block_steps=250, expert=True, expert_grasp=True, calib_dz=0.004, full_lift_horizon=True,
                task_cfg=task, rand_cfg=rcfg, seed=0)
rows = []
for ep in range(n_eps):
    o, _ = e.reset(seed=1000 + ep)
    p0 = {i: e._block_state(i)[0].copy() for i in e.free_idx}
    first = None
    done = False
    while not done:
        a = o["expert"][:5]
        tcp = e.data.site_xpos[e.ids.tcp_site].copy()
        _, yaw_t, _ = e.kin_true.tcp_pose(e.data.qpos[e.ids.qadr_arm[:5]])
        touch, _, _ = e._contacts()
        held = e._held_block(touch)
        if first is None and held is None:
            for i in e.free_idx:
                p, y, tilt = e._block_state(i)
                if np.linalg.norm(p - p0[i]) > 0.003 or tilt > np.deg2rad(8):
                    gap = float(np.interp(e.data.qpos[e.ids.qadr_arm[5]], *e._grip_table))
                    pads = [bool(touch[i, 0]), bool(touch[i, 1])]
                    first = dict(step=e.steps, phase=e.expert.phase, block=i,
                                 exy_mm=round(float(np.linalg.norm(p0[i][:2] - tcp[:2])) * 1000, 1),
                                 dz_mm=round(float(tcp[2] - p0[i][2]) * 1000, 1),
                                 dyaw_deg=round(float(np.rad2deg(abs(wrap_pi2(e._block_state(i)[1] - yaw_t)))), 1),
                                 gap_mm=round(gap * 1000, 1), pads=pads, grip_frac=round(float(e.ctrl.grip_frac), 2),
                                 tilt_deg=round(float(np.rad2deg(tilt)), 1))
                    break
        o, r, t, tr, info = e.step(a)
        done = t or tr
    st = info["episode_stats"]
    rows.append(dict(ep=ep, success=bool(st.success), grasps=st.grasps, first=first))
succ = np.mean([r["success"] for r in rows])
print(f"expert stage-1 success {succ:.0%} of {n_eps} ({task}, {rcfg})")
fails = [r for r in rows if not r["success"]]
print("failures with a pre-grasp disturbance:", sum(r["first"] is not None for r in fails), "/", len(fails))
print("phase at first disturbance (fails):", Counter(r["first"]["phase"] for r in fails if r["first"]))
print("phase at first disturbance (successes):", Counter(r["first"]["phase"] for r in rows if r["success"] and r["first"]))
for r in fails:
    print(r)
