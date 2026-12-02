"""Render task_v3 scenes with the scripted expert: per episode a strip of frames (start, mid, end) with a caption.
Writes reports/v3_stage1.jpg and reports/v3_stage2.jpg (and an mp4 per stage).

  .venv/bin/python scripts/diag/render_v3.py [n_eps_per_stage]
"""
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stacking.env import StackingEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
OUT = Path(__file__).resolve().parent.parent.parent / "reports"


def cam_views():
    a = mujoco.MjvCamera()
    a.lookat[:] = [0.17, 0.0, 0.03]
    a.distance, a.azimuth, a.elevation = 0.5, 200, -40
    return a


for stage in (1, 2):
    e = StackingEnv(stage=stage, obs_mode="state", rand="full", calib_noise=True, servo="sysid", ctrl_i=0.3,
                    grip="binary", block_steps=250, expert=True, expert_grasp=True, calib_dz=0.004,
                    full_lift_horizon=True, task_cfg="task_v3", rand_cfg="randomization_v3", seed=0)
    r = mujoco.Renderer(e.model, 300, 400)
    cam = cam_views()
    rows, video = [], []
    ep, seed = 0, 7000 + 100 * stage
    while ep < N:
        opts = {"n_pre": [0, 3, 4, 5][ep % 4]} if stage == 2 else {"n_pre": [0, 2, 1, 3][ep % 4]}
        o, _ = e.reset(seed=seed, options=opts)
        seed += 1
        if stage == 1 and e._n_pile_blocks == 0 and ep < N - 1:   # stage 1: show piles
            continue
        frames, done = [], False
        while not done:
            o, rew, t, tr, info = e.step(o["expert"][:5])
            done = t or tr
            r.update_scene(e.data, cam)
            frames.append(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        st = info["episode_stats"]
        cap = (f"s{stage} tower {e.n_pre} loose {e.n_loose} pile blk {e._n_pile_blocks} | "
               f"{'SUCCESS' if st.success else 'fail'} touch {st.tower_touch} moved {st.other_moved} "
               f"collapse {int(st.collapse)}")
        pick = [frames[0], frames[len(frames) // 3], frames[2 * len(frames) // 3], frames[-1]]
        strip = np.hstack(pick)
        cv2.rectangle(strip, (0, 0), (strip.shape[1], 24), (255, 255, 255), -1)
        cv2.putText(strip, cap, (6, 17), 0, 0.5, (0, 0, 160) if st.success else (0, 0, 255), 1)
        rows.append(strip)
        video += frames[::2]
        print(cap, flush=True)
        ep += 1
    cv2.imwrite(str(OUT / f"v3_stage{stage}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    vw = cv2.VideoWriter(str(OUT / f"v3_stage{stage}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (400, 300))
    for f in video:
        vw.write(f)
    vw.release()
