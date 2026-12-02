"""Same pose, same proprio/goal: policy response to the REAL wrist input vs a SIMULATED wrist view with the block
truly centred under the gripper at the real height (sim table lowered by the touch-off offset). Isolates the wrist
image path (camera + Depth Anything) as a cause of real-arm behaviour.

  .venv/bin/python scripts/diag/wrist_sim_vs_real.py <trial dir> --ckpt <ckpt> --steps 75 150 225
"""
import argparse
import glob
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import CONFIG  # noqa: E402
from stacking.da_obs import DAProcessor  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from hw_eval import load_policy  # noqa: E402
from replay_trial import load_trial  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[75, 150, 225])
    ap.add_argument("--save", default=None, help="png with real vs sim wrist inputs")
    args = ap.parse_args()
    act = load_policy(args.ckpt)
    ca = torch.load(args.ckpt, map_location="cpu", weights_only=False)["args"]
    R = load_trial(args.trial)
    f = sorted(glob.glob(str(Path(args.trial) / "chunk_*.npz")))
    Q = np.concatenate([np.load(x)["q6"] for x in f])
    dz = float(yaml.safe_load((CONFIG / "hw_offsets.yaml").read_text())["table_dz_m"])
    e = StackingEnv(stage=2, obs_mode="depth", rand="none", wrist=True, da=True, viewpoint="wide", seed=0)
    e.reset(seed=0)
    e.eval_mode = True
    m, d = e.model, e.data
    m.geom_pos[e.ids.table_geom][2] -= dz                  # real table: dz lower in the URDF frame (touch-off)
    dap = DAProcessor(px=int(ca.get("da_px", 196)), S=96, wrist_px=ca.get("da_wrist_px"))
    tiles = []
    for i in args.steps:
        d.qpos[e.ids.qadr_arm] = Q[i]
        mujoco.mj_forward(m, d)
        tcp = d.site_xpos[e.ids.tcp_site].copy()
        R_ = d.site_xmat[e.ids.tcp_site].reshape(3, 3)
        gyaw = np.arctan2(R_[1, 0], R_[0, 0])
        for k, bid in enumerate(e.ids.blocks):
            a = m.jnt_qposadr[m.body_jntadr[bid]]
            h = e.bsize[k][2] / 2
            if k == 0:
                d.qpos[a:a + 3] = [tcp[0], tcp[1], -dz + h]
                q = np.zeros(4)
                mujoco.mju_axisAngle2Quat(q, np.array([0, 0, 1.0]), gyaw + np.pi / 2)
                d.qpos[a + 3:a + 7] = q
            else:
                d.qpos[a:a + 3] = [0.6 + 0.1 * k, 0.6, h]
        mujoco.mj_forward(m, d)
        e.wrist_rgb_frames = []
        rgb = e._wrist_rgb_obs()
        sim_w = dap.single({"wrist_rgb": rgb})["wrist"]
        base = {"proprio": R["proprio"][i], "goal": R["goal"][i], "cam": np.zeros(17, np.float32),
                "depth": np.zeros((2, 96, 96), np.float32)}               # Kinect blanked: wrist path only
        for name, w in (("REAL wrist", R["wrist_obs"][i]), ("SIM wrist (block centred)", sim_w)):
            o = {**base, "wrist": w}
            dg = act.diag(o)
            print(f"step {i} {name:26s} action {np.round(act(o)[:4], 2)} grip {act(o)[4]:5.2f} | wrist head block "
                  f"(gripper frame) {np.round(dg['wrist_block_m'] * 100, 1)} cm")
        tiles.append(np.hstack([R["wrist_obs"][i][0], sim_w[0]]))
    if args.save:
        import cv2
        img = np.vstack(tiles)
        cv2.imwrite(args.save, cv2.resize(((img + 2.5) / 5 * 255).clip(0, 255).astype(np.uint8), None, fx=3, fy=3,
                                          interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
