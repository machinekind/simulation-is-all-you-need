"""Which property of the REAL wrist frame stops the policy from closing? Render the simulated wrist view at a real
in-position pose (block centred, real table height), make it look like the real frame one property at a time
(white jaws, white table, pale block, soft light, blur/noise), run Depth Anything + the policy, print the gripper
output (close < 0). Kinect blanked. Saves the RGB tiles for inspection.

  .venv/bin/python scripts/diag/wrist_gap_search.py --ckpt <ckpt> [--trial ... --step 205]
"""
import argparse
import glob
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import CONFIG  # noqa: E402
from stacking.da_obs import DAProcessor  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.sim_appearance import WristCameraModel  # noqa: E402
from hw_eval import load_policy  # noqa: E402
from replay_trial import load_trial  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--trial", default="one_on_base/20261129_191214_trial000")
    ap.add_argument("--step", type=int, default=205)
    args = ap.parse_args()
    act = load_policy(args.ckpt)
    ca = torch.load(args.ckpt, map_location="cpu", weights_only=False)["args"]
    D = ROOT / "data/hw_eval/pilot" / args.trial
    f = sorted(glob.glob(str(D / "chunk_*.npz")))
    Q = np.concatenate([np.load(x)["q6"] for x in f]); W = np.concatenate([np.load(x)["wrist_rgb_small"] for x in f])
    R = load_trial(str(D)); i = args.step
    dz = float(yaml.safe_load((CONFIG / "hw_offsets.yaml").read_text())["table_dz_m"])
    e = StackingEnv(stage=2, obs_mode="depth", rand="none", wrist=True, da=True, viewpoint="wide", seed=0)
    e.reset(seed=0); e.eval_mode = True
    m, d = e.model, e.data
    m.geom_pos[e.ids.table_geom][2] -= dz
    m0 = {"rgba": m.geom_rgba.copy(), "ld": m.light_diffuse.copy(), "la": m.light_ambient.copy(),
          "cs": m.light_castshadow.copy(), "ha": m.vis.headlight.ambient.copy(), "hd": m.vis.headlight.diffuse.copy()}
    d.qpos[e.ids.qadr_arm] = Q[i]; mujoco.mj_forward(m, d)
    tcp = d.site_xpos[e.ids.tcp_site].copy(); R_ = d.site_xmat[e.ids.tcp_site].reshape(3, 3)
    gyaw = np.arctan2(R_[1, 0], R_[0, 0])
    for k, bid in enumerate(e.ids.blocks):
        a = m.jnt_qposadr[m.body_jntadr[bid]]
        if k == 0:
            d.qpos[a:a + 3] = [tcp[0], tcp[1], -dz + e.bsize[k][2] / 2]
            q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array([0, 0, 1.0]), gyaw + np.pi / 2); d.qpos[a + 3:a + 7] = q
        else:
            d.qpos[a:a + 3] = [0.6 + 0.1 * k, 0.6, 0.01]
    mujoco.mj_forward(m, d)
    robot = [g for g in range(m.ngeom) if m.geom_type[g] == 7 and m.geom_group[g] == 1 and "wrist_cam" not in (m.geom(g).name or "")]
    dap = DAProcessor(px=int(ca.get("da_px", 196)), S=96, wrist_px=ca.get("da_wrist_px"))

    def restore():
        m.geom_rgba[:] = m0["rgba"]; m.light_diffuse[:] = m0["ld"]; m.light_ambient[:] = m0["la"]
        m.light_castshadow[:] = m0["cs"]; m.vis.headlight.ambient[:] = m0["ha"]; m.vis.headlight.diffuse[:] = m0["hd"]

    def white_jaws(): [m.geom_rgba.__setitem__((g, slice(0, 3)), 0.93) for g in robot]
    def white_table(): m.geom_rgba[e.ids.table_geom][:3] = 0.95
    def pale_block():
        for g in e.ids.block_geoms: m.geom_rgba[g][:3] = [0.86, 0.72, 0.55]
    def soft_light():
        m.light_castshadow[:] = False; m.light_ambient[:] = 0.45; m.light_diffuse[:] = 0.45
        m.vis.headlight.ambient[:] = 0.5; m.vis.headlight.diffuse[:] = 0.4
    def blur():
        cam = WristCameraModel(np.random.default_rng(0), enabled=True)
        cam.blur, cam.noise, cam.gain, cam.gamma, cam.contrast, cam.jpeg = 3.0, 4.0, 1.0, 1.0, 0.8, 70
        cam.wb = np.array([1.08, 1.0, 0.92], np.float32)
        return cam

    def dim_noshadow():
        m.light_castshadow[:] = False; m.light_ambient[:] = 0.15; m.light_diffuse[:] = 0.35
        m.vis.headlight.ambient[:] = 0.25; m.vis.headlight.diffuse[:] = 0.25
    def dim_shadow():
        m.light_castshadow[:] = True; m.light_ambient[:] = 0.15; m.light_diffuse[:] = 0.35
        m.vis.headlight.ambient[:] = 0.25; m.vis.headlight.diffuse[:] = 0.25
    def grey_table(): m.geom_rgba[e.ids.table_geom][:3] = 0.75
    variants = [("dim, no shadow", [dim_noshadow]), ("dim, shadow", [dim_shadow]),
                ("dim no-shadow grey tbl", [dim_noshadow, grey_table]),
                ("dim shadow + blur", [dim_shadow, "blur"]), ("dim no-shadow + blur", [dim_noshadow, "blur"]),
                ("dim no-sh real colours+blur", [dim_noshadow, white_jaws, pale_block, grey_table, "blur"]),
                ("sim nominal", []), ("white jaws", [white_jaws]), ("white table", [white_table]),
                ("pale block", [pale_block]), ("soft light", [soft_light]), ("blur/noise/tint", ["blur"]),
                ("jaws+table+block", [white_jaws, white_table, pale_block]),
                ("ALL real-like", [white_jaws, white_table, pale_block, soft_light, "blur"])]
    base = {"proprio": R["proprio"][i], "goal": R["goal"][i], "cam": np.zeros(17, np.float32),
            "depth": np.zeros((2, 96, 96), np.float32)}
    tiles = []
    for name, ops in variants:
        restore()
        cam = None
        for op in ops:
            if op == "blur":
                cam = blur()
            else:
                op()
        mujoco.mj_forward(m, d)
        e.wrist_rgb_frames = []
        e.wrist_cam_rgb = cam
        rgb = e._wrist_rgb_obs()
        print(f"   mean brightness {rgb.mean():.0f}", end=" ")
        w = dap.single({"wrist_rgb": rgb})["wrist"]
        a = act({**base, "wrist": w})
        print(f"{name:20s} grip {a[4]:+5.2f} dz {a[2]:+5.2f} dy {a[1]:+5.2f}", flush=True)
        t = cv2.cvtColor(rgb.transpose(1, 2, 0), cv2.COLOR_RGB2BGR); cv2.putText(t, name, (4, 14), 0, 0.45, (0, 0, 255), 1)
        tiles.append(cv2.resize(t, (200, 200)))
    h, w_ = W[i].shape[:2]
    rsq = cv2.resize(W[i][:, (w_ - h) // 2:(w_ - h) // 2 + h], (int(act.wrist_rgb_px),) * 2, interpolation=cv2.INTER_CUBIC)
    wr = dap.single({"wrist_rgb": rsq.transpose(2, 0, 1).copy()})["wrist"]
    print(f"   mean brightness {rsq.mean():.0f}", end=" ")
    a = act({**base, "wrist": wr})
    print(f"{'REAL frame':20s} grip {a[4]:+5.2f} dz {a[2]:+5.2f} dy {a[1]:+5.2f}")
    t = cv2.cvtColor(rsq, cv2.COLOR_RGB2BGR); cv2.putText(t, "REAL", (4, 14), 0, 0.45, (0, 0, 255), 1)
    tiles.append(cv2.resize(t, (200, 200)))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
    cv2.imwrite(str(ROOT / "reports" / "wrist_gap_search.png"), np.vstack([np.hstack(tiles[k:k + 5]) for k in range(0, len(tiles), 5)]))


if __name__ == "__main__":
    main()
