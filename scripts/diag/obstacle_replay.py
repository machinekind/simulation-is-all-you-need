"""Offline check of the Kinect obstacle keep-out on a recorded hw_eval trial (no hardware).

Builds the ObstacleMap exactly as HardwareRobot does at session start (stacking/obstacles.py) but from the trial's
FIRST recorded depth frame (the ROI crop pasted into an empty 512x424 frame; pixels outside the crop are invalid, so
the map only knows what the crop sees), then replays the measured joints and the commanded goals and reports the
arm-obstacle clearance per step, the step where the margin would have stopped the trial, and the self-collision
clearance (SelfCollision).

  .venv/bin/python scripts/diag/obstacle_replay.py data/hw_eval/pilot/one_on_base/20261129_154624_trial000 \
      [--calib config/rig_camera_extrinsics.yaml] [--refine] [--map-depth full_frame.npz]
--refine re-solves the camera pose on this trial's own frames (arm ICP + render-and-compare from the rig
calibration as the start; needs OpenGL): use it when the table/robot was moved relative to the Kinect since the
rig calibration (e.g. before 2026-11-29 16:00 the table stood ~10 cm closer to the wall).
Writes reports/obstacles/<trial>_clearance.png (+ _overlay.png with --refine).
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stacking import CONFIG  # noqa: E402
from stacking.camera import Intrinsics  # noqa: E402
from stacking.obstacles import ArmModel, ObstacleMap, SelfCollision  # noqa: E402

W, H = 512, 424


def load_trial(d):
    files = sorted(glob.glob(str(Path(d) / "chunk_*.npz")))
    out = {}
    for k in ("depth_roi_m", "q6", "q_goal", "tcp"):
        out[k] = np.concatenate([np.load(f)[k] for f in files])
    return out


def full_frame(roi_depth, roi):
    u0, v0, w, h = roi
    f = np.zeros((H, W), np.float32)
    f[v0:v0 + h, u0:u0 + w] = roi_depth[:h, :w]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("--calib", default=str(CONFIG / "rig_camera_extrinsics.yaml"))
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--frames", type=int, default=16, help="--refine: trial frames used")
    ap.add_argument("--map-frame", type=int, default=0, help="trial step whose depth builds the map")
    ap.add_argument("--map-depth", help="npz with a full-frame depth_mm + q6 to build the map from instead")
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--no-carve", action="store_true")
    args = ap.parse_args()
    cal = yaml.safe_load(Path(args.calib).read_text())
    ex, it = cal["extrinsics"], cal["intrinsics"]
    mirror = bool(ex.get("mirror_x", False))
    T = np.array(ex["T_rc"])
    tz = float(ex.get("table_z_m", 0.0))
    roi = yaml.safe_load((CONFIG / "workspace_crop.yaml").read_text())["native_roi"]
    tr = load_trial(args.trial)
    name = Path(args.trial).name
    outdir = CONFIG.parent / "reports" / "obstacles"
    outdir.mkdir(parents=True, exist_ok=True)
    frames = [full_frame(d, roi) for d in tr["depth_roi_m"]]

    if args.refine:
        import kinect_calibrate as kc
        cx = (W - 1) - it["cx"] if mirror else it["cx"]
        intr = Intrinsics(it["fx"], it["fy"], cx, it["cy"], W, H)
        idx = np.linspace(0, len(frames) - 1, args.frames).round().astype(int)
        poses = [(tr["q6"][i].astype(float), frames[i][:, ::-1].copy() if mirror else frames[i]) for i in idx]
        from calib_rig import icp6, table_from_crop, topdown_search
        T1, _, _ = table_from_crop(poses, intr, roi, mirror)
        T2, _ = topdown_search(poses, intr, T1)
        T3, icp_med, icp_n = icp6(poses, intr, T2)
        T3, tz3, st = kc.solve(poses, intr, T3, tz, outer=10, verbose=False, tz_sigma=1.0)
        f0, f3 = icp_med, st["residual_median_m"]
        print(f"refine on trial frames: ICP median {icp_med * 1000:.2f} mm ({icp_n} pts); render residual "
              f"{st['residual_median_m'] * 1000:.2f} mm; camera moved {np.round((T3[:3, 3] - T[:3, 3]) * 100, 1)} cm "
              f"(robot frame); table z {tz3 * 100:+.1f} cm")
        kc.save_overlay(poses, intr, T3, tz3, outdir / f"{name}_overlay.png", n=4)
        T, tz = T3, tz3
        cal2 = {"version": f"trial_{name}", "intrinsics": it,
                "extrinsics": {"mirror_x": mirror, "T_rc": T.tolist(), "table_z_m": float(tz),
                               "icp_median_m": float(icp_med), "source": f"obstacle_replay --refine on {name}"}}
        (outdir / f"{name}_T_rc.yaml").write_text(yaml.safe_dump(cal2, sort_keys=False))

    arm = ArmModel()
    if args.map_depth:
        z = np.load(args.map_depth, allow_pickle=True)
        depth0, q0 = z["depth_mm"].astype(np.float32) / 1000.0, z["q6"].astype(float)
    else:
        depth0, q0 = frames[args.map_frame], tr["q6"][args.map_frame].astype(float)
    m = ObstacleMap.from_depth(depth0, T, q0, tz, it["fx"], it["fy"], it["cx"], it["cy"], arm=arm, mirror_x=mirror)
    sc = SelfCollision(arm)
    cm, cg, pts, carved = [], [], [], 0
    for k in range(len(frames)):                   # as HardwareRobot: carve with this step's frame, then check
        if not args.no_carve:
            carved += m.carve(frames[k])
        c_, p_ = m.clearance(tr["q6"][k])
        cm.append(c_)
        pts.append(p_)
        cg.append(m.clearance(tr["q_goal"][k])[0])
    cm, cg, pts = np.array(cm), np.array(cg), np.array(pts)
    print(f"carving removed {carved} voxels over the trial")
    cs = np.array([sc.clearance(q)[0] for q in tr["q6"]])
    occ = m.obstacle_points()
    print(f"map: {int(m.occ.sum())} occupied voxels; obstacle y range {occ[:, 1].min() * 100:.1f}..{occ[:, 1].max() * 100:.1f} cm"
          if len(occ) else "map: EMPTY")
    stop = np.flatnonzero(np.minimum(cm, cg) < args.margin)
    print(f"arm-obstacle clearance: min {cm.min() * 100:.1f} cm at step {int(np.argmin(cm))} "
          f"(arm point {np.round(pts[int(np.argmin(cm))] * 100, 1)} cm); first step under the {args.margin * 100:.0f} cm "
          f"margin: {int(stop[0]) if len(stop) else 'none'}")
    for k in range(0, len(cm), 25):
        print(f"  step {k:3d}: TCP {np.round(tr['tcp'][k] * 100, 1)} cm  clearance {cm[k] * 100:5.1f} cm  "
              f"goal {cg[k] * 100:5.1f} cm  self {cs[k] * 1000:6.0f} mm")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(np.minimum(cm, 0.3) * 100, label="measured joints")
    ax[0].plot(np.minimum(cg, 0.3) * 100, label="commanded goal", alpha=.7)
    ax[0].axhline(args.margin * 100, color="r", ls="--", label="margin")
    ax[0].set_xlabel("step")
    ax[0].set_ylabel("arm-obstacle clearance (cm, capped 30)")
    ax[0].legend()
    ax[0].set_title(name)
    sel = (occ[:, 2] > tz + 0.03) & (occ[:, 2] < tz + 0.30) if len(occ) else []
    if len(occ):
        ax[1].scatter(occ[sel, 0] * 100, occ[sel, 1] * 100, s=2, c="grey", label="obstacle voxels (3-30 cm high)")
    ax[1].plot(tr["tcp"][:, 0] * 100, tr["tcp"][:, 1] * 100, "b-", lw=1, label="TCP")
    ax[1].scatter(pts[:, 0] * 100, pts[:, 1] * 100, s=3, c=np.minimum(cm, 0.1), cmap="autumn", label="closest arm point")
    ax[1].set_xlabel("x (cm)")
    ax[1].set_ylabel("y (cm)")
    ax[1].axis("equal")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(outdir / f"{name}_clearance.png", dpi=90)
    print("wrote", (outdir / f"{name}_clearance.png").relative_to(CONFIG.parent))


if __name__ == "__main__":
    main()
