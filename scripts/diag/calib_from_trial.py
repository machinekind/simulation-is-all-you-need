"""Kinect-to-robot extrinsic calibration from an existing hw_eval trial recording (no arm motion needed).

hw_eval recordings store the native-resolution depth ROI (config/workspace_crop.yaml) and the measured joints for
every policy step; the arm moves through many poses, which is what scripts/kinect_calibrate.py's render-and-compare
solver needs. The ROI is pasted back into an empty 512x424 frame (pixels outside it are 'invalid'), a spread of
frames is picked, and kinect_calibrate.calibrate() runs as usual (table plane -> global search -> refinement).
Blocks in the scene are outliers for the robust fit.

  .venv/bin/python scripts/diag/calib_from_trial.py data/hw_eval/pilot/one_on_base/<session> [--frames 16]
Writes config/rig_camera_extrinsics.yaml only on an OK verdict (else reports/camera_calibrated_SUSPECT.yaml), plus
reports/calibration_overlay.png.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import CONFIG  # noqa: E402
from stacking.camera import CameraModel, Intrinsics, look_at  # noqa: E402
from stacking.config import load  # noqa: E402
from kinect_calibrate import calibrate, residual_only, save_overlay  # noqa: E402


def trial_poses(d, roi, n, skip=None):
    files = sorted(glob.glob(str(Path(d) / "chunk_*.npz")))
    D = np.concatenate([np.load(f)["depth_roi_m"] for f in files])
    Q = np.concatenate([np.load(f)["q6"] for f in files])
    u0, v0, w, h = roi
    idx = np.linspace(0, len(D) - 1, n).round().astype(int)
    if skip is not None:                       # held-out frames: the ones between the chosen ones
        idx = np.clip(idx + (idx[1] - idx[0]) // 2, 0, len(D) - 1)
    out = []
    for i in idx:
        full = np.zeros((424, 512), np.float32)
        full[v0:v0 + h, u0:u0 + w] = D[i][:h, :w]
        out.append((Q[i].astype(float), full))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--rest", nargs="*", default=[],
                    help="full-frame captures (npz with depth_mm, q6), e.g. data/kinect/rest_scene/rest_*.npz: the "
                         "trial ROI alone shows too little of the arm")
    ap.add_argument("--out", default="rig_camera_extrinsics.yaml",
                    help="config file to write on an OK verdict (NOT camera_calibrated.yaml: that one changes the "
                         "policy's depth preprocessing; this one is read only by the obstacle keep-out)")
    args = ap.parse_args()
    crop = yaml.safe_load((CONFIG / "workspace_crop.yaml").read_text())
    roi = crop["native_roi"]
    cam_cfg = load("camera_nominal")
    i = cam_cfg["intrinsics"]
    intr = Intrinsics(i["fx"], i["fy"], i["cx"], i["cy"], 512, 424)
    poses = [(np.load(f)["q6"].astype(float), np.load(f)["depth_mm"].astype(np.float32) / 1000.0) for f in args.rest]
    poses += trial_poses(args.session, roi, args.frames)
    held = trial_poses(args.session, roi, args.frames, skip=True)
    ex = cam_cfg["extrinsics"]
    T0 = look_at(ex["position_m"], ex["look_at_m"])
    T, tz, st = calibrate(poses, intr, T0)
    med, p90 = residual_only(held, intr, T, tz)
    st["heldout_residual_median_m"], st["heldout_residual_p90_m"] = med, p90
    sid = Path(args.session).name
    out = dict(cam_cfg)
    out["version"] = "cam_calibrated_trial_" + sid
    out["extrinsics"] = {"status": "measured", "T_rc": T.tolist(), "source": f"hw_eval trial {sid}",
                         "table_z_m": float(tz), **{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                    for k, v in st.items()}}
    cam = CameraModel.from_config(out)
    out["roi"]["native_roi"] = list(cam.roi)
    save_overlay(poses, intr, T, tz, CONFIG.parent / "reports" / "calibration_overlay.png")
    ok = st["verdict"] == "OK"
    dest = CONFIG / args.out if ok else CONFIG.parent / "reports" / "camera_calibrated_SUSPECT.yaml"
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"camera position in robot frame {np.round(T[:3, 3], 3)} m; held-out residual median {med * 1000:.1f} mm")
    print(f"wrote {dest.relative_to(CONFIG.parent)}" + ("" if ok else "  (NOT installed: verdict SUSPECT)"))


if __name__ == "__main__":
    main()
