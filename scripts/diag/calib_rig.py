"""Rig (Kinect -> robot) calibration for the obstacle keep-out, robust to this rig's scene. No arm motion.

Why the plain `kinect_calibrate.py solve` failed here (2026-11-29, <3 % arm inliers):
  * libfreenect2 delivers LEFT-RIGHT MIRRORED images. With the wall (-y) on the image's right while the camera looks
    back at the robot from +x, only a mirrored image is consistent (checked on the 15:46 trial: TCP y -> -17 cm moved
    the gripper toward the image's right). A mirrored cloud has the wrong handedness: no rigid pose fits it.
  * table_stage() takes the largest plane with an image-up normal -- on this rig that is the WALL on the right, not
    the small table, so camera height / tilt started wrong.
  * the global search tried every heading and picked a camera behind the robot (look-alike local optimum).
  * kinect_calibrate's "arm" mask was every rendered geom except the table: the floor, in view here, counted as arm
    (fixed there: Renderer.is_robot).
Here: un-mirror (flip columns, cx -> w-1-cx); table plane inside the workspace crop's lower half
(config/workspace_crop.yaml) fixes camera tilt + height; heading and table-plane position by FFT cross-correlation
of top-down occupancy of the MOVING arm (pixels in front of the per-pixel farthest depth over the poses) against the
CAD arm at the measured joints (all headings, no prior needed); 6-DoF trimmed ICP; render-and-compare
(kinect_calibrate.solve) with the table height free (the real table is ~1-2 cm below the CAD base, as the hw_offsets
touch-off found).
Verdict: ICP and render residual < 4 mm, silhouette support > 0.75 (model arm pixels where the real depth also shows
something), wall plane vertical within 5 deg. NOT "arm pixels within 5 mm": the Kinect reads the translucent printed
arm ~2-3 cm too far and much of it is invalid (0.42-0.6 m from the camera, at the 0.5 m near limit), so per-pixel arm
depth cannot validate the pose on this rig. Expect obstacle positions good to ~1-2 cm (wall: y -27.5 cm plane fit).

  .venv/bin/python scripts/diag/calib_rig.py [--session data/kinect/calibration/<id>] [--write]
Needs OpenGL (run outside a GPU-blocking sandbox). ~2 min. Writes reports/rig_calibration_overlay.png always and
config/rig_camera_extrinsics.yaml only with --write and an OK verdict (else reports/rig_camera_extrinsics_SUSPECT.yaml
or _candidate.yaml). Re-run whenever the Kinect or the table/robot is moved (2026-11-29: both moved after 16:00).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import CONFIG  # noqa: E402
from stacking.camera import Intrinsics  # noqa: E402
from stacking.config import load  # noqa: E402
from stacking.recording import Session, list_sessions  # noqa: E402
import kinect_calibrate as kc  # noqa: E402

W, H = 512, 424


def load_session(path, mirror, drop=()):
    sess = Session(Path(path)) if path else list_sessions("calibration", "extrinsics")[-1]
    poses = [p for i, p in enumerate(kc.load_poses(sess)) if i not in drop]
    if mirror:
        poses = [(q, d[:, ::-1].copy()) for q, d in poses]
    return sess, poses


def table_from_crop(poses, intr, roi, mirror, tol=0.004, seed=0):
    """Camera rotation + height from the table plane inside the crop's lower part. World x = opposite of the view
    direction projected on the table (camera in front of the robot looking back), z = table normal."""
    u0, v0, w, h = roi
    if mirror:
        u0 = W - u0 - w
    D = np.stack([d for _, d in poses])
    med = np.nanmedian(np.where(D > 0, D, np.nan), 0)
    m = np.zeros((H, W), bool)
    m[v0 + h // 2:v0 + h, u0:u0 + w] = True                 # lower half of the crop: table in front of the robot
    P = kc.cam_points(np.nan_to_num(med), intr)[m & np.isfinite(med) & (np.nan_to_num(med) > 0)]
    rng = np.random.default_rng(seed)
    bn, best = 0, None
    for _ in range(600):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - s[0]) @ n) < tol
        if inl.sum() > bn:
            bn, best = inl.sum(), inl
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][2]
    if n @ c > 0:
        n = -n
    fwd = np.array([0, 0, 1.0])
    fh = fwd - n * (fwd @ n)
    fh /= np.linalg.norm(fh)
    xw = -fh
    yw = np.cross(n, xw)
    T = np.eye(4)
    T[:3, :3] = np.stack([xw, yw, n])                       # camera -> world rotation (rows = world axes in cam)
    T[2, 3] = abs(n @ c)
    return T, int(bn), len(P)


def topdown_search(poses, intr, T1, yaw_step=3.0, cell=0.01, n=256):
    """Heading + table-plane position by FFT cross-correlation of top-down occupancy (height-binned) of the MOVING
    arm (pixels closer than the per-pixel background = farthest depth over the poses) against the CAD arm at the
    measured joints. T1 fixes camera tilt/height from the table. Returns T (camera -> robot) and the peak score."""
    import mujoco
    from scipy.ndimage import binary_opening, gaussian_filter
    from stacking.obstacles import ArmModel, _surface_samples
    R, h = T1[:3, :3], T1[2, 3]
    D = np.stack([d for _, d in poses])
    bg = D.max(0)
    arm = ArmModel()
    m, dd = arm.m, arm.d
    rng = np.random.default_rng(0)
    geoms = [(g, _surface_samples(m, g, 0.004, rng)) for g in range(m.ngeom)
             if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[g] >= 0 and m.geom_bodyid[g] >= 2]
    Z = np.arange(0.02, 0.48, 0.03)

    def grid(P):
        G = np.zeros((len(Z) - 1, n, n), np.float32)
        iz = np.digitize(P[:, 2], Z) - 1
        ix = np.floor(P[:, 0] / cell).astype(int) + n // 2
        iy = np.floor(P[:, 1] / cell).astype(int) + n // 2
        ok = (iz >= 0) & (iz < len(Z) - 1) & (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        np.add.at(G, (iz[ok], ix[ok], iy[ok]), 1)
        return gaussian_filter(np.minimum(G, 3), (0.7, 1.5, 1.5))

    Fr, Mp = [], []
    for (q, dep) in poses:
        mov = binary_opening((dep > 0) & (dep < bg - 0.03), iterations=2)
        Fr.append(np.fft.rfft2(grid(kc.cam_points(dep, intr)[mov] @ R.T + [0, 0, h])))
        dd.qpos[:6] = q
        mujoco.mj_kinematics(m, dd)
        Mp.append(np.concatenate([v @ dd.geom_xmat[g].reshape(3, 3).T + dd.geom_xpos[g] for g, v in geoms]))
    best = (-1, 0, 0, 0)
    for yaw in np.deg2rad(np.arange(0, 360, yaw_step)):
        c, s_ = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        acc = sum((fr * np.conj(np.fft.rfft2(grid(M @ Rz.T)))).sum(0) for fr, M in zip(Fr, Mp))
        cc = np.fft.irfft2(acc, s=(n, n))
        k = np.unravel_index(np.argmax(cc), cc.shape)
        if cc[k] > best[0]:
            best = (float(cc[k]), yaw, ((k[0] + n // 2) % n - n // 2) * cell, ((k[1] + n // 2) % n - n // 2) * cell)
    score, yaw, sx, sy = best
    c, s_ = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])        # table frame = Rz @ robot + shift
    T_tab_c = np.eye(4)
    T_tab_c[:3, :3], T_tab_c[:3, 3] = R, [0, 0, h]
    T_rob_tab = np.eye(4)
    T_rob_tab[:3, :3], T_rob_tab[:3, 3] = Rz.T, -Rz.T @ np.array([sx, sy, 0.0])
    return T_rob_tab @ T_tab_c, score


def icp6(poses, intr, T, radii=(0.06, 0.04, 0.03, 0.02, 0.015, 0.01, 0.007, 0.005), iters=15):
    """Trimmed point-to-point ICP of all real points near the CAD arm (all links + base), shrinking radius."""
    import mujoco
    from scipy.spatial import cKDTree
    from stacking.obstacles import ArmModel, _surface_samples
    arm = ArmModel()
    m, dd = arm.m, arm.d
    rng = np.random.default_rng(0)
    geoms = [(g, _surface_samples(m, g, 0.002, rng)) for g in range(m.ngeom)
             if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[g] >= 0]
    real, trees = [], []
    for q, dep in poses:
        real.append(kc.cam_points(dep, intr)[dep > 0][::3])
        dd.qpos[:6] = q
        mujoco.mj_kinematics(m, dd)
        trees.append(cKDTree(np.concatenate([v @ dd.geom_xmat[g].reshape(3, 3).T + dd.geom_xpos[g] for g, v in geoms])))
    for rad in radii:
        for _ in range(iters):
            Xs, Ys = [], []
            for P, tr in zip(real, trees):
                X = P @ T[:3, :3].T + T[:3, 3]
                sel = (X[:, 2] > 0.015) & (np.linalg.norm(X[:, :2], axis=1) < 0.5)
                dist, ii = tr.query(X[sel], distance_upper_bound=rad)
                k = np.isfinite(dist)
                Xs.append(P[sel][k])
                Ys.append(tr.data[ii[k]])
            Pc, Y = np.concatenate(Xs), np.concatenate(Ys)
            c1, c2 = Pc.mean(0), Y.mean(0)
            U, _, Vt = np.linalg.svd((Pc - c1).T @ (Y - c2))
            Rr = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = Rr, c2 - Rr @ c1
    e = np.linalg.norm(Pc @ T[:3, :3].T + T[:3, 3] - Y, axis=1)
    return T, float(np.median(e)), len(Pc)


def wall_plane(poses, intr, T, y_max=-0.10):
    """Largest vertical plane on the -y (wall) side, 10-40 cm high: (y at x = 15 cm, tilt from vertical deg, n)."""
    bg = np.stack([d for _, d in poses]).max(0)
    P = kc.cam_points(bg, intr)[bg > 0] @ T[:3, :3].T + T[:3, 3]
    W = P[(P[:, 2] > 0.1) & (P[:, 2] < 0.4) & (P[:, 1] < y_max)]
    if len(W) < 500:
        return None
    rng = np.random.default_rng(0)
    bn, best = 0, None
    for _ in range(500):
        s = W[rng.choice(len(W), 3, replace=False)]
        nn = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(nn) < 1e-9:
            continue
        nn /= np.linalg.norm(nn)
        inl = np.abs((W - s[0]) @ nn) < 0.01
        if inl.sum() > bn:
            bn, best = inl.sum(), inl
    c = W[best].mean(0)
    nn = np.linalg.svd(W[best] - c)[2][2]
    if abs(nn[1]) < 0.5:
        return None
    return float(c[1] - (c[0] - 0.15) * nn[0] / nn[1]), float(np.degrees(np.arcsin(abs(nn[2])))), int(bn)


def silhouette_support(poses, intr, T, tz):
    """Share of the model's arm pixels (rendered in front of the background = farthest depth over the poses, real
    pixel valid) where the real depth also shows something in front of the background. Insensitive to the arm's
    depth bias; drops by ~0.05-0.1 for a 2 cm / 2 deg pose error across the view axis."""
    import cv2  # noqa: F401
    bg = np.stack([d for _, d in poses]).max(0)
    rend = kc.Renderer(intr)
    out = []
    for q6, real in poses:
        dr, seg = rend.render(q6, T, tz)
        mv = rend.is_robot(seg) & (dr > 0) & (dr < bg - 0.03) & (real > 0)
        if mv.sum():
            out.append(float(np.mean(real[mv] < bg[mv] - 0.015)))
    return float(np.mean(out))


def arm_depth_errors(poses, intr, T, tz):
    """Measured minus rendered depth on the arm's rendered pixels (both valid), all poses."""
    rend = kc.Renderer(intr)
    e = []
    for q6, real in poses:
        dr, seg = rend.render(q6, T, tz)
        a = rend.is_robot(seg) & (dr > 0) & (real > 0)
        e.append(real[a] - dr[a])
    return np.concatenate(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session")
    ap.add_argument("--no-mirror", action="store_true", help="treat the depth as un-mirrored (other drivers)")
    ap.add_argument("--drop", type=int, nargs="*", default=[], help="pose indices to skip (e.g. a person in view)")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    mirror = not args.no_mirror
    cam_cfg = load("camera_nominal")
    i = cam_cfg["intrinsics"]
    cx = (W - 1) - i["cx"] if mirror else i["cx"]
    intr = Intrinsics(i["fx"], i["fy"], cx, i["cy"], W, H)
    sess, poses = load_session(args.session, mirror, set(args.drop))
    roi = yaml.safe_load((CONFIG / "workspace_crop.yaml").read_text())["native_roi"]
    T1, n_in, n_all = table_from_crop(poses, intr, roi, mirror)
    print(f"table plane: {n_in}/{n_all} inliers, camera height {T1[2, 3]:.3f} m")
    t0 = time.time()
    T2, score = topdown_search(poses, intr, T1)
    print(f"top-down search ({time.time() - t0:.0f} s): camera at {np.round(T2[:3, 3], 3)} m, view dir "
          f"{np.round(T2[:3, 2], 2)}, score {score:.0f}")
    T3, icp_med, icp_n = icp6(poses, intr, T2)
    print(f"6-DoF ICP: median {icp_med * 1000:.2f} mm over {icp_n} points, camera at {np.round(T3[:3, 3], 3)}")
    # render-and-compare; table height free (the real table sits ~2 cm below the CAD base: hw_offsets.yaml touch-off)
    T, tz, st = kc.solve(poses, intr, T3, 0.0, outer=10, verbose=False, tz_sigma=1.0)
    e = arm_depth_errors(poses, intr, T, tz)
    wall = wall_plane(poses, intr, T)
    st.update({"icp_median_m": icp_med, "icp_points": icp_n, "topdown_score": score,
               "arm_depth_err_pctl_10_50_90_m": np.percentile(e, [10, 50, 90]).round(4).tolist(),
               "arm_inlier_frac_5mm": float(np.mean(np.abs(e) < 0.005)),
               "arm_inlier_frac_2cm": float(np.mean(np.abs(e) < 0.02)),
               "arm_silhouette_support": silhouette_support(poses, intr, T, tz)})
    if wall:
        st["wall_y_at_x15_m"], st["wall_tilt_deg"], _ = wall
    print(f"render-and-compare: residual {st['residual_median_m'] * 1000:.2f} mm, table z {tz * 100:+.1f} cm, camera "
          f"at {np.round(T[:3, 3], 3)}; arm depth error p10/50/90 {np.round(np.percentile(e, [10, 50, 90]) * 1000)} mm "
          "(the Kinect reads the translucent printed arm too far)")
    print(f"arm silhouette support {st['arm_silhouette_support']:.2f} (> 0.75 required)")
    if wall:
        print(f"wall plane: y = {wall[0] * 100:.1f} cm at x = 15 cm, {wall[1]:.1f} deg from vertical ({wall[2]} points)")
    # verdict: geometric consistency (the per-pixel arm depth is biased, so inliers-within-5-mm is not usable here)
    ok = (icp_med < 0.004 and st["residual_median_m"] < 0.004 and abs(tz) < 0.04 and T[2, 3] > 0.2
          and st["arm_silhouette_support"] > 0.75 and (wall is None or wall[1] < 5.0))
    st["verdict"] = "OK" if ok else "SUSPECT"
    root = CONFIG.parent
    kc.save_overlay(poses, intr, T, tz, root / "reports" / "rig_calibration_overlay.png", n=6)
    print(f"verdict {st['verdict']}; overlay reports/rig_calibration_overlay.png (white = CAD arm outline)")
    out = {"version": "rig_" + sess.meta["session_id"],
           "note": "Kinect -> robot frame for the obstacle keep-out only (stacking/obstacles.py); NOT the policy camera",
           "intrinsics": {"fx": i["fx"], "fy": i["fy"], "cx": i["cx"], "cy": i["cy"]},
           "extrinsics": {"status": "measured", "mirror_x": mirror, "T_rc": T.tolist(), "source": sess.meta["session_id"],
                          "table_z_m": float(tz),
                          **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in st.items()}}}
    out["extrinsics"]["pos_std_m"] = [float(x) for x in st["pos_std_m"]]
    out["extrinsics"]["rot_std_deg"] = [float(x) for x in st["rot_std_deg"]]
    dest = (CONFIG / "rig_camera_extrinsics.yaml") if (ok and args.write) else (root / "reports" / "rig_camera_extrinsics_SUSPECT.yaml"
                                                                               if not ok else root / "reports" / "rig_camera_extrinsics_candidate.yaml")
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print("wrote", dest.relative_to(root))


if __name__ == "__main__":
    main()
