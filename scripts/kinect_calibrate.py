"""Camera-to-robot extrinsic calibration from depth only (render-and-compare against the arm's CAD model).

  1. record:  .venv/bin/python scripts/kinect_calibrate.py record --poses 15
     Move the arm (scripts/arm_ui.py in another terminal, or by hand) to a new pose spread over the
     workspace and heights, then press Enter; 15 depth frames are averaged and the joints read (read-only).
     Keep blocks out of the workspace. Use --split heldout for a separate validation set.
  2. solve:   .venv/bin/python scripts/kinect_calibrate.py solve [--session DIR] [--validate DIR]
     Writes config/camera_calibrated.yaml (T_rc, table height, residuals, pose uncertainty).
  3. synth:   .venv/bin/python scripts/kinect_calibrate.py synth   (self-test on simulated data)

Per pixel with both a real and a rendered surface (segmentation tells arm vs table), residual
r = n . (T_rc X_cam - Y) with Y, n the rendered point/normal (robot frame). Gauss-Newton on a
twist update of T_rc plus the table height, Huber weights, re-rendering every outer iteration.
Needs OpenGL (run outside a GPU-blocking sandbox).
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import CONFIG  # noqa: E402
from stacking.camera import CameraModel, Intrinsics, look_at, perturb, rotvec_to_R  # noqa: E402
from stacking.config import load  # noqa: E402
from stacking.recording import Session, SessionWriter, list_sessions  # noqa: E402
from stacking.scene import build  # noqa: E402
from stacking.scene import renderer as scene_renderer  # noqa: E402


class Renderer:
    """Full-frame (512x424) depth + segmentation of arm + table for a given camera pose and joints."""

    def __init__(self, intr: Intrinsics):
        cam = CameraModel(intr, np.eye(4), (0, 0, intr.width, intr.height))
        cam.T_rc = look_at([0.2, -0.45, 0.58], [0.185, 0, 0.03])
        self.m, self.ids = build(cam, n_blocks=0, block_size=(0.075, 0.023, 0.013))
        self.d = mujoco.MjData(self.m)
        self.r = scene_renderer(self.m, intr.height, intr.width)
        self.intr = intr
        self.table = self.ids.table_geom
        # robot geoms only: the arm's meshes plus the base meshes on body 0 (not the floor / walls / distractors, which
        # the renderer also segments -- the floor is in view on the 2026-11 rig and was counted as "arm" before)
        robot = [g for g in range(self.m.ngeom) if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                 or self.m.geom_bodyid[g] > 0]
        self.robot_ids = np.array(robot)

    def is_robot(self, seg):
        return np.isin(seg, self.robot_ids)

    def set_camera(self, T):
        R_mj = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R_mj.reshape(-1))
        self.m.cam_pos[self.ids.camera], self.m.cam_quat[self.ids.camera] = T[:3, 3], q

    def render(self, q6, T, table_z):
        self.set_camera(T)
        self.m.geom_pos[self.table][2] = -0.02 + table_z
        self.d.qpos[self.ids.qadr_arm] = q6
        mujoco.mj_forward(self.m, self.d)
        self.r.enable_depth_rendering()
        self.r.update_scene(self.d, camera="kinect")
        depth = self.r.render().copy()
        self.r.disable_depth_rendering()
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, camera="kinect")
        seg = self.r.render()[..., 0].copy()      # geom id, -1 = background
        self.r.disable_segmentation_rendering()
        depth[seg < 0] = 0
        return depth, seg


def cam_points(depth, intr):
    depth = np.asarray(depth, np.float64)
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    return np.stack([(u - intr.cx) / intr.fx * z, (v - intr.cy) / intr.fy * z, z], -1)


def normals_from_points(P):
    dx = np.zeros_like(P)
    dy = np.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1] = P[2:] - P[:-2]
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return n


def table_stage(poses, intr, T0, tz0=0.0):
    """Fix camera height / roll / pitch from the table plane (median depth over poses: the arm moves)."""
    from scipy.spatial.transform import Rotation as Rot
    D = np.stack([d for _, d in poses])
    D = np.where(D > 0, D, np.nan)
    med = np.nanmedian(D, 0)
    P = cam_points(np.nan_to_num(med), intr)[np.isfinite(med) & (np.nan_to_num(med) > 0)].astype(np.float64)
    P = P[np.isfinite(P).all(1)][::4]
    rng = np.random.default_rng(0)
    best, bn = None, 0
    for _ in range(400):
        sm = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(sm[1] - sm[0], sm[2] - sm[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[1]) < 0.3:                     # table normal has a strong image-up component (excludes walls)
            continue
        inl = np.abs((P - sm[0]) @ n) < 0.004
        if inl.sum() > bn:
            bn, best = inl.sum(), inl
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][2]
    if n @ c > 0:            # make the normal point back towards the camera (= world up)
        n = -n
    dist = -n @ c            # camera-to-plane distance (n.X + dist = 0 for plane points... sign handled below)
    dist = abs(n @ c)
    # rotation: keep the nominal yaw, rotate so that R @ n == up
    R0 = T0[:3, :3]
    up_est = R0 @ n
    axis = np.cross(up_est, [0, 0, 1.0])
    ang = np.arcsin(np.clip(np.linalg.norm(axis), -1, 1))
    Rc = Rot.from_rotvec(axis / (np.linalg.norm(axis) + 1e-12) * ang).as_matrix() if ang > 1e-9 else np.eye(3)
    T = T0.copy()
    T[:3, :3] = Rc @ R0
    T[2, 3] = tz0 + dist
    return T, int(bn)


def mesh_samples(m, d, n_per=3000, rng=np.random.default_rng(0)):
    """Area-weighted surface samples of the arm's collision meshes at the current pose (robot frame)."""
    pts = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        va, vn, fa, fn = m.mesh_vertadr[mid], m.mesh_vertnum[mid], m.mesh_faceadr[mid], m.mesh_facenum[mid]
        V = m.mesh_vert[va:va + vn]
        F = m.mesh_face[fa:fa + fn]
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        idx = rng.choice(len(F), n_per, p=area / area.sum())
        u, v = rng.random(n_per), rng.random(n_per)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        loc = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
        R = d.geom_xmat[g].reshape(3, 3)
        pts.append(loc @ R.T + d.geom_xpos[g])
    return np.concatenate(pts)


def arm_stage(poses, intr, T, tz, iters=100, verbose=True):
    """Planar ICP (x, y, yaw about world z) of real arm points onto sampled arm surfaces."""
    from scipy.spatial import cKDTree
    rend = Renderer(intr)
    model, real_c = [], []
    for q6, depth in poses:
        rend.d.qpos[rend.ids.qadr_arm] = q6
        mujoco.mj_forward(rend.m, rend.d)
        model.append(mesh_samples(rend.m, rend.d))
        real_c.append(cam_points(depth, intr)[depth > 0])
    trees = [cKDTree(mp) for mp in model]

    def gather(Tc):
        Xs, Ys = [], []
        for pc, tree in zip(real_c, trees):
            X = pc @ Tc[:3, :3].T + Tc[:3, 3]
            sel = (X[:, 2] > tz + 0.02) & (np.linalg.norm(X[:, :2], axis=1) < 0.45) & (X[:, 2] < 0.45)
            X = X[sel][:: max(1, sel.sum() // 6000)]
            dd, ii = tree.query(X)
            keep = dd < np.percentile(dd, 80)
            Xs.append(X[keep])
            Ys.append(tree.data[ii[keep]])
        return np.concatenate(Xs), np.concatenate(Ys)

    best = None
    for yaw0 in np.deg2rad([-10, -5, 0, 5, 10]):
        Tc = T.copy()
        Rz = rotvec_to_R([0, 0, yaw0])
        Tc[:3, :3] = Rz @ Tc[:3, :3]
        Tc[:3, 3] = Rz @ Tc[:3, 3]
        for _ in range(iters):
            X, Y = gather(Tc)
            if len(X) < 100:
                break
            # 2D rigid alignment (Kabsch in xy) of X onto Y
            cx, cy = X[:, :2].mean(0), Y[:, :2].mean(0)
            Hm = (X[:, :2] - cx).T @ (Y[:, :2] - cy)
            U, _, Vt = np.linalg.svd(Hm)
            R2 = Vt.T @ U.T
            if np.linalg.det(R2) < 0:
                Vt[1] *= -1
                R2 = Vt.T @ U.T
            t2 = cy - R2 @ cx
            dT = np.eye(4)
            dT[:2, :2], dT[:2, 3] = R2, t2
            Tc = dT @ Tc
            if np.linalg.norm(t2) < 1e-5 and abs(np.arctan2(R2[1, 0], R2[0, 0])) < 1e-5:
                break
        X, Y = gather(Tc)
        err = float(np.median(np.linalg.norm(X - Y, axis=1)))
        if verbose:
            print(f"  arm ICP from yaw {np.rad2deg(yaw0):+.0f} deg: median nn dist {err * 1000:.2f} mm")
        if best is None or err < best[0]:
            best = (err, Tc)
    return best[1], best[0]


def arm_inlier_fraction(poses, intr, T, tz, tol=0.005, bias=0.0):
    rend = Renderer(intr)
    fr = []
    for q6, real in poses:
        dr, seg = rend.render(q6, T, tz)
        arm = rend.is_robot(seg) & (dr > 0) & (real > 0)
        if arm.sum():
            fr.append(float(np.mean(np.abs(real[arm] - bias - dr[arm]) < tol)))
    return float(np.mean(fr)) if fr else 0.0


def solve(poses, intr, T0, tz0=0.0, outer=12, verbose=True, tz_sigma=0.003, table_weight=1.0, fit_arm_bias=False):
    """poses: list of (q6, depth_m 424x512). Returns T_rc, table_z, stats.
    fit_arm_bias: also estimate a constant depth bias b of the ARM's pixels (measured z = true z + b). The Kinect
    reads the translucent 3D-printed arm too far (subsurface scattering; on the 2026-11 rig ~2 cm, partly at the
    0.5 m near limit); without it the fit trades camera pose against that bias. stats["arm_depth_bias_m"]."""
    rend = Renderer(intr)
    T, tz = T0.copy(), tz0
    nb = 8 if fit_arm_bias else 7
    b = 0.0
    if fit_arm_bias:                                  # initial bias: median arm depth difference at the start pose
        e = []
        for q6, real in poses:
            dr, seg = rend.render(q6, T, tz)
            mm = rend.is_robot(seg) & (dr > 0) & (real > 0) & (np.abs(real - dr) < 0.05)
            e.append(real[mm] - dr[mm])
        b = float(np.median(np.concatenate(e)))
    thr_sched = np.geomspace(0.015, 0.004, outer)
    for it in range(outer):
        H = np.zeros((nb, nb))
        g = np.zeros(nb)
        res_all = []
        thr = thr_sched[it]
        for q6, real in poses:
            dr, seg = rend.render(q6, T, tz)
            Pc_real = cam_points(real, intr)
            if fit_arm_bias:                          # arm pixels: z - b (the rendered seg says which are arm)
                arm_px = rend.is_robot(seg) & (real > 0)
                scale = np.where(arm_px, 1.0 - b / np.maximum(real, 1e-6), 1.0)
                dPdb = np.where(arm_px[..., None], -Pc_real / np.maximum(real, 1e-6)[..., None], 0.0)
                Pc_real = Pc_real * scale[..., None]
            Pr_real = Pc_real @ T[:3, :3].T + T[:3, 3]
            Pc_mod = cam_points(dr, intr)
            Pr_mod = Pc_mod @ T[:3, :3].T + T[:3, 3]
            n = normals_from_points(Pr_mod)
            m = (real > 0) & (dr > 0) & ((seg == rend.table) | rend.is_robot(seg))
            m[:2], m[-2:], m[:, :2], m[:, -2:] = False, False, False, False
            is_table = seg == rend.table
            X, Y, N, tab = Pr_real[m], Pr_mod[m], n[m], is_table[m]
            r = np.sum(N * (X - Y), 1)
            keep = np.isfinite(r) & np.isfinite(N).all(1) & np.isfinite(X).all(1) & (np.abs(r) < thr)
            X, N, r, tab = X[keep], N[keep], r[keep], tab[keep]
            res_all.append(r)
            # d r / d xi = [n, X x n] ; d r / d tz = -n_z for table pixels ; d r / d b = n . R dP/db (arm pixels)
            cols = [N, np.cross(X, N), (-N[:, 2] * tab)[:, None]]
            if fit_arm_bias:
                cols.append(np.sum(N * (dPdb[m][keep] @ T[:3, :3].T), 1)[:, None])
            J = np.concatenate(cols, 1)
            w = np.minimum(1.0, 0.002 / np.maximum(np.abs(r), 1e-9))      # Huber, delta = 2 mm
            # balance: arm and table pixels each contribute the same total weight per pose (the table
            # alone leaves camera height and table height coupled; the arm pins the absolute pose)
            for grp in (tab, ~tab):
                idx = np.flatnonzero(grp)
                if len(idx) < 50:
                    continue
                idx = idx[:: max(1, len(idx) // 10000)]
                wg = w[idx] * (10000.0 / len(idx)) * (table_weight if grp is tab else 1.0)
                H += (J[idx] * wg[:, None]).T @ J[idx]
                g += (J[idx] * wg[:, None]).T @ r[idx]
        # weak prior: table height near tz0 (robot is mounted on the table), sigma 3 mm
        lam_tz = (np.trace(H[:6, :6]) / 6) * (0.0005 / tz_sigma) ** 2
        H[6, 6] += lam_tz
        g[6] += lam_tz * (tz - tz0)
        dx = -np.linalg.solve(H + 1e-6 * np.eye(nb), g)
        dT = np.eye(4)
        dT[:3, :3] = rotvec_to_R(dx[3:6])
        dT[:3, 3] = dx[:3]
        T = dT @ T
        tz += dx[6]
        if fit_arm_bias:
            b += dx[7]
        allr = np.concatenate(res_all)
        if verbose:
            print(f"it {it:2d} thr {thr * 1000:4.1f} mm  median|r| {np.median(np.abs(allr)) * 1000:5.2f} mm  "
                  f"n {len(allr):6d}  step {np.linalg.norm(dx[:3]) * 1000:5.2f} mm {np.rad2deg(np.linalg.norm(dx[3:6])):5.3f} deg"
                  + (f"  arm bias {b * 1000:.1f} mm" if fit_arm_bias else ""))
    sigma2 = np.median(np.abs(allr)) ** 2 * 1.48 ** 2
    cov = np.linalg.inv(H + 1e-9 * np.eye(nb)) * sigma2   # approximate (pixel errors are correlated)
    stats = {"residual_median_m": float(np.median(np.abs(allr))), "residual_p90_m": float(np.percentile(np.abs(allr), 90)),
             "n_pixels": int(len(allr)), "pos_std_m": np.sqrt(np.diag(cov)[:3]).tolist(),
             "rot_std_deg": np.rad2deg(np.sqrt(np.diag(cov)[3:6])).tolist(), "table_z_std_m": float(np.sqrt(cov[6, 6]))}
    if fit_arm_bias:
        stats["arm_depth_bias_m"] = float(b)
    return T, tz, stats


def global_search(poses, intr, T1, tz, top=4, yaws_deg=None):
    """Camera tilt/height are known from the table; search where it looks on the table and its heading by
    projecting the arm model (at the measured joints) into the real depth and counting agreeing points."""
    rend = Renderer(intr)
    models, depths = [], []
    for q6, depth in poses:
        rend.d.qpos[rend.ids.qadr_arm] = q6
        mujoco.mj_forward(rend.m, rend.d)
        M = mesh_samples(rend.m, rend.d, n_per=400)
        models.append(M[M[:, 2] > tz + 0.02])
        depths.append(depth)
    R1, p1 = T1[:3, :3], T1[:3, 3]
    t = (tz - p1[2]) / R1[2, 2]
    G1 = p1 + t * R1[:, 2]                          # where the optical axis meets the table
    off = p1 - G1
    hyps = []
    for yaw in np.deg2rad(np.arange(0, 360, 10) if yaws_deg is None else yaws_deg):
        Rz = rotvec_to_R([0, 0, yaw])
        for lx in np.arange(-0.05, 0.45, 0.025):
            for ly in np.arange(-0.35, 0.36, 0.025):
                T = np.eye(4)
                T[:3, :3] = Rz @ R1
                T[:3, 3] = np.array([lx, ly, tz]) + Rz @ off
                hyps.append(T)
    hyps = np.array(hyps)
    score = np.zeros(len(hyps))
    for M, depth in zip(models, depths):
        for k0 in range(0, len(hyps), 512):
            H = hyps[k0:k0 + 512]
            Rt = np.transpose(H[:, :3, :3], (0, 2, 1))                 # camera <- robot
            pc = np.einsum("hij,nj->hni", Rt, M) - np.einsum("hij,hj->hi", Rt, H[:, :3, 3])[:, None]
            z = pc[..., 2]
            u = np.round(intr.fx * pc[..., 0] / np.maximum(z, 1e-6) + intr.cx).astype(int)
            v = np.round(intr.fy * pc[..., 1] / np.maximum(z, 1e-6) + intr.cy).astype(int)
            ok = (z > 0.3) & (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
            dr = np.where(ok, depth[np.clip(v, 0, intr.height - 1), np.clip(u, 0, intr.width - 1)], 0)
            score[k0:k0 + 512] += np.mean(ok & (dr > 0) & (np.abs(dr - z) < 0.02), axis=1)
    order = np.argsort(-score)
    picks = []
    for k in order:                                  # distinct hypotheses only
        if all(np.linalg.norm(hyps[k][:3, 3] - hyps[j][:3, 3]) > 0.05 or
               np.arccos(np.clip(hyps[k][0, 0] * hyps[j][0, 0] + hyps[k][1, 0] * hyps[j][1, 0], -1, 1)) > 0.3 for j in picks):
            picks.append(k)
        if len(picks) == top:
            break
    print("global search best scores:", np.round(score[picks] / len(poses), 3))
    return [hyps[k] for k in picks]


def calibrate(poses, intr, T0, tz0=0.0, search=True):
    T1, n_tab = table_stage(poses, intr, T0, tz0)
    print(f"table stage: {n_tab} plane inliers, camera height {T1[2, 3]:.3f} m")
    starts = global_search(poses, intr, T1, tz0) if search else [T1]
    best = None
    for k, Ts in enumerate(starts):
        T2, e2 = arm_stage(poses, intr, Ts, tz0, verbose=False)
        T3, tz, st = solve(poses, intr, T2, tz0, outer=8, verbose=False)
        st["arm_inlier_frac_5mm"] = arm_inlier_fraction(poses, intr, T3, tz)
        st["arm_icp_median_m"] = e2
        print(f"  start {k}: arm pixels within 5 mm {st['arm_inlier_frac_5mm']:.1%}, residual {st['residual_median_m'] * 1000:.2f} mm")
        if best is None or st["arm_inlier_frac_5mm"] > best[2]["arm_inlier_frac_5mm"]:
            best = (T3, tz, st)
    T3, tz, st = best
    st["verdict"] = ("OK" if st["arm_inlier_frac_5mm"] > 0.7 and st["residual_median_m"] < 0.004 else
                     "SUSPECT: check reports/calibration_overlay.png; re-record with more varied poses or pass --init-pos/--init-look")
    print(f"chosen: arm pixels within 5 mm of the model {st['arm_inlier_frac_5mm']:.1%} -> {st['verdict']}")
    return T3, tz, st


def save_overlay(poses, intr, T, tz, path, n=4):
    """Real depth (colour) with the calibrated arm model's outline (white) for visual verification."""
    import cv2
    rend = Renderer(intr)
    tiles = []
    for q6, real in poses[:n]:
        _, seg = rend.render(q6, T, tz)
        v = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(real, 0, 2.0), alpha=255 / 2.0), cv2.COLORMAP_TURBO)
        v[real <= 0] = 0
        arm = rend.is_robot(seg).astype(np.uint8)
        edge = cv2.dilate(arm, np.ones((3, 3), np.uint8)) - arm
        v[edge > 0] = (255, 255, 255)
        tiles.append(v)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))


def residual_only(poses, intr, T, tz):
    rend = Renderer(intr)
    rs = []
    for q6, real in poses:
        dr, _ = rend.render(q6, T, tz)
        m = (real > 0) & (dr > 0) & (np.abs(real - dr) < 0.02)
        rs.append(np.abs(real - dr)[m])
    r = np.concatenate(rs)
    return float(np.median(r)), float(np.percentile(r, 90))


def load_poses(sess: Session):
    out = []
    for f in sess.frames(["depth_mm", "q6"]):
        out.append((f["q6"].astype(float), f["depth_mm"].astype(np.float32) / 1000.0))
    return out


def capture_mean(cam, n=15):
    frames, seq = [], -1
    while len(frames) < n:
        f = cam.get(1.0)
        if f["depth_sequence"] != seq:
            seq = f["depth_sequence"]
            frames.append(f["depth_mm"])
        time.sleep(0.005)
    D = np.stack(frames)
    nv = (D > 0).sum(0)
    return np.where(nv >= int(0.8 * n), np.where(D > 0, D, 0).sum(0) / np.maximum(nv, 1), 0).astype(np.float32)


def cmd_record(args):
    """Hand-guided: you pose the (limp) arm, the tool holds it with torque at that exact position, you step out
    of view, it captures, then it releases again while you hold the arm. It never commands motion."""
    from stacking.hw import ArmReader, KinectStream
    cam, arm = KinectStream(), ArmReader()
    w = SessionWriter(args.split, "extrinsics", {"kinect": cam.info, "note": "hand-guided, torque-hold, 15-frame mean"})
    print("Keep blocks and other objects out of the workspace. Torque starts OFF (arm limp).")
    print("Spread poses: near/far, left/right, low (gripper ~2 cm above the table) and high, wrist rotated.\n")
    holding = False
    try:
        i = 0
        while i < args.poses:
            input(f"[pose {i + 1}/{args.poses}] Move the arm by hand and KEEP HOLDING it, then press Enter (torque on) ")
            arm.hold()
            holding = True
            input("  Holding. Let go, step back, keep hands/arms out of the camera's view, press Enter to capture ")
            q0 = arm.q6()
            time.sleep(0.5)                                  # let the soft servos settle under gravity
            depth = capture_mean(cam)
            q1 = arm.q6()
            moved = float(np.rad2deg(np.max(np.abs(q1 - q0)[:5])))
            if moved > 0.5:
                print(f"  arm moved {moved:.1f} deg during capture: retaking this pose")
            else:
                w.add({"depth_mm": depth, "q6": q1, "wall_time": time.time()})
                print(f"  captured ({(depth > 0).mean():.0%} valid pixels)")
                i += 1
            if i < args.poses:
                input("  Take hold of the arm again, then press Enter to release torque ")
                arm.release()
                holding = False
        print("\nAll poses captured. The arm is still HOLDING its last pose (torque on).")
        if input("Hold the arm and type 'r' + Enter to release torque, or just Enter to leave it holding: ").strip() == "r":
            arm.release()
            holding = False
    except KeyboardInterrupt:
        print("\nInterrupted." + (" Torque stays ON (holding) so the arm does not fall." if holding else ""))
    finally:
        print("saved", w.close())
        cam.close()
        arm.close()


def cmd_solve(args):
    cam_cfg = load("camera_nominal")
    i = cam_cfg["intrinsics"]
    intr = Intrinsics(i["fx"], i["fy"], i["cx"], i["cy"], 512, 424)
    sess = Session(Path(args.session)) if args.session else list_sessions("calibration", "extrinsics")[-1]
    poses = load_poses(sess)
    ex = cam_cfg["extrinsics"]
    T0 = look_at(args.init_pos or ex["position_m"], args.init_look or ex["look_at_m"])
    T, tz, st = calibrate(poses, intr, T0)
    out = dict(cam_cfg)
    out["version"] = "cam_calibrated_" + sess.meta["session_id"]
    out["extrinsics"] = {"status": "measured", "T_rc": T.tolist(), "source": sess.meta["session_id"],
                         "table_z_m": float(tz), **st}
    if args.validate:
        med, p90 = residual_only(load_poses(Session(Path(args.validate))), intr, T, tz)
        out["extrinsics"]["heldout_residual_median_m"], out["extrinsics"]["heldout_residual_p90_m"] = med, p90
    cam = CameraModel.from_config(out)
    out["roi"]["native_roi"] = list(cam.roi)
    save_overlay(poses, intr, T, tz, CONFIG.parent / "reports" / "calibration_overlay.png")
    print("verification image: reports/calibration_overlay.png (white = arm model outline)")
    if cam.roi[2] < 100 or cam.roi[0] < 0:
        print("WARNING: the workspace covers only a small part of the image; consider moving the camera closer")
    ok = st["verdict"] == "OK"
    # Only an OK result becomes the calibration the simulator and hardware use; a suspect one is kept for
    # inspection but never picked up (a low residual over few matched pixels is not evidence of a good fit).
    dest = CONFIG / "camera_calibrated.yaml" if ok else CONFIG.parent / "reports" / "camera_calibrated_SUSPECT.yaml"
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print(yaml.safe_dump(out["extrinsics"]))
    print(f"wrote {dest.relative_to(CONFIG.parent)}" + ("" if ok else "  (NOT installed: verdict is SUSPECT)"))


def cmd_synth(args):
    """Self-test: simulate a calibration set from a perturbed 'true' camera, solve from the nominal guess."""
    from stacking.sensor_model import KinectToFModel
    cam_cfg = load("camera_nominal")
    i = cam_cfg["intrinsics"]
    intr = Intrinsics(i["fx"], i["fy"], i["cx"], i["cy"], 512, 424)
    ex = cam_cfg["extrinsics"]
    T_nom = look_at(ex["position_m"], ex["look_at_m"])
    rng = np.random.default_rng(args.seed)
    if args.hard:   # far from nominal: front-right, lower, tilted, aimed off-centre
        T_true = perturb(look_at([0.55, -0.40, 0.45], [0.15, 0.05, 0.0]), [0, 0, 0], np.deg2rad([2.0, -3.0, 4.0]))
    else:
        T_true = perturb(T_nom, rng.uniform(-0.03, 0.03, 3), np.deg2rad(rng.uniform(-3, 3, 3)))
    tz_true = 0.003
    rend = Renderer(intr)
    lim = rend.m.jnt_range[:6]
    sens = KinectToFModel((424, 512), rng)
    poses = []
    for _ in range(args.poses):
        q = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 1.2), rng.uniform(0.3, 1.5),
                      rng.uniform(-1.5, 1.5), 0.2])
        q = np.clip(q, lim[:, 0], lim[:, 1])
        d, _ = rend.render(q, T_true, tz_true)
        F = np.stack([sens(d) for _ in range(5)])      # valid-aware average, as in `record`
        nv = (F > 0).sum(0)
        poses.append((q, np.where(nv >= 3, F.sum(0) / np.maximum(nv, 1), 0.0).astype(np.float32)))
    T, tz, st = calibrate(poses, intr, T_nom)
    dp = np.linalg.norm(T[:3, 3] - T_true[:3, 3]) * 1000
    dR = np.rad2deg(np.arccos(np.clip((np.trace(T[:3, :3].T @ T_true[:3, :3]) - 1) / 2, -1, 1)))
    # what matters for the task: where workspace points land (camera-frame point seen via T vs T_true)
    box = load("task_v1")["workspace"]["bounds"]
    W = np.array([[x, y, z] for x in box["x"] for y in box["y"] for z in (0.0, 0.08)])
    Wc = (W - T_true[:3, 3]) @ T_true[:3, :3]                 # camera-frame coordinates of the true points
    ws_err = np.linalg.norm(Wc @ T[:3, :3].T + T[:3, 3] - W, axis=1) * 1000
    save_overlay(poses, intr, T, tz, CONFIG.parent / "reports" / "calibration_overlay_synthetic.png")
    print(f"synthetic: start error {np.linalg.norm(T_nom[:3, 3] - T_true[:3, 3]) * 1000:.1f} mm -> "
          f"final camera {dp:.2f} mm, {dR:.3f} deg; workspace point error max {ws_err.max():.2f} mm "
          f"mean {ws_err.mean():.2f} mm; table z err {(tz - tz_true) * 1000:.2f} mm; "
          f"residual {st['residual_median_m'] * 1000:.2f} mm; arm inliers {st['arm_inlier_frac_5mm']:.1%}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("record")
    r.add_argument("--poses", type=int, default=15)
    r.add_argument("--split", default="calibration")
    s = sp.add_parser("solve")
    s.add_argument("--session")
    s.add_argument("--validate")
    s.add_argument("--init-pos", type=float, nargs=3)
    s.add_argument("--init-look", type=float, nargs=3)
    y = sp.add_parser("synth")
    y.add_argument("--poses", type=int, default=10)
    y.add_argument("--seed", type=int, default=0)
    y.add_argument("--hard", action="store_true", help="true camera far from the nominal guess")
    args = ap.parse_args()
    {"record": cmd_record, "solve": cmd_solve, "synth": cmd_synth}[args.cmd](args)


if __name__ == "__main__":
    main()
