"""Online Kinect -> robot self-calibration, camera-move detection and Kinect block localisation.

Why (2026-12-02): the Kinect was moved several times without notice; the stored rig calibration
(config/rig_camera_extrinsics.yaml) then put the table on a 15 deg slope (-7 cm near the base), which I first misread
as time-of-flight multipath. The Kinect itself sees the table as a plane to 2-3 mm. So the camera pose is solved from
the scene every run, and re-solved whenever the view changes.

solve(poses) -- poses = [(q6, depth_m)] with the arm at 2-4 different configurations (~10 s of motion):
  1. table plane: RANSAC; the nearest large plane whose normal points up in the image (the floor is farther, the wall
     is vertical) -> camera tilt + height above the table (2-3 mm).
  2. heading + in-plane position: FFT cross-correlation of top-down occupancy of the MOVING arm (pixels in front of the
     per-pixel farthest depth over the poses) against the CAD arm (scripts/diag/calib_rig.topdown_search).
  3. constrained ICP: yaw, x, y and the arm's depth bias b (the Kinect reads the translucent printed arm 2-3 cm too
     far along the ray; wood and the table are unbiased) with the table plane fixed and the table height fixed at the
     touch-off value (config/hw_offsets.yaml: real table 2.06 cm below the CAD base plane).
MoveWatch.moved(depth): table plane in camera coordinates (angle / offset) + static background (far scene) vs the
  reference frame -> True when the camera was bumped or moved.
blocks(depth, q6): points above the table, arm removed (CAD at q6 + bias), height map -> blobs with xy, yaw, L, W and
  top height (flat 1.3 cm, on edge 2.3 cm, standing 7.5 cm).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import warnings

import numpy as np
import yaml

warnings.filterwarnings("ignore", message=".*encountered in matmul")

ROOT = Path(__file__).resolve().parents[1]
W_IMG, H_IMG = 512, 424
TABLE_Z_CAD = -0.0206          # real table top in the CAD/robot frame (touch-off, config/hw_offsets.yaml)


def _intr():
    cfg = yaml.safe_load((ROOT / "config/camera_nominal.yaml").read_text())["intrinsics"]
    return cfg["fx"], cfg["fy"], (W_IMG - 1) - cfg["cx"], cfg["cy"]     # un-mirrored image


FX, FY, CX, CY = _intr()


def unmirror(depth_m):
    return np.ascontiguousarray(depth_m[:, ::-1])


def cam_points(d):
    """Camera-frame points (H, W, 3) of an UN-MIRRORED depth image."""
    u, v = np.meshgrid(np.arange(d.shape[1]), np.arange(d.shape[0]))
    return np.stack([(u - CX) / FX * d, (v - CY) / FY * d, d], -1)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def fit_plane(P, tol=0.004, iters=500, rng=None, accept=None):
    rng = rng or np.random.default_rng(0)
    bn, best = 0, None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if accept is not None and not accept(n):
            continue
        inl = np.abs((P - s[0]) @ n) < tol
        k = int(inl.sum())
        if k > bn:
            bn, best = k, inl
    if best is None:
        return None
    Q = P[best]
    for _ in range(3):                                # refit on all points near the plane (RANSAC fits are noisy)
        c = Q.mean(0)
        n = np.linalg.svd(Q - c)[2][2]
        best = np.abs((P - c) @ n) < tol * 1.5
        Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][2]
    if n @ c > 0:                     # normal toward the camera
        n = -n
    return n, float(-n @ c), best     # plane n.X + d = 0, d = camera height above it


def table_plane(d, ref=None, min_inl=1500, arm_union=None):
    """Table plane (n, d) in camera coordinates of an un-mirrored depth image.
    ref = previous (n, d): the candidate closest to it (a bumped camera).
    arm_union = full-res mask of pixels the moving arm covered: the table is the plane around the robot's foot
    (2026-12-02: with the Kinect 0.45-0.6 m from the near table edge, the near half of the table reads tilted ~27 deg
    against the half next to the robot, and walls also face 'up' in a steep view -- 'nearest up-facing plane' picked
    a wall). The plane is then refit on its inliers near the robot only."""
    from scipy.ndimage import binary_dilation
    Pimg = cam_points(d)
    valid = (d > 0.3) & (d < 2.5)
    P = Pimg[valid][::2]
    rng = np.random.default_rng(1)
    planes, rest = [], P
    for _ in range(10):
        if len(rest) < min_inl:
            break
        r = fit_plane(rest, tol=0.010, rng=rng, iters=800)
        if r is None or r[2].sum() < min_inl:
            break
        planes.append(r[:2])
        rest = rest[~r[2]]
    if not planes:
        return None
    if ref is not None:
        cand = [p for p in planes if abs(p[0] @ ref[0]) > np.cos(np.deg2rad(20))] or planes
        best = min(cand, key=lambda p: abs(p[1] - ref[1]) + 0.2 * (1 - abs(p[0] @ ref[0])))
        near = None
    elif arm_union is not None and arm_union.any():
        U = binary_dilation(arm_union, iterations=3)
        near = binary_dilation(arm_union, iterations=30) & ~U & valid
        Pa = Pimg[arm_union & valid]
        score = []
        for n, dd in planes:
            on = near & (np.abs(Pimg @ n + dd) < 0.010)
            above = np.mean(Pa @ n + dd > 0.005) if len(Pa) else 0          # arm on the camera side
            score.append(on.sum() * (above > 0.8))
        best = planes[int(np.argmax(score))]
    else:
        best = min(planes, key=lambda p: p[1])
        near = None
    n, dd = best
    if near is not None:                              # local refit next to the robot (the far table is warped)
        m = near & (np.abs(Pimg @ n + dd) < 0.012)
        if m.sum() > 300:
            Q = Pimg[m]
            for _ in range(3):
                c = Q.mean(0)
                n = np.linalg.svd(Q - c)[2][2]
                if n @ c > 0:
                    n = -n
                r_ = (Pimg[near] - c) @ n
                Q = Pimg[near][np.abs(r_) < 0.008]
            dd = float(-n @ Q.mean(0))
    return n, dd


def table_frame(n, dd):
    """Camera -> table-frame transform (table at z = 0, z up, x = away from the camera along the table)."""
    fwd = np.array([0, 0, 1.0])
    fh = fwd - n * (fwd @ n)
    fh /= np.linalg.norm(fh)
    xw = -fh
    yw = np.cross(n, xw)
    T = np.eye(4)
    T[:3, :3] = np.stack([xw, yw, n])
    T[2, 3] = dd
    return T


@dataclass
class Calib:
    T: np.ndarray                      # un-mirrored camera -> robot (CAD) frame
    plane: tuple                       # (n, d) table plane in camera coordinates
    bias: float = 0.025                # arm depth bias along the ray (m)
    resid_mm: float = float("nan")
    n_pts: int = 0
    t: float = field(default_factory=time.time)
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))   # online xy correction (wrist vs Kinect)

    def to_robot(self, Pc):
        return Pc @ self.T[:3, :3].T + self.T[:3, 3]

    def save(self, path=ROOT / "config/rig_camera_extrinsics.yaml", note=""):
        """Write in the rig-calibration format (mirrored-image intrinsics + mirror_x, as ObstacleMap expects)."""
        cfg = yaml.safe_load((ROOT / "config/camera_nominal.yaml").read_text())["intrinsics"]
        old = Path(path)
        if old.exists():
            old.with_suffix(".yaml.bak_selfcal").write_text(old.read_text())
        out = {"version": "selfcal_" + time.strftime("%Y%m%d_%H%M%S", time.localtime(self.t)),
               "note": "Kinect -> robot frame from stacking/kinect_selfcal.py (table plane + moving-arm ICP). " + note,
               "intrinsics": {k: float(cfg[k]) for k in ("fx", "fy", "cx", "cy")},
               "extrinsics": {"status": "measured", "mirror_x": True, "T_rc": self.T.tolist(),
                              "source": "selfcal", "table_z_m": TABLE_Z_CAD, "arm_bias_m": float(self.bias),
                              "icp_median_m": float(self.resid_mm) / 1000, "icp_points": int(self.n_pts),
                              "verdict": "OK"}}
        Path(path).write_text(yaml.safe_dump(out, sort_keys=False))


class ArmCloud:
    """CAD arm surface samples (moving links + base) at given joints, robot frame."""

    def __init__(self, spacing=0.003):
        import mujoco
        from .obstacles import ArmModel, _surface_samples
        self.arm = ArmModel()
        m = self.arm.m
        rng = np.random.default_rng(0)
        self.geoms = [(g, _surface_samples(m, g, spacing, rng)) for g in range(m.ngeom)
                      if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[g] >= 0
                      and (m.geom_bodyid[g] >= 1 or not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
                           .startswith(("table", "wall", "floor", "distractor")))]

    def points(self, q6):
        import mujoco
        m, d = self.arm.m, self.arm.d
        d.qpos[self.arm.ids.qadr_arm] = np.asarray(q6, float)[:len(self.arm.ids.qadr_arm)]
        mujoco.mj_kinematics(m, d)
        return np.concatenate([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in self.geoms])

    def moving_points(self, q6, step=4):
        import mujoco
        m, d = self.arm.m, self.arm.d
        d.qpos[self.arm.ids.qadr_arm] = np.asarray(q6, float)[:len(self.arm.ids.qadr_arm)]
        mujoco.mj_kinematics(m, d)
        return np.concatenate([v[::step] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in self.geoms
                               if m.geom_bodyid[g] >= 1])


_CLOUD = None


def arm_cloud():
    global _CLOUD
    if _CLOUD is None:
        _CLOUD = ArmCloud()
    return _CLOUD


def _moving_masks(depths):
    from scipy.ndimage import binary_opening
    bg = np.max(depths, 0)
    return bg, [binary_opening((d > 0) & (d < bg - 0.03), iterations=2) for d in depths]


SCALE = 2                      # silhouette matching at half resolution


def _proj(Xr, Tinv, scale=SCALE):
    """Robot-frame points -> (u, v, z) in the (un-mirrored, downscaled) depth image."""
    Pc = Xr @ Tinv[:3, :3].T + Tinv[:3, 3]
    ok = Pc[:, 2] > 0.15
    Pc = Pc[ok]
    return (Pc[:, 0] / Pc[:, 2] * FX + CX) / scale, (Pc[:, 1] / Pc[:, 2] * FY + CY) / scale, Pc[:, 2]


def _sil(clouds, Tinv, shape):
    """Moving-arm masks of the model: per pose a z-buffer of the projected points; moving = in front of the
    farthest model depth over the poses (same definition as the real masks)."""
    import cv2
    h, w = shape
    Z = np.full((len(clouds), h, w), np.inf)
    for k, X in enumerate(clouds):
        u, v, z = _proj(X, Tinv)
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        np.minimum.at(Z[k], (vi[ok], ui[ok]), z[ok])
    occ = np.isfinite(Z)
    Zb = np.where(occ, Z, -np.inf).max(0)
    out = []
    for k in range(len(clouds)):
        m = occ[k] & ((Z[k] < Zb - 0.03) | ~occ.all(0))
        out.append(cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return out


def _real_masks(ds, full_union=False):
    """Real moving-arm masks at half resolution: nearer than the farthest depth over the poses, or newly invalid where
    the background is valid (the printed arm close to the 0.5 m near limit often returns no depth)."""
    import cv2
    from scipy.ndimage import binary_opening
    D = np.stack(ds)
    bg = D.max(0)
    out, union = [], np.zeros(bg.shape, bool)
    for d in ds:
        m = ((d > 0) & (d < bg - 0.03)) | ((d == 0) & (bg > 0) & (bg < 1.5))
        m = binary_opening(m, iterations=2)
        union |= m
        out.append(cv2.resize(m.astype(np.uint8), (W_IMG // SCALE, H_IMG // SCALE), interpolation=cv2.INTER_AREA) > 0)
    return (out, union) if full_union else out


def lookat(c, t, roll):
    """Camera (x right, y down, z forward) at c looking at t, rolled about the view axis -> camera->robot T."""
    c = np.asarray(c, float)
    fwd = np.asarray(t, float) - c
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(fwd, x)
    cr, sr = np.cos(roll), np.sin(roll)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, fwd], 1) @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    T[:3, 3] = c
    return T


def _rays(step=2):
    u, v = np.meshgrid(np.arange(W_IMG), np.arange(H_IMG))
    return np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(u, float)], -1)


RAYS = _rays()                 # z-depth rays (z = 1) of the un-mirrored image


def table_depth(T, z=TABLE_Z_CAD):
    """Predicted z-depth of the table plane per pixel (inf where the ray misses it)."""
    Rw = RAYS @ T[:3, :3].T
    t = (z - T[2, 3]) / np.where(np.abs(Rw[..., 2]) > 1e-6, Rw[..., 2], -1e-6)
    return np.where(t > 0, t, np.inf), Rw


def table_err(T, med, step=2):
    """Robust |measured - predicted| table depth (m) over the workspace (objects in front ignored)."""
    tp, Rw = table_depth(T)
    tp, Rw, d = tp[::step, ::step], Rw[::step, ::step], med[::step, ::step]
    X = T[:3, 3] + Rw * np.where(np.isfinite(tp), tp, 0)[..., None]
    m = np.isfinite(tp) & (d > 0) & (X[..., 0] > 0.12) & (X[..., 0] < 0.30) & (np.abs(X[..., 1]) < 0.13) & \
        (np.hypot(X[..., 0], X[..., 1]) > 0.12)
    if m.sum() < 200:
        return 0.2
    e = d[m] - tp[m]
    e = e[e > -0.015]
    return float(np.median(np.abs(e))) if len(e) > 100 else 0.2


def table_pixels(med, union):
    """Fixed table pixel set (no camera pose needed): among up-facing planes (camera looks down, so the table / floor
    normal points up in the image: n_y < -0.3; walls facing the camera have n_y > 0, the side wall |n_x| ~ 1), the
    NEAREST one with support next to the arm's foot (the floor beside the table is farther), its inliers in a band
    around the arm. 2026-12-02: the near half of the table (0.45-0.6 m, at the Kinect's near limit) reads tilted
    against the half next to the robot; only the robot's surroundings matter."""
    from scipy.ndimage import binary_dilation
    Pimg = cam_points(med)
    # 2026-12-02: a loose (8 mm) multi-plane RANSAC picked different slices of the slightly warped patch run to run
    # (camera height 50.9 vs 56.9 cm on identical frames). A tight 4 mm fit with many iterations, up-facing normals
    # only and depth < 0.75 m (the table next to the robot; floor / far walls excluded) repeats to ~1 mm / 0.1 deg.
    valid = (med > 0.3) & (med < 0.75)
    band = binary_dilation(union, iterations=35) & ~binary_dilation(union, iterations=3) & valid
    P = Pimg[band]
    if len(P) < 500:
        return band
    r = fit_plane(P, tol=0.004, iters=3000, rng=np.random.default_rng(0), accept=lambda n: n[1] < -0.6)
    if r is None or r[2].sum() < 500:
        return band
    n, dd, _ = r
    return band & (np.abs(Pimg @ n + dd) < 0.008)


def solve(poses, verbose=True, prior: "Calib | None" = None):
    """poses: [(q6, depth_m MIRRORED as delivered)] -> Calib, info dict.

    2026-12-02 findings on this rig: (1) silhouettes of the moving arm fix the view direction / heading / roll well but
    hardly the distance (sliding the camera 10 cm along its axis costs < 1 px); (2) the Kinect's table depth is good to
    ~1-2 cm in the workspace (ripples), while the printed arm reads a few cm too far. So: silhouettes (bias-free) +
    table depth (distance). Cost = mean chamfer px (half res) + table error in cm."""
    import cv2
    from scipy.optimize import minimize
    t0 = time.time()
    qs = [np.asarray(q, float) for q, _ in poses]
    ds = [unmirror(np.asarray(d, np.float64)) for _, d in poses]
    med = np.median(np.stack(ds), 0)
    real, union = _real_masks(ds, full_union=True)
    shape = real[0].shape
    S = table_pixels(med, union)
    S_rays, S_d = RAYS[S], med[S]
    if verbose:
        print(f"  selfcal: {int(S.sum())} table pixels around the robot", flush=True)

    def t_err(T):
        Rw = S_rays @ T[:3, :3].T
        t = (TABLE_Z_CAD - T[2, 3]) / np.where(np.abs(Rw[:, 2]) > 1e-6, Rw[:, 2], -1e-6)
        if np.mean(t > 0) < 0.9:
            return 0.2
        e = S_d - t
        return float(np.median(np.abs(e)))
    dts = [np.minimum(cv2.distanceTransform((~r).astype(np.uint8), cv2.DIST_L2, 3), 25.0) for r in real]
    cloud = arm_cloud()
    clouds = [cloud.moving_points(q, step=8) for q in qs]

    def sil_cost(T):
        sil = _sil(clouds, np.linalg.inv(T), shape)
        c = 0.0
        for s_, r, dt in zip(sil, real, dts):
            if s_.sum() < 20:
                return 50.0
            dm = np.minimum(cv2.distanceTransform((~s_).astype(np.uint8), cv2.DIST_L2, 3), 25.0)
            c += dt[s_].mean() + (dm[r].mean() if r.sum() else 25.0)
        return c / len(sil)

    # camera tilt + height from the table pixels next to the robot (a clean plane there: ~2.6 mm residual)
    Ps = cam_points(med)[S]
    cs = Ps.mean(0)
    n = np.linalg.svd(Ps - cs)[2][2]
    if n @ cs > 0:
        n = -n
    dd = float(-n @ cs)
    T1 = table_frame(n, dd)
    if verbose:
        print(f"  selfcal: table plane next to the robot: camera {dd * 100:.1f} cm above it", flush=True)

    def T_of(p):
        """p = (yaw, cx, cy[, rx, ry, dz]): heading and camera xy in the robot frame on top of the plane frame."""
        from scipy.spatial.transform import Rotation
        yaw, cxr, cyr = p[:3]
        rx, ry, dz = (p[3], p[4], p[5]) if len(p) > 3 else (0.0, 0.0, 0.0)
        T = np.eye(4)
        T[:3, :3] = rz(yaw) @ Rotation.from_rotvec([rx, ry, 0]).as_matrix() @ T1[:3, :3]
        T[:3, 3] = [cxr, cyr, dd + dz + TABLE_Z_CAD]
        return T

    f3 = lambda p: sil_cost(T_of(p))
    # 2026-12-02: the near-robot table error alone let a solve 15 cm off pass (workspace table error 60 mm, while the
    # previous calibration fitted the same frames to 8 mm) -> the whole-workspace table error is in the cost and the gate
    f6 = lambda p: sil_cost(T_of(p)) + 100.0 * t_err(T_of(p)) + 50.0 * table_err(T_of(p), med, step=6)
    grid = []
    if prior is not None:
        R12 = prior.T[:3, :3] @ T1[:3, :3].T
        grid.append((0.0, np.array([np.arctan2(R12[1, 0], R12[0, 0]), prior.T[0, 3], prior.T[1, 3]])))
    for yaw in np.deg2rad(np.arange(-60, 61, 5)):
        for cxr in np.arange(0.20, 0.95, 0.05):
            for cyr in np.arange(-0.45, 0.46, 0.05):
                p = np.array([yaw, cxr, cyr])
                Ti = np.linalg.inv(T_of(p))
                u, v, _ = _proj(np.array([[0.0, 0.0, 0.05], [0.2, 0.0, 0.0]]), Ti)
                if len(u) == 2 and (u >= 0).all() and (u < W_IMG / SCALE).all() and (v >= 0).all() and \
                        (v < H_IMG / SCALE).all():
                    grid.append((f3(p), p))
    grid.sort(key=lambda g: g[0])
    if verbose:
        print(f"  selfcal: heading/position grid {len(grid)} ({time.time() - t0:.0f} s) best {grid[0][0]:.1f} px",
              flush=True)
    best = (np.inf, None)
    for _, p0 in grid[:6]:
        r1 = minimize(f3, p0, method="Powell", options=dict(xtol=1e-4, ftol=1e-4, maxfev=600))
        r2 = minimize(f6, np.r_[r1.x, 0, 0, 0], method="Powell", options=dict(xtol=1e-4, ftol=1e-4, maxfev=1200))
        if r2.fun < best[0]:
            best = (float(r2.fun), r2.x)
    c, p = best
    T = T_of(p)
    s_px, t_e = sil_cost(T), t_err(T)
    t_ws = table_err(T, med)
    n_c = T[:3, :3].T @ np.array([0, 0, 1.0])                     # table normal in camera coords
    dd = float(T[2, 3] - TABLE_Z_CAD)
    cal = Calib(T=T, plane=(-n_c if n_c @ (T[:3, :3].T @ -T[:3, 3]) > 0 else n_c, dd), bias=0.03,
                resid_mm=t_e * 1000, n_pts=len(clouds[0]))
    cam = T[:3, 3]
    ok = s_px < 12.0 and t_e < 0.008 and t_ws < 0.015 and cam[0] > 0.15 and 0.2 < cam[2] < 1.2 and abs(p[3]) < 0.05 and \
        abs(p[4]) < 0.05 and abs(p[5]) < 0.02
    info = dict(ok=ok, camera_xyz=cam.round(3).tolist(), sil_px=round(s_px, 2), table_err_mm=round(t_e * 1000, 1), ws_table_err_mm=round(t_ws * 1000, 1),
                secs=round(time.time() - t0))
    if verbose:
        print(f"  selfcal: camera at ({cam[0] * 100:.1f}, {cam[1] * 100:.1f}, {cam[2] * 100:.1f}) cm, silhouette "
              f"{s_px:.2f} px, table depth error {t_e * 1000:.0f} mm (workspace {t_ws * 1000:.0f} mm) ({time.time() - t0:.0f} s) -> "
              f"{'OK' if ok else 'SUSPECT'}", flush=True)
    return cal, info


class MoveWatch:
    """Detects a moved camera: the reference frame's table and far background pixels must keep their depth."""

    def __init__(self, cal: Calib, depth_mirrored):
        self.cal = cal
        d = unmirror(np.asarray(depth_mirrored, np.float64))
        self.ref = d
        tp, Rw = table_depth(cal.T)
        X = cal.T[:3, 3] + Rw * np.where(np.isfinite(tp), tp, 0)[..., None]
        self.table = (d > 0) & np.isfinite(tp) & (np.abs(d - tp) < 0.025) & (X[..., 0] > 0.10) & \
            (X[..., 0] < 0.35) & (np.abs(X[..., 1]) < 0.22)
        Xd = cal.to_robot(cam_points(d))
        self.static = (d > 0) & (np.linalg.norm(Xd[..., :2], axis=-1) > 0.45)
        self.ref_edges = self._edges(d)

    def _edges(self, d):
        """Depth-edge image of the static scene (walls, frames, table edge), float32, arm region blanked."""
        import cv2
        z = np.where(d > 0, d, 0).astype(np.float32)
        z = cv2.medianBlur(z, 5)
        g = np.hypot(cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3))
        g = np.minimum(g, 0.3) * self.static_soft()
        return g * np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])).astype(np.float32)

    def static_soft(self):
        if not hasattr(self, "_ss"):
            import cv2
            self._ss = cv2.GaussianBlur(self.static.astype(np.float32), (0, 0), 3)
        return self._ss

    def shift_px(self, d):
        import cv2
        (dx, dy), resp = cv2.phaseCorrelate(self.ref_edges, self._edges(d))
        return float(np.hypot(dx, dy)), float(resp)

    def check(self, depth_mirrored):
        """-> (moved: bool, why: str). A 1 deg turn shifts the table depth by ~1 cm at 0.7 m; objects / the arm
        on the table change only a minority of its pixels."""
        d = unmirror(np.asarray(depth_mirrored, np.float64))
        why = []
        for name, m0, tol, frac_max in (("table", self.table, 0.008, 0.45), ("background", self.static, 0.025, 0.35)):
            m = m0 & (d > 0)
            if m.sum() < 0.3 * max(m0.sum(), 1):
                why.append(f"{name} mostly hidden")
                continue
            frac = float(np.mean(np.abs(d[m] - self.ref[m]) > tol))
            if frac > frac_max:
                why.append(f"{name} depth changed on {frac * 100:.0f} % of its pixels")
        sh, resp = self.shift_px(d)
        if sh > 1.5 and resp > 0.05:
            why.append(f"view shifted {sh:.1f} px")
        return bool(why), ", ".join(why)


# 2026-12-02: the Kinect block detectors (depth bumps, colour + Depth-Anything fill) were removed -- the scripted
# builder uses the wrist-camera survey; copies in kinect_selfcal.py.bak_dropblocks.
