"""Wrist-camera block localisation for scripted grasps on the real arm (no learning).

The wrist camera is rigid on the gripper: its pose comes from the CAD model (stacking.scene, the same "wrist" camera the
simulator renders) driven by the measured joints, its intrinsics from calibration/wristcam/intrinsics.json. With the
table height known, every pixel of a wooden block's TOP face back-projects to a point on the plane z = block top.
Wood vs the white table is a colour threshold; the cream gripper jaws (same hue) are masked with a reference frame.

Frames of the CAD model ("raw" arm frame): the controller works in a frame shifted by +table_dz (config/hw_offsets.yaml),
where the table top is at z ~ 0 (simulator convention). Everything here returns CONTROLLER-frame coordinates.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8650/latest.jpg"


class StaleWristFrame(RuntimeError):
    pass


def grab(url: str = URL, n: int = 1, max_age_s: float = 2.0) -> np.ndarray:
    """Newest wrist JPEG (BGR). n > 1: wait for n distinct frames and return the last.
    Raises StaleWristFrame when the server's X-Frame-Time is older than max_age_s: on 2026-12-02 the camera was
    unplugged and the server kept serving one 9 h old frame -- a whole morning of runs planned off it."""
    last, out, t0 = None, None, time.time()
    k = 0
    while k < n and time.time() - t0 < 5:
        r = urllib.request.urlopen(url, timeout=2)
        b = r.read()
        ft = r.headers.get("X-Frame-Time")
        if ft is not None and time.time() - float(ft) > max_age_s:
            raise StaleWristFrame(f"wrist camera frame is {time.time() - float(ft):.0f} s old: camera unplugged or "
                                  f"its stream stalled (scripts/wristcam_server.py)")
        if b != last:
            last, k = b, k + 1
            out = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        time.sleep(0.03)
    if out is None or k < n:
        raise StaleWristFrame(f"wrist camera: only {k} of {n} new frames in 5 s")
    return out


class WristCam:
    def __init__(self, arm_model, table_dz: float, img_wh=(640, 360)):
        cal = json.loads((ROOT / "calibration/wristcam/intrinsics.json").read_text())
        s = img_wh[0] / cal["image_size"][0]
        self.K = np.array(cal["K"], float)
        self.K[:2] *= s
        self.dist = np.array(cal["dist"], float)
        self.wh = img_wh
        self.am = arm_model
        self.cid = mujoco.mj_name2id(arm_model.m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        self.dz = table_dz
        # mount correction from the hand-eye solve (scripts/diag/wrist_handeye_solve.py), camera frame
        self.R_corr, self.t_corr = np.eye(3), np.zeros(3)
        cf = ROOT / "calibration/wristcam/mount_correction.json"
        if cf.exists():
            c = json.loads(cf.read_text())
            self.set_correction(np.array(c["rotvec"]), np.array(c["t_m"]))

    def set_correction(self, rotvec, t):
        self.R_corr = cv2.Rodrigues(np.asarray(rotvec, np.float64))[0]
        self.t_corr = np.asarray(t, float)

    def pose(self, q6):
        """Camera position and OpenCV rotation (columns = cam x, y, z in the CONTROLLER frame)."""
        d = self.am.d
        d.qpos[self.am.ids.qadr_arm] = np.asarray(q6, float)[:len(self.am.ids.qadr_arm)]
        mujoco.mj_kinematics(self.am.m, d)
        mujoco.mj_camlight(self.am.m, d)
        p = d.cam_xpos[self.cid].copy()
        p[2] += self.dz
        R = d.cam_xmat[self.cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        return p + R @ self.t_corr, R @ self.R_corr

    def project(self, q6, X):
        p, R = self.pose(q6)
        Pc = (np.atleast_2d(X) - p) @ R
        uv, _ = cv2.projectPoints(Pc.astype(np.float64), np.zeros(3), np.zeros(3), self.K, self.dist)
        return uv.reshape(-1, 2), Pc[:, 2]

    def jaw_mask(self, q6, dilate=25):
        """Image mask of the gripper body and both jaws (CAD meshes projected at the measured joints; convex hull
        per mesh, so conservative)."""
        W, H = self.wh
        mask = np.zeros((H, W), np.uint8)
        am = self.am
        p, R = self.pose(q6)                     # also runs mj_kinematics for q6
        for g, v in am.moving:
            b = mujoco.mj_id2name(am.m, mujoco.mjtObj.mjOBJ_BODY, am.m.geom_bodyid[g]) or ""
            if not (b.startswith("gripper") or b.startswith("moving_jaw")):
                continue
            if (mujoco.mj_id2name(am.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("wrist_cam"):
                continue
            X = v @ am.d.geom_xmat[g].reshape(3, 3).T + am.d.geom_xpos[g]
            X = X + np.array([0.0, 0.0, self.dz])
            Pc = (X - p) @ R
            Pc = Pc[Pc[:, 2] > 0.05]      # nearer vertices: housing beside the lens, not in view
            if len(Pc) < 3:
                continue
            uv, _ = cv2.projectPoints(Pc.astype(np.float64), np.zeros(3), np.zeros(3), self.K, self.dist)
            uv = uv.reshape(-1, 2)
            for (u, v), z in zip(uv, Pc[:, 2]):
                if -50 <= u < W + 50 and -50 <= v < H + 50:
                    cv2.circle(mask, (int(u), int(v)), int(np.clip(0.004 * self.K[0, 0] / z, 3, 40)), 1, -1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        if dilate:
            mask = cv2.dilate(mask, np.ones((dilate, dilate), np.uint8))
        return mask

    def backproject(self, q6, uv, z_plane):
        """Pixels -> points on the horizontal plane z = z_plane (controller frame)."""
        p, R = self.pose(q6)
        n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        rays = np.c_[n, np.ones(len(n))] @ R.T
        s = (z_plane - p[2]) / rays[:, 2]
        return p + rays * s[:, None]


def wood_mask(bgr, jaw_mask=None):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    cand = (h >= 8) & (h <= 26) & (s >= 32) & (v >= 70)
    # the camera's auto exposure / white balance changes the wood saturation a lot between frames (43..120), and the
    # warm shadows next to blocks reach ~40: threshold relative to this frame's wood
    thr = max(32.0, 0.45 * float(np.percentile(s[cand], 80))) if cand.sum() > 500 else 32.0
    m = (cand & (s >= thr)).astype(np.uint8)
    if jaw_mask is not None:
        m[jaw_mask > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m


def jaw_mask_from(bgr):
    """Cream gripper parts in a reference frame taken over EMPTY table: wood-coloured blobs touching the bottom edge,
    dilated."""
    m = wood_mask(bgr)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    jm = np.zeros_like(m)
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if y + h >= bgr.shape[0] - 2 and a > 300:
            jm[lab == k] = 1
    return cv2.dilate(jm, np.ones((15, 15), np.uint8))


def blocks_in_view(wc: WristCam, q6, bgr, z_top, jaw_mask=None, min_px=400, roi=None):
    """Wood blobs -> (centre xy, long-axis yaw mod pi, length, width, pixel count, touches border), controller frame.
    The gripper (CAD projection) is masked out; blobs touching that mask count as 'border' (possibly cut)."""
    jm = wc.jaw_mask(q6) if jaw_mask is None else jaw_mask
    m = wood_mask(bgr, jm)
    vv, uu = np.nonzero(m)
    if len(uu):                                  # drop pixels that land on the robot base or off the table
        P = wc.backproject(q6, np.c_[uu, vv], z_top)
        bad = (np.hypot(P[:, 0], P[:, 1]) < 0.105) | (P[:, 0] < 0.08) | (P[:, 0] > 0.40) | (np.abs(P[:, 1]) > 0.25)
        if roi is not None:                      # (cx, cy, yaw, half_len, half_wid): keep only this rectangle
            cx, cy, ry, hl, hw = roi
            d = P[:, :2] - [cx, cy]
            a_ = d @ [np.cos(ry), np.sin(ry)]
            n_ = d @ [-np.sin(ry), np.cos(ry)]
            bad |= (np.abs(a_) > hl) | (np.abs(n_) > hw)
        m[vv[bad], uu[bad]] = 0
    # split touching blocks along strong edges (block outlines / shadow seams; grain and grooves stay below 80/200)
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    m[cv2.dilate(cv2.Canny(g, 80, 200), np.ones((3, 3), np.uint8)) > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    H, W = m.shape
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < min_px:
            continue
        vv, uu = np.nonzero(lab == k)
        Pall = wc.backproject(q6, np.c_[uu, vv], z_top)[:, :2]
        # area on the table (2 mm cells): a blob covering ~2+ block footprints is split into that many clusters
        cells = np.unique(np.floor(Pall / 0.002).astype(np.int64), axis=0)
        area = len(cells) * 4e-6
        parts = int(np.clip(round(area / 0.0021), 1, 4))     # 7.5 x 2.3 top + visible side ~ 21 cm^2
        if parts > 1:
            _, lbl, _ = cv2.kmeans(Pall.astype(np.float32), parts, None,
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4), 4,
                                   cv2.KMEANS_PP_CENTERS)
            groups = [(Pall[lbl.ravel() == j], uu[lbl.ravel() == j], vv[lbl.ravel() == j]) for j in range(parts)]
        else:
            groups = [(Pall, uu, vv)]
        for P, gu, gv in groups:
            if len(P) < 300:
                continue
            pm = np.zeros((H, W), np.uint8)
            pm[gv, gu] = 1
            out.extend(_fit_block(wc, q6, P, pm, jm, split=parts > 1))
    return out, m


def _fit_block(wc, q6, P, pm, jm, split=False):
    out = []
    H, W = pm.shape
    ys, xs = np.nonzero(pm)
    x, y, w, h, a = int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1), int(len(xs))
    if True:
        c = P.mean(0)
        ev, evec = np.linalg.eigh(np.cov((P - c).T))
        ax = evec[:, 1]
        yaw = float((np.arctan2(ax[1], ax[0]) + np.pi / 2) % np.pi - np.pi / 2)
        proj = (P - c) @ evec
        # unbiased top-face centre: side faces (seen obliquely, below the top plane) back-project TOWARD the camera, so
        # use the far long edge (always top face) minus half the true width, and the mid-point of the two ends
        cam_xy = wc.pose(q6)[0][:2]
        nrm = evec[:, 0] * (1.0 if float(np.dot(c - cam_xy, evec[:, 0])) > 0 else -1.0)
        sa, sn = (P - c) @ ax, (P - c) @ nrm
        far = float(np.percentile(sn, 97))
        mid = 0.5 * float(np.percentile(sa, 3) + np.percentile(sa, 97))
        xy_top = c + ax * mid + nrm * (far - 0.0115)
        ring = cv2.dilate(pm, np.ones((5, 5), np.uint8))
        border = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1 or bool((ring & jm).any())
        edge_pt = c + ax * mid + nrm * far          # far long edge, mid-length: a TOP-face point (for parallax)
        out.append(dict(xy=c, xy_top=xy_top, edge_pt=edge_pt, nrm=nrm, ax=ax, yaw=yaw, L=float(np.ptp(proj[:, 1])), W=float(np.ptp(proj[:, 0])), n=int(a),
                        border=bool(border), bbox=(int(x), int(y), int(w), int(h))))
    return out
