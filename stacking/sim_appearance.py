"""Simulator realism for the Depth-Anything pipeline (env(da=True)).

1. Kinect v2 saturation gaps. Measured on the real rig (scripts/diag/kinect_gap_analyze.py, 2026-11-26): on the
   white table the Kinect returns NO depth where the infrared return is strong -- surface close to the camera and
   seen nearly head-on (98 % missing at 20-25 deg incidence, ~50 % at 35-45 deg, ~0 beyond 55 deg). Logistic fit:
       P(gap) = sigmoid((ln(b * cos(theta) / d^2) - s0) / w),   s0 = 0.59, w = 0.25 for the white table (b = 1)
   b = surface brightness (IR albedo). Per episode: table brightness (sometimes matte -> no gaps), other surfaces,
   threshold jitter, a low-frequency spatial field (ragged blobs, like the real ones) and per-frame flicker.
2. Appearance randomization for the RGB renders that Depth Anything sees: table / block / wall / robot colours,
   light position, direction, intensity and ambient level.
"""
from __future__ import annotations

import cv2
import numpy as np

S0, W0 = 0.59, 0.25


def smooth_field(rng, shape, scale_px):
    f = rng.normal(size=shape).astype(np.float32)
    f = cv2.GaussianBlur(f, (0, 0), max(1.0, scale_px))
    return f / (f.std() + 1e-6)


class KinectGapModel:
    def __init__(self, rng: np.random.Generator, shape, enabled: bool = True):
        self.on = enabled
        self.rng = rng
        if not enabled:
            return
        u = rng.random()
        self.b_table = rng.uniform(0.15, 0.4) if u < 0.3 else rng.uniform(0.6, 1.8)   # 30 % matte tables
        self.b_other = rng.uniform(0.2, 0.9)          # robot plastic, wood, walls (the robot is white too)
        self.s0 = S0 + rng.normal(0, 0.15)
        # The pooled real fit (w = 0.25) mixes a SHARP per-pixel threshold with spatial variation of the surface
        # and illumination: real gaps are solid blobs with speckled rims, not salt-and-pepper. So: narrow per-pixel
        # width + a smooth field carrying most of the spread + small per-frame flicker (12 % of real table pixels
        # were intermittent).
        self.w = rng.uniform(0.04, 0.1)
        self.field = rng.uniform(0.15, 0.3) * smooth_field(rng, shape, rng.uniform(5, 14))
        self.flicker = rng.uniform(0.02, 0.06)

    def __call__(self, z: np.ndarray, K, T_wc: np.ndarray, table_z: float) -> np.ndarray:
        """z: z-depth (m) of a pinhole render with intrinsics K = (f, cx, cy) in pixels, camera->world T_wc
        (OpenCV axes: x right, y down, z forward). Returns z with saturated pixels set to 0 (invalid)."""
        if not self.on:
            return z
        f, cx, cy = K
        z = np.minimum(z, 5.0)                        # background beyond the far plane
        h, w = z.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        P = np.stack([(u - cx) / f * z, (v - cy) / f * z, z], -1)
        du = np.gradient(P, axis=1)
        dv = np.gradient(P, axis=0)
        n = np.cross(du, dv)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        d = np.linalg.norm(P, axis=-1)
        ray = P / (d[..., None] + 1e-9)
        cos = np.abs((n * ray).sum(-1))
        zw = (P * T_wc[2, :3].astype(np.float32)).sum(-1) + T_wc[2, 3]   # world height (avoids a spurious BLAS warning)
        b = np.where(zw < table_z + 0.003, self.b_table, self.b_other)
        s = np.log(np.maximum(b * cos / np.maximum(d, 0.1) ** 2, 1e-6)) + self.field \
            + self.rng.normal(0, self.flicker, z.shape)
        p = 1.0 / (1.0 + np.exp(-(s - self.s0) / self.w))
        gap = (self.rng.random(z.shape) < p) & (z > 0)
        out = z.copy()
        out[gap] = 0.0
        return out


def randomize_appearance(model, m0, ids, rng: np.random.Generator):
    """Per-episode colours and lighting for the RGB renders (no effect on physics or depth)."""
    m = model
    tab = rng.random()
    if tab < 0.45:
        c = rng.uniform(0.82, 0.98) * np.ones(3)               # white / off-white (like the real table)
    elif tab < 0.7:
        c = rng.uniform(0.35, 0.8) * np.ones(3)               # grey
    else:
        c = np.array([rng.uniform(0.45, 0.8), rng.uniform(0.3, 0.6), rng.uniform(0.15, 0.4)])   # wood / beige
    m.geom_rgba[ids.table_geom][:3] = np.clip(c + rng.normal(0, 0.03, 3), 0, 1)
    base = np.array([0.85, 0.7, 0.45]) * rng.uniform(0.75, 1.15)   # pine; per-block variation below
    for g in ids.block_geoms:
        m.geom_rgba[g][:3] = np.clip(base * rng.uniform(0.9, 1.1, 3), 0, 1)
    for g in ids.walls:
        m.geom_rgba[g][:3] = np.clip(rng.uniform(0.6, 0.95) * np.ones(3) + rng.normal(0, 0.04, 3), 0, 1)
    for i in range(m.nlight):
        m.light_pos[i] = m0.light_pos[i] + rng.uniform([-0.6, -0.6, -0.6], [0.6, 0.6, 0.3])
        tgt = np.array([0.2, 0.0, 0.0]) + rng.uniform(-0.15, 0.15, 3)
        dvec = tgt - m.light_pos[i]
        m.light_dir[i] = dvec / np.linalg.norm(dvec)
        m.light_diffuse[i] = rng.uniform(0.3, 1.0) * np.ones(3)
        m.light_ambient[i] = rng.uniform(0.1, 0.4) * np.ones(3)
        m.light_specular[i] = rng.uniform(0.0, 0.5) * np.ones(3)
    robot = [g for g in range(m.ngeom) if m.geom_type[g] == 7 and m.geom_group[g] == 1      # 7 = mesh
             and "wrist_cam" not in (m.geom(g).name or "")]
    if rng.random() < 0.8:                                     # the real arm is white printed plastic
        rc = rng.uniform(0.8, 0.97) * np.ones(3)
    else:
        rc = rng.uniform(0.2, 0.9, 3)
    for g in robot:
        m.geom_rgba[g][:3] = np.clip(rc + rng.normal(0, 0.02, 3), 0, 1)
    # Real rooms: soft, mostly diffuse light. The wrist camera sits a few cm from the jaws, so hard shadows and an
    # unlit jaw dominate its view (and Depth Anything turns hard shadow edges into phantom objects). Shadows only
    # in 25 % of episodes; strong ambient + headlight so close surfaces (white jaws) are lit like in the real room.
    for i in range(m.nlight):
        m.light_castshadow[i] = rng.random() < 0.25
    m.vis.headlight.ambient[:] = rng.uniform(0.25, 0.55)
    m.vis.headlight.diffuse[:] = rng.uniform(0.25, 0.6)


class WristCameraModel:
    """RGB degradations of the real wrist camera (HBV-W20217, fixed focus), applied to the wrist render that Depth
    Anything sees. Found 2026-11-29 on the real rig: at grasp range (2-3 cm to the block, jaws ~1 cm from the lens)
    the frames are defocused, noisy, warm-tinted under lamp light and lower in contrast than the sharp renders, and a
    policy trained only on sharp renders never closed the gripper on real frames although it was in position
    (scripts/diag/wrist_sim_vs_real.py). Per episode: defocus blur, sensor noise, exposure gain, gamma, white balance,
    JPEG quality; per frame: fresh noise. Disabled -> identity."""

    def __init__(self, rng: np.random.Generator, enabled: bool = True):
        self.rng, self.on = rng, enabled
        if not enabled:
            return
        self.blur = rng.uniform(1.0, 4.0) if rng.random() < 0.7 else rng.uniform(0.0, 1.0)   # px at 256 px
        self.noise = rng.uniform(0.0, 7.0)
        self.gain = rng.uniform(0.65, 1.25)
        self.gamma = rng.uniform(0.8, 1.35)
        self.contrast = rng.uniform(0.6, 1.05)               # flat, low-contrast frames are common on the rig
        warm = rng.uniform(-0.06, 0.18)                      # lamp light: red up, blue down
        self.wb = np.array([1 + warm, 1.0 + rng.normal(0, 0.03), 1 - warm], np.float32)
        self.jpeg = int(rng.uniform(45, 95)) if rng.random() < 0.6 else None

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 -> same."""
        if not self.on:
            return img
        x = img.astype(np.float32)
        if self.blur > 0.3:
            x = cv2.GaussianBlur(x, (0, 0), self.blur)
        m = x.mean()
        x = (x - m) * self.contrast + m
        x = 255.0 * np.power(np.clip(x * self.gain * self.wb / 255.0, 0, 1), self.gamma)
        if self.noise > 0.2:
            x = x + self.rng.normal(0, self.noise, x.shape).astype(np.float32)
        x = np.clip(x, 0, 255).astype(np.uint8)
        if self.jpeg is not None:
            ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg])
            if ok:
                x = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        return x
