"""Depth-only perception used by the high-level sequencer, identical in simulation and on hardware.

It never reads simulator state. Inputs: corrupted/real native-ROI depth, the ESTIMATED calibration,
the stack-region definition (task goal), and measured proprioception (to ignore the gripper).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .preprocess import DepthPreprocessor


@dataclass
class StackLevelEstimator:
    pre: DepthPreprocessor
    level_h: float = 0.013
    radius: float = 0.020          # analyse points within this xy radius of the stack-region centre
    tol: float = 0.004             # |z - k*level_h| tolerance for a support plane
    min_points: int = 10           # horizontal-surface points that must lie on the top plane
    confirm_frames: int = 3        # hysteresis: a new level must persist this many frames
    max_level: int = 6
    level: int = 0
    _cand: int = 0
    _count: int = 0

    def reset(self):
        self.level, self._cand, self._count = 0, 0, 0

    def raw_level(self, depth_roi_m: np.ndarray, center_xy, tcp_xyz=None) -> tuple[int, float]:
        """Highest level k whose plane (local table height + k * 13 mm) has enough supporting points near the
        stack centre. Heights are measured relative to the table seen in a ring around the region, so table
        height/tilt and calibration offsets cancel. Side faces (visible from the oblique camera) spread over
        many heights and don't form a plane, so they are ignored. Returns (-1, 0) when occluded."""
        # only the pixels that can see the region (stack centre +/- 9 cm, heights 0-10 cm): ~4x faster
        x0, y0, x1, y1 = self._window(center_xy, depth_roi_m.shape)
        sub = depth_roi_m[y0:y1, x0:x1]
        ci = self.pre.crop_intr
        intr = type(ci)(ci.fx, ci.fy, ci.cx - x0, ci.cy - y0, x1 - x0, y1 - y0)
        pts = self.pre.cam.backproject(sub, intr)
        valid = sub > 0
        # keep horizontal surfaces only (normal within ~30 deg of vertical); side faces of the tower, which the
        # oblique camera sees, would otherwise outnumber the partly occluded top face
        b = 1
        P = np.where(valid[..., None], pts, np.nan)
        dx = np.full_like(P, np.nan)
        dy = np.full_like(P, np.nan)
        dx[:, b:-b] = P[:, 2 * b:] - P[:, :-2 * b]
        dy[b:-b] = P[2 * b:] - P[:-2 * b]
        n = np.cross(dx, dy)
        nz = np.abs(n[..., 2]) / (np.linalg.norm(n, axis=-1) + 1e-12)
        horiz = valid & np.isfinite(nz) & (nz > 0.8)
        p = pts[horiz]
        c = np.asarray(center_xy)
        r = np.linalg.norm(p[:, :2] - c[None], axis=1)
        if tcp_xyz is not None:               # drop points on/near the gripper (measured pose via FK)
            near = (np.linalg.norm(p[:, :2] - np.asarray(tcp_xyz)[None, :2], axis=1) < 0.03) & (p[:, 2] > tcp_xyz[2] - 0.02)
            p, r = p[~near], r[~near]
        ring = p[(r > 0.05) & (r < 0.09) & (np.abs(p[:, 2]) < 0.01), 2]
        if len(ring) > 30:                   # table height = histogram mode (loose blocks' sides don't bias it)
            h, e = np.histogram(ring, bins=np.arange(-0.01, 0.0101, 0.001))
            h = np.convolve(h, [1, 2, 1], "same")
            z_table = float(0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1]))
        else:
            z_table = 0.0
        z = p[r < self.radius, 2] - z_table
        if len(z) < self.min_points:
            return -1, 0.0
        counts = np.array([np.sum(np.abs(z - k * self.level_h) < self.tol) for k in range(self.max_level + 1)])
        if counts.max() < self.min_points:
            return -1, 0.0
        for k in range(self.max_level, -1, -1):  # highest horizontal plane with enough support
            if counts[k] >= self.min_points:
                return k, float(counts[k] / len(z))
        return -1, 0.0

    def _window(self, center_xy, shape):
        key = (id(self.pre.cam), round(float(center_xy[0]), 3), round(float(center_xy[1]), 3), shape)
        cache = self.__dict__.setdefault("_wcache", {})
        if key not in cache:
            c = np.asarray(center_xy, float)
            ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            ring = np.array([[c[0] + 0.095 * np.cos(a), c[1] + 0.095 * np.sin(a), z] for a in ang for z in (0.0, 0.1)])
            uv, _ = self.pre.cam.project(ring)
            uv -= np.array(self.pre.cam.roi[:2])
            h, w = shape
            x0, y0 = np.clip(np.floor(uv.min(0)).astype(int) - 2, 0, [w, h])
            x1, y1 = np.clip(np.ceil(uv.max(0)).astype(int) + 2, 0, [w, h])
            cache[key] = (int(x0), int(y0), int(x1), int(y1))
            if len(cache) > 256:
                cache.pop(next(iter(cache)))
        return cache[key]

    def update(self, depth_roi_m, center_xy, tcp_xyz=None) -> int:
        k, _ = self.raw_level(depth_roi_m, center_xy, tcp_xyz)
        if k < 0:
            return self.level                 # keep the last confirmed level while occluded
        if k == self._cand:
            self._count += 1
        else:
            self._cand, self._count = k, 1
        if self._count >= self.confirm_frames:
            self.level = k
        return self.level
