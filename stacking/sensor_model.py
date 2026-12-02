"""Kinect v2 (time-of-flight) depth corruption, applied to clean rendered z-depth at NATIVE resolution,
before the same preprocessing used on real frames (stacking/preprocess.py).

Not a stereo model: noise grows ~quadratically with range (sigma = a + b z^2), invalid pixels come in
connected blobs and at depth discontinuities (libfreenect2's edge-aware filter), surviving edge pixels
can be "flying" (mixed fg/bg), and concave corners read slightly too far (multipath approximation).
Per-episode parameters persist; per-frame noise is temporally correlated (AR(1)).
All magnitudes come from config/randomization_v1.yaml (`sensor`), provisional until fitted.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import load, nominal, sample


def _smooth_noise(rng, shape, sigma_px: float) -> np.ndarray:
    n = rng.standard_normal(shape).astype(np.float32)
    if sigma_px > 0.3:
        k = int(2 * round(3 * sigma_px) + 1)
        n = cv2.GaussianBlur(n, (k, k), sigma_px)
        n /= n.std() + 1e-8
    return n


class KinectToFModel:
    def __init__(self, shape: tuple[int, int], rng: np.random.Generator, enabled: bool = True,
                 magnitude: float = 1.0, cfg: dict | None = None):
        self.shape, self.rng, self.enabled, self.mag = shape, rng, enabled, magnitude
        self.cfg = (cfg or load("randomization_v1"))["sensor"]
        self.reset()

    def _p(self, key):
        spec = self.cfg[key]
        return float(sample(spec, self.rng)) if self.enabled else float(nominal(spec))

    def reset(self):
        c, h_w = self.cfg, self.shape
        p = self._p
        self.scale = 1.0 + self.mag * (p("depth_scale") - 1.0)
        self.offset = self.mag * p("depth_offset_m")
        amp, sc = self.mag * p("bias_field_amp_m"), p("bias_field_scale_px")
        self.bias = (amp * _smooth_noise(self.rng, h_w, sc / 3)).astype(np.float32) if self.enabled else 0.0
        self.warm = self.mag * self.rng.uniform(0, 0.002) if self.enabled else 0.0
        self.tau = p("bias_drift_tau_s")
        self.a, self.b = self.mag * p("noise_a_m"), self.mag * p("noise_b_per_m")
        self.rho, self.sig_s = p("noise_ar1_rho"), p("noise_spatial_sigma_px")
        self.patch_rate = self.mag * p("invalid_patch_rate")
        self.patch_sc, self.patch_persist = p("invalid_patch_scale_px"), p("invalid_patch_persist")
        self.edge_p, self.edge_jump = p("edge_invalid_prob"), p("edge_jump_m")
        self.fly_p = self.mag * p("flying_pixel_prob")
        self.mp_gain, self.mp_r = self.mag * p("multipath_gain"), int(round(p("multipath_radius_px")))
        self.zmin, self.zmax = c["min_range_m"]["value"], c["max_range_m"]["value"]
        self.noise = np.zeros(h_w, np.float32)
        self.patch_field = _smooth_noise(self.rng, h_w, self.patch_sc)
        self.t = 0.0

    def params(self) -> dict:
        return {k: (float(v) if np.isscalar(v) else None) for k, v in vars(self).items()
                if k not in ("rng", "cfg", "noise", "patch_field", "bias", "shape")}

    def __call__(self, depth: np.ndarray, dt: float = 0.1) -> np.ndarray:
        """Clean z-depth (m, >0) -> corrupted depth (m), 0 = invalid."""
        d = depth.astype(np.float32)
        valid = d > 0
        self.t += dt
        if not self.enabled:
            out = d.copy()
            out[(out < self.zmin) | (out > self.zmax)] = 0
            return out
        rng = self.rng
        # depth discontinuities (computed on clean depth)
        k3 = np.ones((3, 3), np.uint8)
        dmin, dmax = cv2.erode(d, k3), cv2.dilate(d, k3)
        # true discontinuities only: second difference along x or y. The old max-min test also fired on smooth
        # surfaces seen at a grazing angle (far table: ~1 cm per pixel), blanking 75-90% of them; the real
        # Kinect keeps those (measured 2026-11-25: 0.5% invalid on smooth surfaces, 1.6% near real edges)
        sd = np.zeros_like(d)
        sd[:, 1:-1] = np.abs(d[:, 2:] + d[:, :-2] - 2 * d[:, 1:-1])
        sd[1:-1, :] = np.maximum(sd[1:-1, :], np.abs(d[2:, :] + d[:-2, :] - 2 * d[1:-1, :]))
        edge = cv2.dilate((sd > self.edge_jump).astype(np.uint8), k3) > 0
        # multipath-like bias near concave corners: closer surfaces within radius r push range out
        if self.mp_gain > 0 and self.mp_r > 0:
            kr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.mp_r + 1,) * 2)
            step = np.clip(d - cv2.erode(d, kr), 0, 0.03)
            d = d + self.mp_gain * step
        # systematic: scale, offset, warm-up drift, smooth spatial bias
        d = d * self.scale + self.offset + self.warm * np.exp(-self.t / self.tau) + self.bias
        # temporally correlated, spatially correlated range-dependent noise
        eps = _smooth_noise(rng, self.shape, self.sig_s)
        self.noise = self.rho * self.noise + np.sqrt(1 - self.rho ** 2) * eps
        d = d + (self.a + self.b * d * d) * self.noise
        # flying pixels on surviving edges: mix foreground and background depth
        fly = edge & (rng.random(self.shape) < self.fly_p)
        if fly.any():
            w = rng.random(int(fly.sum())).astype(np.float32)
            d[fly] = w * dmin[fly] + (1 - w) * dmax[fly]
        out = d
        inval = ~valid | (edge & (rng.random(self.shape) < self.edge_p))
        # connected invalid blobs that persist across frames
        if self.patch_rate > 0:
            new = _smooth_noise(rng, self.shape, self.patch_sc)
            pp = self.patch_persist
            self.patch_field = pp * self.patch_field + np.sqrt(1 - pp ** 2) * new
            thr = np.quantile(self.patch_field, 1 - self.patch_rate)
            inval |= self.patch_field > thr
        inval |= (out < self.zmin) | (out > self.zmax)
        out = np.where(inval, 0, out).astype(np.float32)
        return out
