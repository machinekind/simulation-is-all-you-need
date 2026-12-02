"""Wrist camera depth: one code path for simulation and hardware.

Hardware: HBV-W20217 RGB frame -> Depth Anything V2 (relative inverse depth, unknown scale AND offset) ->
          to_policy(): centre square crop of the frame -> S x S -> normalise.
Sim:      rendered metric depth -> inverse depth -> lens remap (random FOV, principal point, distortion) ->
          EstimatorNoise (what a monocular network gets wrong) -> normalise.
normalize() is invariant to any positive affine transform of inverse depth, so the policy never needs the
network's scale or the camera's calibration. RGB never reaches the policy: only this normalised depth does.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import sample

RENDER_MARGIN = 1.25      # sim renders a wider pinhole view than the target lens, then remaps


def normalize(inv: np.ndarray) -> np.ndarray:
    """Per-frame robust standardisation of inverse depth: (x - median) / (p90 - p10). Larger = nearer."""
    x = inv.astype(np.float32)
    med = float(np.median(x))
    lo, hi = np.percentile(x, (10, 90))
    return np.clip((x - med) / max(float(hi - lo), 1e-6), -5.0, 5.0).astype(np.float32)


def to_policy(rel_inv: np.ndarray, S: int) -> np.ndarray:
    """Hardware path. rel_inv: H x W relative inverse depth (e.g. Depth Anything output, larger = nearer) of the
    full 16:9 wrist frame. Takes the centre square (full height), resizes to S x S, normalises. (1, S, S)."""
    h, w = rel_inv.shape
    x0 = (w - h) // 2
    sq = cv2.resize(rel_inv[:, x0:x0 + h].astype(np.float32), (S, S), interpolation=cv2.INTER_AREA)
    return normalize(sq)[None]


def vfov_from_hfov(hfov_deg: float, aspect: float = 16 / 9) -> float:
    """Vertical FOV of a 16:9 sensor = the FOV of its centre-square crop."""
    return float(np.degrees(2 * np.arctan(np.tan(np.radians(hfov_deg) / 2) / aspect)))


class LensRemap:
    """Maps a square pinhole render (fovy = render_fovy, size R) to the S x S centre-square crop of a camera
    with vertical FOV vfov, principal-point offset (fraction of S) and radial distortion k1."""

    def __init__(self, R: int, S: int, vfov_deg: float, offset_frac=(0.0, 0.0), k1: float = 0.0):
        self.render_fovy = min(150.0, vfov_deg * RENDER_MARGIN)
        f_out = (S / 2) / np.tan(np.radians(vfov_deg) / 2)
        f_r = (R / 2) / np.tan(np.radians(self.render_fovy) / 2)
        c = S / 2 - 0.5 + np.asarray(offset_frac) * S
        u, v = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
        xd, yd = (u - c[0]) / f_out, (v - c[1]) / f_out
        xu, yu = xd, yd
        for _ in range(4):                       # invert x_d = x_u (1 + k1 r_u^2) by fixed-point iteration
            ru2 = xu ** 2 + yu ** 2
            xu, yu = xd / (1 + k1 * ru2), yd / (1 + k1 * ru2)
        self.mapx = (xu * f_r + R / 2 - 0.5).astype(np.float32)
        self.mapy = (yu * f_r + R / 2 - 0.5).astype(np.float32)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        return cv2.remap(img, self.mapx, self.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class EstimatorNoise:
    """Monocular-depth error model, applied to inverse depth before normalisation. Per episode: non-affine
    gamma, warp amplitude, edge blur, pixel noise. Per frame: a smooth low-frequency warp with AR(1) memory."""

    def __init__(self, S: int, rng: np.random.Generator, cfg: dict, enabled: bool = True):
        self.S, self.rng, self.on = S, rng, enabled
        e = cfg["estimator"]
        self.gamma = float(sample(e["gamma"], rng)) if enabled else 1.0
        self.amp = float(sample(e["lowfreq_amp"], rng)) if enabled else 0.0
        self.persist = float(sample(e["lowfreq_persist"], rng))
        self.blur = float(sample(e["edge_blur_px"], rng)) if enabled else 0.0
        self.pix = float(sample(e["pixel_noise"], rng)) if enabled else 0.0
        self.field = None

    def __call__(self, inv: np.ndarray) -> np.ndarray:
        if not self.on:
            return inv
        med = float(np.median(inv))
        x = med * np.power(np.maximum(inv / med, 1e-3), self.gamma)
        lo, hi = np.percentile(x, (10, 90))
        spread = max(float(hi - lo), 1e-6)
        g = self.rng.normal(0, 1, (4, 4)).astype(np.float32)
        self.field = g if self.field is None else self.persist * self.field + np.sqrt(1 - self.persist ** 2) * g
        warp = cv2.resize(self.field, (self.S, self.S), interpolation=cv2.INTER_CUBIC)
        x = x + self.amp * spread * warp
        if self.blur > 0.05:
            x = cv2.GaussianBlur(x, (0, 0), self.blur)
        if self.pix > 0:
            x = x + self.pix * spread * self.rng.normal(0, 1, x.shape).astype(np.float32)
        return x.astype(np.float32)
