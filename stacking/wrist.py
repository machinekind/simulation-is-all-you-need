"""Wrist camera inverse-depth normalization for hardware inference."""
from __future__ import annotations

import cv2
import numpy as np


def normalize(inv: np.ndarray) -> np.ndarray:
    """Per-frame robust standardization of inverse depth: (x - median) / (p90 - p10). Larger = nearer."""
    x = inv.astype(np.float32)
    med = float(np.median(x))
    lo, hi = np.percentile(x, (10, 90))
    return np.clip((x - med) / max(float(hi - lo), 1e-6), -5.0, 5.0).astype(np.float32)


def to_policy(rel_inv: np.ndarray, S: int) -> np.ndarray:
    """Take the center square of a 16:9 inverse-depth map, resize to S x S, and normalize -> (1, S, S)."""
    h, w = rel_inv.shape
    x0 = (w - h) // 2
    sq = cv2.resize(rel_inv[:, x0:x0 + h].astype(np.float32), (S, S), interpolation=cv2.INTER_AREA)
    return normalize(sq)[None]
