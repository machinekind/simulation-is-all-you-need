"""Session storage for Kinect (+ optional arm) recordings, shared by recorder, analysis, calibration,
replay and hardware evaluation logs.

Layout: data/kinect/<split>/<session_id>/
  meta.json            device info, driver config, intrinsics, protocol, operator notes, preprocessing
  chunk_00000.npz ...  arrays per frame: depth_mm (float32 HxW, 0 invalid, undistorted), ir, depth_timestamp,
                       depth_sequence, host_time, wall_time, q6 (URDF rad, NaN if no arm), q6_time, repeat, label
  rgb/                 optional JPEGs (human review only, never read by policy code)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import ROOT

DATA = ROOT / "data" / "kinect"
CHUNK = 30


class SessionWriter:
    def __init__(self, split: str, protocol: str, meta: dict, root: Path = DATA):
        sid = time.strftime("%Y%m%d_%H%M%S") + "_" + protocol
        self.dir = root / split / sid
        (self.dir / "rgb").mkdir(parents=True, exist_ok=True)
        self.meta = {"session_id": sid, "split": split, "protocol": protocol, "created": time.time(), **meta}
        self.buf: list[dict] = []
        self.n = 0
        self.chunks = 0
        self._write_meta()

    def _write_meta(self):
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1, default=str))

    def add(self, rec: dict, rgb: np.ndarray | None = None):
        if rgb is not None:
            import cv2
            cv2.imwrite(str(self.dir / "rgb" / f"{self.n:06d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.buf.append(rec)
        self.n += 1
        if len(self.buf) >= CHUNK:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        keys = self.buf[0].keys()
        arrs = {k: np.stack([np.asarray(r[k]) for r in self.buf]) for k in keys}
        np.savez_compressed(self.dir / f"chunk_{self.chunks:05d}.npz", **arrs)
        self.chunks += 1
        self.buf = []

    def close(self, **extra_meta):
        self.flush()
        self.meta.update(frames=self.n, closed=time.time(), **extra_meta)
        self._write_meta()
        return self.dir


class Session:
    def __init__(self, path: Path):
        self.dir = Path(path)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.chunks = sorted(self.dir.glob("chunk_*.npz"))

    def frames(self, keys=None):
        for c in self.chunks:
            z = np.load(c)
            ks = keys or z.files
            data = {k: z[k] for k in ks if k in z.files}
            for i in range(len(next(iter(data.values())))):
                yield {k: v[i] for k, v in data.items()}

    def array(self, key) -> np.ndarray:
        return np.concatenate([np.load(c)[key] for c in self.chunks])


def list_sessions(split: str | None = None, protocol: str | None = None, root: Path = DATA) -> list[Session]:
    out = []
    for m in sorted(root.glob("*/*/meta.json")):
        s = Session(m.parent)
        if split and s.meta["split"] != split:
            continue
        if protocol and s.meta["protocol"] != protocol:
            continue
        out.append(s)
    return out
