"""Live wrist-camera depth for the hardware loop.

Frames come from scripts/diag/wristcam_web.py (Chrome streams the camera; macOS blocks camera access for this
process). A background thread fetches the newest JPEG, runs Depth Anything V2 (relative inverse depth) and
converts it with wrist.to_policy() -- the same normalisation the simulator uses. RGB stays inside this module:
only the normalised depth leaves it (plus a small RGB thumbnail for the human-facing log).
"""
from __future__ import annotations

import threading
import time
import urllib.request

import cv2
import numpy as np

from .wrist import to_policy

DA_REPO = {"small": "depth-anything/Depth-Anything-V2-Small-hf", "base": "depth-anything/Depth-Anything-V2-Base-hf",
           "large": "depth-anything/Depth-Anything-V2-Large-hf"}


class WristDepthStream:
    def __init__(self, S: int, url: str = "http://127.0.0.1:8650/latest.jpg", model: str = "small",
                 device: str | None = None, infer_px: int = 518):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(DA_REPO[model])
        self.net = AutoModelForDepthEstimation.from_pretrained(DA_REPO[model]).to(self.dev).eval()
        self.S, self.url, self.infer_px = S, url, infer_px
        self.latest = None                     # dict(obs, rel_inv, rgb_small, frame_time, done_time)
        self.lock = threading.Lock()
        self.run = True
        self.err = None
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _fetch(self):
        with urllib.request.urlopen(self.url, timeout=1.0) as r:
            t = float(r.headers.get("X-Frame-Time", "0"))
            buf = np.frombuffer(r.read(), np.uint8)
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), t

    def infer(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = self.proc(images=rgb, return_tensors="pt", size={"height": self.infer_px, "width": self.infer_px},
                      keep_aspect_ratio=True, ensure_multiple_of=14, do_resize=True)["pixel_values"].to(self.dev)
        with self.torch.no_grad():
            d = self.net(pixel_values=x).predicted_depth
            d = self.torch.nn.functional.interpolate(d[:, None], (h, w), mode="bilinear", align_corners=False)[0, 0]
        return d.float().cpu().numpy()          # relative inverse depth, larger = nearer

    def _loop(self):
        last_t = None
        while self.run:
            try:
                rgb, t = self._fetch()
                if t == last_t:
                    time.sleep(0.01); continue
                last_t = t
                rel = self.infer(rgb)
                out = {"obs": to_policy(rel, self.S), "rel_inv": rel, "rgb_small": cv2.resize(rgb, (160, 90)),
                       "brightness": float(rgb.mean()),
                       "frame_time": t, "done_time": time.time()}
                with self.lock:
                    self.latest = out
                self.err = None
            except Exception as e:  # noqa: BLE001
                self.err = repr(e)
                time.sleep(0.1)

    def get(self, max_age_s: float = 0.5) -> dict:
        t0 = time.time()
        while True:
            with self.lock:
                f = self.latest
            if f is not None and time.time() - f["frame_time"] <= max_age_s:
                return {**f, "age_s": time.time() - f["frame_time"]}
            if time.time() - t0 > 3.0:
                raise RuntimeError(f"no fresh wrist frame (last error: {self.err}; is the Chrome stream on?)")
            time.sleep(0.01)

    def close(self):
        self.run = False


class WristRGBStream:
    """Newest wrist RGB frame from the Chrome stream (no inference here: the Depth-Anything pipeline runs it in
    stacking/da_obs.DAProcessor, shared with the simulator)."""

    def __init__(self, url: str = "http://127.0.0.1:8650/latest.jpg"):
        self.url, self.latest, self.err, self.run = url, None, None, True
        self.n_same = 0
        self.lock = threading.Lock()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        last_t = None
        while self.run:
            try:
                with urllib.request.urlopen(self.url, timeout=1.0) as r:
                    t = float(r.headers.get("X-Frame-Time", "0"))
                    buf = np.frombuffer(r.read(), np.uint8)
                if t == last_t:
                    time.sleep(0.01); continue
                last_t = t
                rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                sig = cv2.resize(rgb, (32, 18), interpolation=cv2.INTER_AREA).astype(np.int16)
                prev = getattr(self, "_sig", None)
                same = prev is not None and int(np.abs(sig - prev).max()) == 0   # sensor noise never repeats
                self._sig = sig
                self.n_same = self.n_same + 1 if same else 0
                with self.lock:
                    self.latest = {"rgb": rgb, "frame_time": t, "brightness": float(rgb.mean()), "frozen": self.n_same}
                self.err = None
            except Exception as e:  # noqa: BLE001
                self.err = repr(e)
                time.sleep(0.1)

    def get(self, max_age_s: float = 0.5) -> dict:
        t0 = time.time()
        while True:
            with self.lock:
                f = self.latest
            if f is not None and time.time() - f["frame_time"] <= max_age_s:
                return {**f, "age_s": time.time() - f["frame_time"]}
            if time.time() - t0 > 3.0:
                raise RuntimeError(f"no fresh wrist frame (last error: {self.err}; is the Chrome stream on?)")
            time.sleep(0.01)

    def close(self):
        self.run = False
