"""Depth preprocessing shared by simulation, replay and hardware. RGB never enters here.

Input : native-resolution depth crop (the camera ROI) in metres, 0 = invalid.
        Real: libfreenect2 undistorted depth (mm, float) / 1000, cropped at CameraModel.roi.
        Sim : rendered ROI + KinectToFModel corruption.
Output: policy image (C, S, S) float32, S = roi.policy_size:
        ch0  metric depth relative to the reference depth of the stack-region centre, x10 (decimetres),
             0 where invalid;
        ch1  validity mask (cell has >= 50 % valid native pixels);
        ch2-4 (channels="depth_mask_xyz" only) robot-frame xyz back-projected with the ESTIMATED
             calibration, relative to the stack-region centre, x10.
Resampling: valid-weighted area average (invalid pixels never leak into neighbours as zeros).
"""
from __future__ import annotations

import cv2
import numpy as np

from .camera import CameraModel

PREPROCESS_VERSION = "pre_v1"


class DepthPreprocessor:
    def __init__(self, cam_est: CameraModel, out_size: int = 96, channels: str = "depth_mask",
                 ref_point=(0.185, 0.0, 0.03)):
        self.cam = cam_est
        self.S = out_size
        self.channels = channels
        self.ref = np.asarray(ref_point, float)
        _, z = cam_est.project(self.ref[None])
        self.z_ref = float(z[0])
        x0, y0, w, h = cam_est.roi
        self.crop_intr = cam_est.intr.crop(x0, y0, w, h)
        # back-projection rays for the resampled grid (pixel centres of each output cell)
        s = w / out_size
        u = (np.arange(out_size) + 0.5) * s - 0.5
        v = (np.arange(out_size) + 0.5) * (h / out_size) - 0.5
        uu, vv = np.meshgrid(u, v)
        self.rays = np.stack([(uu - self.crop_intr.cx) / self.crop_intr.fx,
                              (vv - self.crop_intr.cy) / self.crop_intr.fy, np.ones_like(uu)], -1)

    @property
    def n_channels(self) -> int:
        return 2 if self.channels == "depth_mask" else 5

    def settings(self) -> dict:
        return {"version": PREPROCESS_VERSION, "out_size": self.S, "channels": self.channels,
                "roi": list(self.cam.roi), "z_ref": self.z_ref, "resample": "valid-weighted INTER_AREA",
                "valid_threshold": 0.5}

    def crop_native(self, depth_native_m: np.ndarray) -> np.ndarray:
        x0, y0, w, h = self.cam.roi
        return depth_native_m[y0:y0 + h, x0:x0 + w]

    def __call__(self, depth_roi_m: np.ndarray) -> np.ndarray:
        d = depth_roi_m.astype(np.float32)
        valid = (d > 0).astype(np.float32)
        S = self.S
        num = cv2.resize(d * valid, (S, S), interpolation=cv2.INTER_AREA)
        den = cv2.resize(valid, (S, S), interpolation=cv2.INTER_AREA)
        mask = den >= 0.5
        z = np.where(mask, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
        rel = np.where(mask, np.clip((z - self.z_ref) * 10.0, -3.0, 3.0), 0.0)
        chans = [rel, mask.astype(np.float32)]
        if self.channels == "depth_mask_xyz":
            pc = self.rays * z[..., None]
            pr = pc @ self.cam.T_rc[:3, :3].T + self.cam.T_rc[:3, 3] - self.ref
            pr = np.where(mask[..., None], np.clip(pr * 10.0, -3, 3), 0.0)
            chans += [pr[..., 0], pr[..., 1], pr[..., 2]]
        return np.stack(chans).astype(np.float32)

    def height_map(self, depth_roi_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Robot-frame points of the native ROI (for perception/diagnostics, not a policy input)."""
        return self.cam.backproject(depth_roi_m, self.crop_intr), depth_roi_m > 0
