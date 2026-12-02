"""Pinhole camera geometry shared by simulation, calibration and the real Kinect pipeline.

Frames:
  robot  : URDF base_link, metres. x forward, y left, z up.
  camera : OpenCV optical frame. x right, y down, z forward (depth = z, metres).
  T_rc   : 4x4 pose of the camera in the robot frame (p_robot = T_rc @ p_cam).
Kinect v2 depth (libfreenect2) is z-depth in mm on the undistorted 512x424 grid; 0 = invalid.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def look_at(position, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    p, t, u = (np.asarray(v, float) for v in (position, target, up))
    z = t - p
    z /= np.linalg.norm(z)
    x = np.cross(z, u)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = p
    return T


def rotvec_to_R(rv) -> np.ndarray:
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def perturb(T: np.ndarray, dpos, drot_rad) -> np.ndarray:
    out = T.copy()
    out[:3, :3] = rotvec_to_R(drot_rad) @ T[:3, :3]
    out[:3, 3] = T[:3, 3] + np.asarray(dpos)
    return out


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 512
    height: int = 424

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def crop(self, x0: int, y0: int, w: int, h: int) -> "Intrinsics":
        return Intrinsics(self.fx, self.fy, self.cx - x0, self.cy - y0, w, h)

    def scaled(self, s: float) -> "Intrinsics":
        return Intrinsics(self.fx * s, self.fy * s, self.cx, self.cy, self.width, self.height)


@dataclass
class CameraModel:
    intr: Intrinsics
    T_rc: np.ndarray
    roi: tuple[int, int, int, int] = field(default=(0, 0, 512, 424))  # x0, y0, w, h in native pixels

    @classmethod
    def from_config(cls, cfg: dict) -> "CameraModel":
        i = cfg["intrinsics"]
        dm = cfg["depth_mode"]
        intr = Intrinsics(i["fx"], i["fy"], i["cx"], i["cy"], dm["width"], dm["height"])
        ex = cfg["extrinsics"]
        if "T_rc" in ex:
            T = np.asarray(ex["T_rc"], float)
        else:
            T = look_at(ex["position_m"], ex["look_at_m"])
        cam = cls(intr, T)
        manual = cfg.get("roi", {}).get("native_roi_manual")
        cam.roi = tuple(int(v) for v in manual) if manual else cam.workspace_roi(cfg["roi"]["workspace_box_m"])
        return cam

    def project(self, p_robot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Robot-frame points (N,3) -> native pixel coords (N,2) and depth z (N,)."""
        T_cr = np.linalg.inv(self.T_rc)
        pc = (T_cr[:3, :3] @ np.atleast_2d(p_robot).T).T + T_cr[:3, 3]
        uv = np.stack([self.intr.fx * pc[:, 0] / pc[:, 2] + self.intr.cx,
                       self.intr.fy * pc[:, 1] / pc[:, 2] + self.intr.cy], axis=1)
        return uv, pc[:, 2]

    def workspace_roi(self, box: dict, pad: int = 4) -> tuple[int, int, int, int]:
        """Smallest square native-pixel window containing the workspace box corners."""
        xs, ys, zs = box["x"], box["y"], box["z"]
        corners = np.array([[x, y, z] for x in xs for y in ys for z in zs])
        uv, _ = self.project(corners)
        u0, v0 = np.floor(uv.min(0)).astype(int) - pad
        u1, v1 = np.ceil(uv.max(0)).astype(int) + pad
        side = int(max(u1 - u0, v1 - v0))
        side += side % 2
        cu, cv = (u0 + u1) // 2, (v0 + v1) // 2
        x0 = int(np.clip(cu - side // 2, 0, max(0, self.intr.width - side)))
        y0 = int(np.clip(cv - side // 2, 0, max(0, self.intr.height - side)))
        return x0, y0, min(side, self.intr.width), min(side, self.intr.height)

    def backproject(self, depth_m: np.ndarray, intr: Intrinsics | None = None) -> np.ndarray:
        """Depth image (H,W) metres -> robot-frame points (H,W,3); invalid pixels -> NaN."""
        intr = intr or self.intr
        h, w = depth_m.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = np.where(depth_m > 0, depth_m, np.nan)
        pc = np.stack([(u - intr.cx) / intr.fx * z, (v - intr.cy) / intr.fy * z, z], axis=-1)
        return pc @ self.T_rc[:3, :3].T + self.T_rc[:3, 3]

    def info_vector(self) -> np.ndarray:
        """Camera information given to the policy: crop intrinsics + the ESTIMATED extrinsic (12 + 4)."""
        x0, y0, w, h = self.roi
        ci = self.intr.crop(x0, y0, w, h)
        return np.concatenate([[ci.fx / w, ci.fy / h, ci.cx / w, ci.cy / h],
                               self.T_rc[:3, :3].reshape(-1), self.T_rc[:3, 3]]).astype(np.float32)
