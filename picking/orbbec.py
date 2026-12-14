"""Orbbec Gemini 305 wrist RGB-D camera model (Sim + Real-ready interface).

Models the close-range active stereo Orbbec Gemini 305 (min depth ~4 cm, ~68x54 deg FOV), including optional
stereo depth noise, edge dropouts, specular glint dropouts (shiny baubles), and zip-tie ("trytytka") mount offset
between the true physical camera pose and the robot's believed nominal mount pose.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import mujoco
import numpy as np


@dataclass
class OrbbecFrame:
    rgb: np.ndarray         # (H, W, 3) uint8 RGB
    depth_m: np.ndarray     # (H, W) float32 metric depth in metres (0 = invalid)
    K: np.ndarray           # (3, 3) intrinsics matrix (OpenCV convention)
    q6: np.ndarray          # (6,) measured arm + gripper joints at capture time
    cam_pos: np.ndarray     # (3,) believed camera origin in robot frame
    cam_R: np.ndarray       # (3, 3) believed OpenCV camera rotation in robot frame (cols = x, y, z)


class SimOrbbec305:
    """Simulated Orbbec Gemini 305 RGB-D wrist camera in MuJoCo."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, cam_name: str = "orbbec",
                 width: int = 320, height: int = 240,
                 min_depth_m: float = 0.04, max_depth_m: float = 1.0,
                 noise_sigma_m: float = 0.0006, edge_drop_grad_m: float = 0.018,
                 believed_offset_t: np.ndarray | None = None,
                 believed_offset_rotvec: np.ndarray | None = None,
                 seed: int = 0):
        self.m = model
        self.d = data
        self.cam_name = cam_name
        self.cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        self.width = int(width)
        self.height = int(height)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.noise_sigma_m = float(noise_sigma_m)
        self.edge_drop_grad_m = float(edge_drop_grad_m)
        self.rng = np.random.default_rng(seed)

        # Intrinsics from MuJoCo camera fovy
        fovy_rad = np.deg2rad(float(model.cam_fovy[self.cid]))
        fy = 0.5 * self.height / np.tan(0.5 * fovy_rad)
        fx = fy
        cx = (self.width - 1) * 0.5
        cy = (self.height - 1) * 0.5
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Optional uncalibrated mount error (simulating zip-tie / trytytka shift):
        # The true MuJoCo camera is rendered at its actual pose, while pose() reports the BELIEVED pose
        # (shifted by believed_offset) unless corrected by calibration.
        self.err_t = np.zeros(3) if believed_offset_t is None else np.asarray(believed_offset_t, float)
        if believed_offset_rotvec is not None and np.linalg.norm(believed_offset_rotvec) > 1e-9:
            self.err_R = cv2.Rodrigues(np.asarray(believed_offset_rotvec, np.float64))[0]
        else:
            self.err_R = np.eye(3)

        # Hand-eye mount correction (estimated online or loaded from calibration/orbbec/mount_correction.json)
        self.corr_t = np.zeros(3)
        self.corr_R = np.eye(3)

        self._rgb_renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self._rgb_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
        self._depth_renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self._depth_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
        self._depth_renderer.enable_depth_rendering()

    def close(self):
        self._rgb_renderer.close()
        self._depth_renderer.close()

    def true_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """True camera origin and OpenCV rotation (x right, y down, z forward) in robot world frame."""
        p = self.d.cam_xpos[self.cid].copy()
        R = self.d.cam_xmat[self.cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        return p, R

    def believed_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Camera pose as believed by the robot (true + uncalibrated zip-tie error + applied correction)."""
        p_true, R_true = self.true_pose()
        p_bel = p_true + R_true @ self.err_t
        R_bel = R_true @ self.err_R
        return p_bel + R_bel @ self.corr_t, R_bel @ self.corr_R

    def capture(self, q6: np.ndarray) -> OrbbecFrame:
        mujoco.mj_forward(self.m, self.d)
        self._rgb_renderer.update_scene(self.d, camera=self.cam_name)
        rgb = self._rgb_renderer.render().copy()

        self._depth_renderer.update_scene(self.d, camera=self.cam_name)
        depth = self._depth_renderer.render().copy().astype(np.float32)

        # Apply Orbbec Gemini 305 stereo depth realism: range limits, quadratic range noise, depth-edge dropout
        valid = np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        if self.edge_drop_grad_m > 0:
            gx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
            gy = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
            valid &= (gx < self.edge_drop_grad_m) & (gy < self.edge_drop_grad_m)

        if self.noise_sigma_m > 0:
            # Stereo depth noise scales roughly with z^2 (reference 0.25 m)
            sigma = self.noise_sigma_m * np.clip((depth / 0.25) ** 2, 0.25, 4.0)
            depth = depth + self.rng.normal(0.0, sigma).astype(np.float32)

        depth = np.where(valid, depth, 0.0).astype(np.float32)
        cam_pos, cam_R = self.believed_pose()
        return OrbbecFrame(rgb=rgb, depth_m=depth, K=self.K.copy(), q6=np.asarray(q6, float).copy(),
                           cam_pos=cam_pos, cam_R=cam_R)


def backproject_frame(frame: OrbbecFrame, stride: int = 1,
                      min_z_cam: float = 0.055, max_z_cam: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    """Backproject valid Orbbec depth pixels into robot-frame 3D points (N, 3) and RGB colors (N, 3)."""
    d = frame.depth_m[::stride, ::stride]
    rgb = frame.rgb[::stride, ::stride]
    h, w = d.shape
    u = np.arange(0, frame.depth_m.shape[1], stride, dtype=np.float64)
    v = np.arange(0, frame.depth_m.shape[0], stride, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)

    # Mask out pixels too close to the lens (captures the arm's own gripper tips/housing!)
    ok = (d >= min_z_cam) & (d <= max_z_cam)
    if not np.any(ok):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)

    z = d[ok].astype(np.float64)
    fx, fy = frame.K[0, 0], frame.K[1, 1]
    cx, cy = frame.K[0, 2], frame.K[1, 2]
    x = (uu[ok] - cx) / fx * z
    y = (vv[ok] - cy) / fy * z
    Pc = np.stack([x, y, z], axis=1)
    Pw = np.einsum("ij,kj->ik", Pc, frame.cam_R) + frame.cam_pos
    return Pw, rgb[ok]
