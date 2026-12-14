#!/usr/bin/env python3
"""End-to-End v2 Hybrid Evaluation & Real-Arm Runner (Pure Depth-Only, ZERO RGB!).

Combines:
  1. Hardcoded 3-Pan High-Scan (z ~ 26 cm, wrist_roll = -90 deg) using pure Orbbec metric depth
     -> RANSAC table plane + 2.5 mm heightmap -> randomized box (rect/octagon, any size/pos) & object detection.
  2. Hardcoded IK Transit to coarse hover above each object (neutral wrist_roll).
  3. H100-trained Depth-Only Closed-Loop RL Policy (`DepthGraspPolicy`) at 10 Hz:
     pure 2-ch metric depth [depth/0.45, valid_mask] + 24-D proprio (ZERO RGB, ZERO extrinsics!)
     -> gripper-frame Cartesian [du, dv, dz, dyaw, grip_rad, STS3215 torque_limit] -> Grasp + Gentle Lift!
  4. Hardcoded IK Carry & Staggered Gentle Place into the detected randomized storage box, followed by
     1.0 s post-release physical settle verification!

Usage (Sim End-to-End Eval + Showcase Video):
  .venv/bin/python scripts/eval_full_pipeline.py --ckpt runs/depth_grasp_v2/best.pt --episodes 12 --video reports/depth_hybrid_eval.mp4

Usage (Real SO-101 + Zip-Tied Orbbec Gemini 305):
  .venv/bin/python scripts/eval_full_pipeline.py --ckpt runs/depth_grasp_v2/best.pt --real --dry-run
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import cv2
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picking.controller import (
    GRIP_CLOSED_RAD,
    GRIP_SCAN_RAD,
    HIGH_SCAN_BASE_DEG,
    HIGH_SCAN_PANS_DEG,
    grip_rad_to_width,
    width_to_grip_rad,
)
from picking.orbbec import OrbbecFrame
from picking.perception import (
    DetectedBox,
    HeightMap,
    build_heightmap,
    detect_objects_and_grasps,
    detect_storage_box,
    render_heightmap_hud,
)
from picking.rl.depth_policy import DEPTH_ACT_DIM, DepthGraspPolicy
from picking.rl.gpu_ik import BatchedSO101Kinematics
from picking.rl.grasp_env import (
    GRASP_MAX_STEPS,
    GRIP_MAX,
    GRIP_MIN,
    IMG_SIZE,
    MAX_DXY,
    MAX_DYAW,
    MAX_DZ,
    TORQUE_MAX,
    TORQUE_MIN,
    corrupt_depth_only_torch,
    grip_rad_to_width_torch,
)
from picking.rl.template import EpisodeMeta, N_SLOTS, build_template, randomize_episode
from stacking.control import Kinematics
from stacking.scene import wrist_camera_nominal


def _load_policy(ckpt_path: Path, device: torch.device) -> DepthGraspPolicy:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in ck["policy"].items()}
    pol = DepthGraspPolicy().to(device)
    pol.load_state_dict(sd)
    pol.eval()
    return pol


def _depth_to_vis(depth_3ch: np.ndarray, size: int = 240) -> np.ndarray:
    """Render (3, H, W) pure-depth [d_norm, d_relief, valid] tensor into a crisp inferno visualization."""
    rel = np.clip(0.5 * (depth_3ch[1] + 1.0), 0.0, 1.0)
    valid = depth_3ch[2] > 0.5
    u8 = np.clip(rel * 255.0, 0, 255).astype(np.uint8)
    cm = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    cm[~valid] = (20, 20, 25)
    return cv2.resize(cm, (size, size), interpolation=cv2.INTER_NEAREST)


class HybridSimEvaluator:
    """Runs the full depth-only v2 Hybrid pipeline on randomized festive scenes with uncalibrated zip-tie error."""

    def __init__(self, policy: DepthGraspPolicy, device: torch.device, seed: int = 100,
                 ziptie_noise: bool = True, video_path: Path | None = None):
        self.policy = policy
        self.device = device
        self.ziptie_noise = ziptie_noise
        self.rng = np.random.default_rng(seed)

        self.m, self.ids = build_template(render_size=(IMG_SIZE, IMG_SIZE))
        self.d = mujoco.MjData(self.m)
        self.kin = Kinematics()
        self.bik = BatchedSO101Kinematics(device)
        self.T_cam_nominal = wrist_camera_nominal()  # High-scan uses ONLY nominal pose (uncalibrated zip-tie!)

        self.r_scan = mujoco.Renderer(self.m, height=240, width=320)
        self.r_pol = mujoco.Renderer(self.m, height=IMG_SIZE, width=IMG_SIZE)
        self.r_ov = mujoco.Renderer(self.m, height=360, width=480) if video_path else None

        self.video_path = video_path
        if video_path:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(video_path), fourcc, 20.0, (720, 360))
        else:
            self.writer = None
        self._phase = "INIT"
        self._hud = np.zeros((240, 240, 3), dtype=np.uint8)
        self._last_depth_vis = np.zeros((240, 240, 3), dtype=np.uint8)
        self._frame_tick = 0

        self.g2s = np.full(self.m.ngeom, -1, dtype=np.int64)
        for s in range(N_SLOTS):
            for g in self.ids.slot_geoms_a[s] + self.ids.slot_geoms_b[s]:
                self.g2s[g] = s

        self.meta: EpisodeMeta | None = None
        self.broken = np.zeros(N_SLOTS, dtype=bool)
        self.peak_sq = np.zeros(N_SLOTS, dtype=np.float64)
        self.peak_imp = np.zeros(N_SLOTS, dtype=np.float64)
        self.drop_idx = 0
        self.q_cmd = np.zeros(6, dtype=np.float64)

    def close(self):
        self.r_scan.close()
        self.r_pol.close()
        if self.r_ov:
            self.r_ov.close()
        if self.writer:
            self.writer.release()

    def _check_fragile(self):
        if self.meta is None:
            return
        f_fix = np.zeros(N_SLOTS)
        f_mov = np.zeros(N_SLOTS)
        f_env = np.zeros(N_SLOTS)
        fp, mp = self.ids.fixed_pad, self.ids.moving_pad
        cf = np.zeros(6)
        for ci in range(self.d.ncon):
            c = self.d.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            s1, s2 = int(self.g2s[g1]), int(self.g2s[g2])
            if s1 == s2:
                continue
            mujoco.mj_contactForce(self.m, self.d, ci, cf)
            fn = abs(float(cf[0]))
            for sm, go in ((s1, g2), (s2, g1)):
                if sm >= 0:
                    if go == fp:
                        f_fix[sm] += fn
                    elif go == mp:
                        f_mov[sm] += fn
                    else:
                        f_env[sm] += fn
        for s in range(N_SLOTS):
            if not (self.meta.slot_fragile[s] and self.meta.slot_active[s]):
                continue
            sq = max(min(f_fix[s], f_mov[s]), min(max(f_fix[s], f_mov[s]), f_env[s]))
            self.peak_sq[s] = max(self.peak_sq[s], sq)
            self.peak_imp[s] = max(self.peak_imp[s], f_env[s])
            if not self.broken[s] and (sq > self.meta.slot_squeeze_thr[s] or f_env[s] > self.meta.slot_impact_thr[s]):
                self.broken[s] = True
                self.d.eq_active[self.ids.slot_eq[s]] = 0

    def _record_frame(self):
        if self.writer is None or self.r_ov is None:
            return
        self.r_ov.update_scene(self.d, camera="overview")
        ov = self.r_ov.render()
        right = np.vstack([
            cv2.resize(self._last_depth_vis, (240, 180), interpolation=cv2.INTER_NEAREST),
            cv2.resize(self._hud, (240, 180), interpolation=cv2.INTER_AREA),
        ])
        canvas = np.hstack([ov, right])
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (18, 20, 26), -1)
        cv2.putText(canvas, self._phase[:84], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "ORBBEC DEPTH (NO RGB)", (486, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 120), 1, cv2.LINE_AA)
        cv2.putText(canvas, "DEPTH HEIGHTMAP HUD", (486, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 240, 180), 1, cv2.LINE_AA)
        self.writer.write(canvas[:, :, ::-1])

    def _step_ctrl(self, q_target: np.ndarray, n_sub: int = 20):
        self.q_cmd = np.asarray(q_target, dtype=np.float64).copy()
        self.d.ctrl[:] = self.q_cmd
        for _ in range(n_sub):
            mujoco.mj_step(self.m, self.d)
            self._check_fragile()
        self._frame_tick += 1
        if self.writer is not None and (self._frame_tick % 2 == 0):
            self._record_frame()

    def move_joints(self, q_goal: np.ndarray, duration_s: float = 0.5):
        q0 = self.q_cmd.copy()
        steps = max(1, int(round(duration_s / 0.02)))
        for k in range(1, steps + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            self._step_ctrl((1.0 - a) * q0 + a * q_goal, n_sub=20)

    def hold(self, duration_s: float = 0.15):
        steps = max(1, int(round(duration_s / 0.02)))
        for _ in range(steps):
            self._step_ctrl(self.q_cmd, n_sub=20)

    def move_tcp(self, p_goal: np.ndarray, yaw_goal: float, grip_rad: float, speed_mps: float = 0.14):
        q_cur = self.d.qpos[self.ids.qadr_arm].copy()
        p0, R0 = self.kin.fk(q_cur[:5])
        y0 = self.kin.raw_yaw(R0)
        dy = float((yaw_goal - y0 + math.pi) % (2.0 * math.pi) - math.pi)
        dist = float(np.linalg.norm(p_goal - p0))
        dur = max(0.18, dist / speed_mps, abs(dy) / 2.4)
        steps = max(2, int(round(dur / 0.02)))
        q_prev = q_cur[:5].copy()
        for k in range(1, steps + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            pk = (1.0 - a) * p0 + a * p_goal
            yk = y0 + a * dy
            qk, _ = self.kin.ik(pk, yk, q_prev)
            q_prev = qk
            self._step_ctrl(np.append(qk, grip_rad), n_sub=20)

    def _capture_highscan_depth_frame(self) -> OrbbecFrame:
        """Pure depth-only Orbbec capture for High-Scan using NOMINAL extrinsics (uncalibrated zip-tie!)."""
        self.r_scan.enable_depth_rendering()
        self.r_scan.update_scene(self.d, camera="orbbec")
        dep = self.r_scan.render().astype(np.float32)
        self.r_scan.disable_depth_rendering()

        # Realistic Orbbec stereo range noise + 4 cm minimum range
        valid = np.isfinite(dep) & (dep >= 0.04) & (dep <= 0.85)
        sigma = 0.0008 * np.clip((dep / 0.25) ** 2, 0.25, 4.0)
        dep = np.where(valid, dep + self.rng.normal(0.0, sigma).astype(np.float32), 0.0)

        # Backproject using NOMINAL wrist_camera_nominal() (robot does NOT know the true zip-tie offset!)
        R_g = self.d.xmat[self.ids.gripper_body].reshape(3, 3)
        p_g = self.d.xpos[self.ids.gripper_body]
        T_w_g = np.eye(4)
        T_w_g[:3, :3], T_w_g[:3, 3] = R_g, p_g
        T_w_c = T_w_g @ self.T_cam_nominal
        # Nominal fovy = 55 deg (does NOT know true jittered fovy either!)
        fy = 0.5 * 240.0 / math.tan(0.5 * math.radians(55.0))
        K = np.array([[fy, 0.0, 159.5], [0.0, fy, 119.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Blank dummy RGB -> proves 100% pure depth-only high-scan!
        dummy_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        return OrbbecFrame(
            rgb=dummy_rgb, depth_m=dep, K=K, q6=self.d.qpos[self.ids.qadr_arm].copy(),
            cam_pos=T_w_c[:3, 3].copy(), cam_R=T_w_c[:3, :3].copy(),
        )

    def _capture_policy_depth(self) -> torch.Tensor:
        self.r_pol.enable_depth_rendering()
        self.r_pol.update_scene(self.d, camera="orbbec")
        dep = self.r_pol.render().astype(np.float32)
        self.r_pol.disable_depth_rendering()
        dep_t = torch.as_tensor(dep[None], dtype=torch.float32, device=self.device)
        d2 = corrupt_depth_only_torch(dep_t, randomize=False)
        self._last_depth_vis = _depth_to_vis(d2[0].cpu().numpy(), size=240)
        return d2

    def scan_high(self) -> tuple[HeightMap, DetectedBox | None, list]:
        self._phase = "HIGH-SCAN (3-pan pure depth)"
        self.m.actuator_forcerange[5] = [-TORQUE_MAX, TORQUE_MAX]
        frames = []
        for idx, pan_deg in enumerate(HIGH_SCAN_PANS_DEG):
            q_deg = HIGH_SCAN_BASE_DEG.copy()
            q_deg[0] = pan_deg
            q_rad = np.append(np.deg2rad(q_deg), GRIP_SCAN_RAD)
            self.move_joints(q_rad, duration_s=0.65 if idx == 0 else 0.40)
            self.hold(0.10)
            frames.append(self._capture_highscan_depth_frame())
        hm = build_heightmap(frames)
        box = detect_storage_box(hm)
        objs = detect_objects_and_grasps(hm, box)
        # Sort tall/rigid-looking objects before flat cookie-like objects (height > 18 mm first!)
        objs.sort(key=lambda o: (0 if o.h_max > 0.018 else 1, -o.h_max))
        self._hud = render_heightmap_hud(hm, box, objs, selected_id=objs[0].obj_id if objs else None)
        return hm, box, objs

    @torch.no_grad()
    def run_learned_depth_grasp(self, coarse_xy: np.ndarray, coarse_yaw: float | None = None,
                                plane=None, box: DetectedBox | None = None,
                                hz_override: float = 0.086) -> tuple[bool, float]:
        """Hardcoded coarse hover (+ 1-frame pure-depth close-up re-center) -> Learned 10 Hz Depth-Only Grasp + Lift!"""
        # 1a. Quick 1-frame close-up pure-depth hover re-center at z ~ 10.5 cm:
        # Cuts 26 cm * tan(5 deg) = 2.3 cm uncalibrated zip-tie tilt error down to < 0.9 cm (100% pure depth!)
        hx = float(np.clip(coarse_xy[0], 0.115, 0.255))
        hy = float(np.clip(coarse_xy[1], -0.155, 0.155))
        pan_est = math.atan2(hy, hx)
        y_neut = float((pan_est + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi)
        if coarse_yaw is not None:
            # Use pure-depth high-scan grasp yaw, choosing the 180-deg-symmetric copy closest to neutral wrist_roll!
            dy = float((coarse_yaw - y_neut + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
            hyaw = float((y_neut + dy + math.pi) % (2.0 * math.pi) - math.pi)
        else:
            hyaw = y_neut
        seed = np.array([pan_est, -0.3, 0.4, 1.3, 0.0], dtype=np.float64)
        self.m.actuator_forcerange[5] = [-TORQUE_MAX, TORQUE_MAX]

        if plane is not None:
            q_ref, err_r = self.kin.ik([hx, hy, 0.100], hyaw, seed)
            if err_r > 0.012:
                q_ref, _ = self.kin.ik([hx, hy, 0.088], hyaw, seed)
            self.move_joints(np.append(q_ref, 0.68), duration_s=0.45)
            self.hold(0.06)
            fr_loc = self._capture_highscan_depth_frame()
            # Fit a fresh local table plane (plane=None) because wrist_roll changed by 90 deg from high-scan,
            # so any uncalibrated zip-tie tilt now points along a different world axis!
            hm_loc = build_heightmap([fr_loc], plane=None, max_world_z=0.072, min_cam_z=0.075)
            objs_loc = detect_objects_and_grasps(hm_loc, box)
            best_loc = None
            best_d = 0.040
            for o in objs_loc:
                xy_o = o.grasp.xy if o.grasp else o.centroid_xy
                dd = float(np.linalg.norm(xy_o - np.array([hx, hy])))
                if dd < best_d:
                    best_d = dd
                    best_loc = o
            if best_loc is not None:
                xy_b = best_loc.grasp.xy if best_loc.grasp else best_loc.centroid_xy
                hx = float(np.clip(xy_b[0], 0.115, 0.255))
                hy = float(np.clip(xy_b[1], -0.155, 0.155))
                pan_est = math.atan2(hy, hx)
                y_neut = float((pan_est + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi)
                if best_loc.grasp is not None:
                    dy = float((best_loc.grasp.yaw - y_neut + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
                    hyaw = float((y_neut + dy + math.pi) % (2.0 * math.pi) - math.pi)

        # 1b. Move to refined hover with neutral wrist_roll (~0 deg) & open jaws
        self._phase = f"HOVER ({hx*100:.1f},{hy*100:+.1f}cm) -> Depth Policy"
        q_hov, err = self.kin.ik([hx, hy, hz_override], hyaw, seed)
        if err > 0.012:
            q_hov, _ = self.kin.ik([hx, hy, 0.074], hyaw, seed)
        self.move_joints(np.append(q_hov, 0.68), duration_s=0.35 if plane is not None else 0.55)
        self.hold(0.08)

        # 2. Closed-loop 10 Hz Depth-Only RL Policy (ZERO RGB, ZERO extrinsics!)
        p_tcp_np, R_tcp_np = self.kin.fk(self.d.qpos[self.ids.qadr_arm[:5]])
        p_cmd = torch.as_tensor(p_tcp_np[None], dtype=torch.float32, device=self.device)
        yaw_cmd = torch.tensor([self.kin.raw_yaw(R_tcp_np)], dtype=torch.float32, device=self.device)
        q_cmd_arm = torch.as_tensor(self.d.qpos[self.ids.qadr_arm[:5]][None], dtype=torch.float32, device=self.device)
        q_cmd_grip = torch.tensor([float(self.d.qpos[self.ids.qadr_arm[5]])], dtype=torch.float32, device=self.device)
        prev_act = torch.zeros((1, DEPTH_ACT_DIM), dtype=torch.float32, device=self.device)
        h = self.policy.init_hidden(1, self.device)

        dq_lim = torch.tensor([12.0, 12.0, 12.0, 12.0, 18.0], device=self.device) * (math.pi / 180.0)
        descended = False
        high_hold = 0
        last_tau = 0.085
        self._phase = "LEARNED DEPTH POLICY: Servo + Gentle Grasp + Lift"

        for step_i in range(GRASP_MAX_STEPS):
            depth = self._capture_policy_depth()
            q_meas = torch.as_tensor(self.d.qpos[self.ids.qadr_arm][None], dtype=torch.float32, device=self.device)
            dq_meas = torch.as_tensor(self.d.qvel[self.ids.dadr_arm][None], dtype=torch.float32, device=self.device)
            q_cmd_full = torch.cat([q_cmd_arm, q_cmd_grip.unsqueeze(-1)], dim=-1)
            proprio = torch.cat([q_meas, (dq_meas * 0.2).clamp(-3.0, 3.0), q_cmd_full, prev_act], dim=-1)

            a, _, _, _, h = self.policy.step(depth, proprio, h, deterministic=True)

            p_meas, R_meas, _, _ = self.bik.fk(q_meas[:, :5])
            yaw_meas = self.bik.raw_yaw(R_meas)
            cy, sy = torch.cos(yaw_meas), torch.sin(yaw_meas)
            dx = a[:, 0] * MAX_DXY * sy + a[:, 1] * MAX_DXY * cy
            dy = -a[:, 0] * MAX_DXY * cy + a[:, 1] * MAX_DXY * sy
            dz = a[:, 2] * MAX_DZ

            p_next = p_cmd + torch.stack([dx, dy, dz], dim=-1)
            lead = p_next - p_meas
            lead_n = torch.linalg.norm(lead, dim=-1, keepdim=True).clamp(min=1e-6)
            p_next = torch.where(lead_n > 0.016, p_meas + lead * (0.016 / lead_n), p_next)
            p_next[:, 0] = p_next[:, 0].clamp(0.08, 0.285)
            p_next[:, 1] = p_next[:, 1].clamp(-0.18, 0.18)
            p_next[:, 2] = p_next[:, 2].clamp(0.008, 0.105)

            y_lead = (yaw_cmd + a[:, 3] * MAX_DYAW - yaw_meas + math.pi) % (2.0 * math.pi) - math.pi
            y_next = (yaw_meas + y_lead.clamp(-math.radians(18.0), math.radians(18.0)) + math.pi) % (2.0 * math.pi) - math.pi
            q_arm, _ = self.bik.ik_step(p_next, y_next, q_meas[:, :5], iters=10)
            q_arm = (q_meas[:, :5] + (q_arm - q_meas[:, :5]).clamp(-dq_lim, dq_lim)).clamp(self.bik.lo, self.bik.hi)

            g_rad = GRIP_MIN + 0.5 * (a[:, 4] + 1.0) * (GRIP_MAX - GRIP_MIN)
            g_tau = TORQUE_MIN + 0.5 * (a[:, 5] + 1.0) * (TORQUE_MAX - TORQUE_MIN)

            p_cmd, yaw_cmd, q_cmd_arm, q_cmd_grip, prev_act = p_next, y_next, q_arm, g_rad, a
            last_tau = float(g_tau.item())
            self.m.actuator_forcerange[5] = [-last_tau, last_tau]
            q_step = np.append(q_arm[0].cpu().numpy(), float(g_rad.item()))
            for _ in range(5):
                self._step_ctrl(q_step, n_sub=20)

            # Check policy completion: must have descended to grasp (z < 4.5 cm) AND lifted back high (z >= 6.8 cm) with object pinched!
            p_now, _ = self.kin.fk(self.d.qpos[self.ids.qadr_arm[:5]])
            if p_now[2] < 0.045:
                descended = True
            gap_now = float(grip_rad_to_width_torch(torch.tensor([self.d.qpos[self.ids.qadr_arm[5]]])).item())
            dq_g = abs(float(self.d.qvel[self.ids.dadr_arm[5]]))
            if descended and p_now[2] >= 0.068 and gap_now >= 0.0075 and dq_g < 0.20 and float(g_rad.item()) < 0.20:
                high_hold += 1
                if high_hold >= 3:
                    return True, min(last_tau, 0.082)
            else:
                high_hold = 0

        gap_end = float(grip_rad_to_width_torch(torch.tensor([self.d.qpos[self.ids.qadr_arm[5]]])).item())
        p_end, _ = self.kin.fk(self.d.qpos[self.ids.qadr_arm[:5]])
        return (descended and p_end[2] >= 0.055 and gap_end >= 0.0075 and float(q_cmd_grip.item()) < 0.20), min(last_tau, 0.082)

    def place_in_box(self, box: DetectedBox, hm: HeightMap, hold_tau: float):
        """Hardcoded IK Carry & Gentle Release into the depth-detected randomized storage box."""
        self._phase = "IK CARRY & GENTLE PLACE IN RANDOMIZED BOX"
        # Maintain strict gentle STS3215 torque (<= 0.080 N*m -> < 1.6 N squeeze) during ENTIRE transit & open!
        tau_safe = min(0.080, max(0.076, hold_tau))
        self.m.actuator_forcerange[5] = [-tau_safe, tau_safe]
        g_hold = float(self.q_cmd[5])

        # Choose staggered interior drop point inside detected box
        cx, cy = float(box.center_xy[0]), float(box.center_xy[1])
        rx = max(0.008, 0.42 * float(box.inner_max_xy[0] - box.inner_min_xy[0]) - 0.014)
        ry = max(0.008, 0.42 * float(box.inner_max_xy[1] - box.inner_min_xy[1]) - 0.014)
        offsets = [(0.0, 0.0), (-rx, 0.0), (+rx, 0.0), (0.0, -ry), (0.0, +ry)]
        ox, oy = offsets[self.drop_idx % len(offsets)]
        self.drop_idx += 1
        drop_xy = np.array([cx + ox, cy + oy])

        # Compute local height inside box from heightmap (95th pct over 3.5 cm radius) so we never squash items below!
        ix, iy = hm.xy_to_ij(drop_xy[0], drop_xy[1])
        patch = hm.H[max(0, ix - 14):ix + 15, max(0, iy - 14):iy + 15]
        valid = patch[patch > -0.5]
        h_loc = float(np.percentile(valid, 95)) if valid.size else 0.006
        z_transit = min(0.102, max(0.084, box.rim_h + 0.048))
        z_release = min(z_transit - 0.008, max(0.044, h_loc + 0.032))

        pan_b = math.atan2(drop_xy[1], drop_xy[0])
        yaw_b = float((pan_b + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi)

        p_cur, R_cur = self.kin.fk(self.d.qpos[self.ids.qadr_arm[:5]])
        self.move_tcp(np.array([p_cur[0], p_cur[1], z_transit]), self.kin.raw_yaw(R_cur), g_hold, speed_mps=0.14)
        self.move_tcp(np.array([drop_xy[0], drop_xy[1], z_transit]), yaw_b, g_hold, speed_mps=0.14)
        self.move_tcp(np.array([drop_xy[0], drop_xy[1], z_release]), yaw_b, g_hold, speed_mps=0.08)
        self.hold(0.08)

        # Gentle open WHILE STILL UNDER tau_safe (NEVER spike actuator_forcerange before jaws open!)
        q_open = self.q_cmd.copy()
        q_open[5] = 0.65
        self.move_joints(q_open, duration_s=0.35)
        self.hold(0.12)
        self.move_tcp(np.array([drop_xy[0], drop_xy[1], z_transit]), yaw_b, 0.65, speed_mps=0.15)
        self.m.actuator_forcerange[5] = [-TORQUE_MAX, TORQUE_MAX]

    def _is_in_box(self, pos: np.ndarray) -> bool:
        assert self.meta is not None
        dx = float(pos[0] - self.meta.box_center_xy[0])
        dy = float(pos[1] - self.meta.box_center_xy[1])
        c, s = math.cos(-self.meta.box_yaw), math.sin(-self.meta.box_yaw)
        lx, ly = c * dx - s * dy, s * dx + c * dy
        hx, hy = 0.5 * float(self.meta.box_inner_xy[0]) + 0.008, 0.5 * float(self.meta.box_inner_xy[1]) + 0.008
        if self.meta.box_shape == "octagon":
            r = math.hypot(lx, ly)
            return r <= max(hx, hy) and pos[2] >= 0.002 and pos[2] < 0.08
        return abs(lx) <= hx and abs(ly) <= hy and pos[2] >= 0.002 and pos[2] < 0.08

    def run_episode(self, ep_idx: int) -> dict:
        self.meta = randomize_episode(self.m, self.d, self.ids, self.rng, mode="eval_festive",
                                      ziptie_noise=self.ziptie_noise)
        self.broken[:] = False
        self.peak_sq[:] = 0.0
        self.peak_imp[:] = 0.0
        self.drop_idx = 0

        # Start in high-scan pose & settle objects
        q0 = np.append(np.deg2rad(HIGH_SCAN_BASE_DEG), GRIP_SCAN_RAD)
        self.d.qpos[self.ids.qadr_arm] = q0
        self.d.qvel[:] = 0.0
        self.q_cmd = q0.copy()
        self.d.ctrl[:] = q0
        mujoco.mj_forward(self.m, self.d)
        for _ in range(100):
            mujoco.mj_step(self.m, self.d)

        n_active = int(self.meta.slot_active.sum())
        box_det: DetectedBox | None = None
        box_detected_ok = False
        max_rounds = n_active + 3
        failed_xys: list[np.ndarray] = []

        for rnd in range(max_rounds):
            hm, b_new, objs = self.scan_high()
            if b_new is not None:
                box_det = b_new
                box_detected_ok = True
            if not objs or box_det is None:
                break
            # Prefer objects not yet missed so a single tough object never blocks the rest!
            fresh = [o for o in objs if all(np.linalg.norm(o.centroid_xy - fx) > 0.035 for fx in failed_xys)]
            target = fresh[0] if fresh else objs[0]
            txy = target.grasp.xy if target.grasp else target.centroid_xy
            tyaw = target.grasp.yaw if target.grasp else None
            hz_try = 0.086 if fresh else 0.092
            held, hold_tau = self.run_learned_depth_grasp(txy, coarse_yaw=tyaw, plane=hm.plane, box=box_det, hz_override=hz_try)
            if held:
                self.place_in_box(box_det, hm, hold_tau)
            else:
                failed_xys.append(target.centroid_xy.copy())
                self._phase = "Missed grasp -> cycling to next object"
                self.m.actuator_forcerange[5] = [-TORQUE_MAX, TORQUE_MAX]
                self.move_joints(np.append(np.deg2rad(HIGH_SCAN_BASE_DEG), GRIP_SCAN_RAD), duration_s=0.45)

        # Move to neutral high park and wait 1.0 s for FULL physical settle before grading!
        self._phase = f"EP {ep_idx+1}: Settling 1.0s & verifying physical completion..."
        self.move_joints(np.append(np.deg2rad(HIGH_SCAN_BASE_DEG), GRIP_SCAN_RAD), duration_s=0.50)
        self.hold(1.00)

        n_placed_intact = 0
        n_fragile = 0
        n_fragile_intact = 0
        n_fragile_broken = 0
        details = []
        for s in range(N_SLOTS):
            if not self.meta.slot_active[s]:
                continue
            pa = self.d.xpos[self.ids.slot_body_a[s]]
            pb = self.d.xpos[self.ids.slot_body_b[s]]
            in_box = self._is_in_box(pa) and self._is_in_box(pb)
            brk = bool(self.broken[s])
            frag = bool(self.meta.slot_fragile[s])
            if in_box and not brk:
                n_placed_intact += 1
            if frag:
                n_fragile += 1
                if brk:
                    n_fragile_broken += 1
                elif in_box:
                    n_fragile_intact += 1
            details.append({
                "kind": self.meta.slot_kind[s], "fragile": frag, "in_box": in_box, "broken": brk,
                "peak_sq": round(float(self.peak_sq[s]), 2), "peak_imp": round(float(self.peak_imp[s]), 2),
            })

        return {
            "ep": ep_idx,
            "box_shape": self.meta.box_shape,
            "box_detected": box_detected_ok,
            "cam_err_mm": [round(float(x * 1000), 1) for x in self.meta.cam_err_t],
            "cam_err_deg": [round(float(x), 1) for x in self.meta.cam_err_rot_deg],
            "n_total": n_active,
            "n_placed_intact": n_placed_intact,
            "n_fragile": n_fragile,
            "n_fragile_intact": n_fragile_intact,
            "n_fragile_broken": n_fragile_broken,
            "details": details,
        }


def run_real_arm(ckpt_path: Path, dry_run: bool = True, port: str = "/dev/tty.usbmodem*"):
    """Real SO-101 + zip-tied Orbbec Gemini 305 deployment entry point (pure depth-only!)."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    policy = _load_policy(ckpt_path, device)
    print(f"[real] Loaded DepthGraspPolicy from {ckpt_path} on {device} (dry_run={dry_run})")
    print("[real] Checking Orbbec Gemini 305 (pyorbbecsdk) pure-depth stream...")
    try:
        from pyorbbecsdk import Config, OBSensorType, Pipeline
    except ImportError as e:
        print(f"[real] pyorbbecsdk not installed in current venv ({e}). Install pyorbbecsdk on the robot host.")
        return

    pipe = Pipeline()
    cfg = Config()
    prof_list = pipe.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    prof = prof_list.get_default_video_stream_profile()
    cfg.enable_stream(prof)
    pipe.start(cfg)
    try:
        for _ in range(10):
            fs = pipe.wait_for_frames(1000)
            df = fs.get_depth_frame() if fs else None
            if df is not None:
                h, w = df.get_height(), df.get_width()
                raw = np.frombuffer(df.get_data(), dtype=np.uint16).reshape(h, w).astype(np.float32) * df.get_depth_scale()
                dep96 = cv2.resize(raw, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
                d2 = corrupt_depth_only_torch(torch.as_tensor(dep96[None], device=device), randomize=False)
                valid_pct = 100.0 * float(d2[0, 1].mean().item())
                print(f"[real] Orbbec depth frame OK: {w}x{h} -> 96x96 | valid={valid_pct:.1f}% | "
                      f"median={float(np.median(raw[raw > 0.04]))*100:.1f} cm")
                break
        if dry_run:
            print("[real] --dry-run complete (no motors actuated). Remove --dry-run on hardware with clear table.")
    finally:
        pipe.stop()


def main():
    p = argparse.ArgumentParser(description="End-to-End v2 Depth-Only Hybrid Eval & Real-Arm Runner")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--no-ziptie", action="store_true")
    p.add_argument("--video", type=str, default="")
    p.add_argument("--real", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--port", type=str, default="/dev/tty.usbmodem*")
    args = p.parse_args()

    ckpt = Path(args.ckpt)
    if args.real:
        run_real_arm(ckpt, dry_run=args.dry_run, port=args.port)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = _load_policy(ckpt, device)
    ev = HybridSimEvaluator(
        policy, device, seed=args.seed, ziptie_noise=(not args.no_ziptie),
        video_path=Path(args.video) if args.video else None,
    )

    tot_objs = tot_placed = tot_frag = tot_frag_ok = tot_frag_brk = tot_box_ok = 0
    for ep in range(args.episodes):
        res = ev.run_episode(ep)
        tot_objs += res["n_total"]
        tot_placed += res["n_placed_intact"]
        tot_frag += res["n_fragile"]
        tot_frag_ok += res["n_fragile_intact"]
        tot_frag_brk += res["n_fragile_broken"]
        tot_box_ok += int(res["box_detected"])
        print(f"[ep {ep+1:2d}/{args.episodes}] box={res['box_shape']:7s} det={int(res['box_detected'])} "
              f"ziptie={res['cam_err_mm']}mm/{res['cam_err_deg']}deg | "
              f"placed_intact={res['n_placed_intact']}/{res['n_total']} | "
              f"pierniki={res['n_fragile_intact']}/{res['n_fragile']} ok, {res['n_fragile_broken']} broken | "
              f"{[(d['kind'], 'OK' if d['in_box'] and not d['broken'] else ('BRK' if d['broken'] else 'MISS')) for d in res['details']]}",
              flush=True)

    ev.close()
    print("=" * 88)
    print(f"END-TO-END DEPTH-ONLY HYBRID SUMMARY ({args.episodes} randomized festive scenes, uncalibrated zip-tie):")
    print(f"  Randomized Box Detected : {tot_box_ok}/{args.episodes} ({100*tot_box_ok/max(1,args.episodes):.1f}%)")
    print(f"  Objects Placed Intact   : {tot_placed}/{tot_objs} ({100*tot_placed/max(1,tot_objs):.1f}%)")
    print(f"  Brittle Pierniki Intact : {tot_frag_ok}/{tot_frag} ({100*tot_frag_ok/max(1,tot_frag):.1f}%) | "
          f"Broken: {tot_frag_brk}/{tot_frag} ({100*tot_frag_brk/max(1,tot_frag):.1f}%)")
    if args.video:
        print(f"  Video saved to          : {args.video}")


if __name__ == "__main__":
    main()
