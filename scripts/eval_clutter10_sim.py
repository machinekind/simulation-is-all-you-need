#!/usr/bin/env python3
"""End-to-End v3 10-Item Cluttered Table Cleanup Evaluation (Pure Depth-Only, ZERO RGB!).

Runs the full autonomous pipeline on unseen held-out GSO + procedural 8-10 item cluttered scenes
with uncalibrated zip-tie camera error (+-22 mm, +-9 deg, +-4 deg FOV):
  1. 3-Pan High-Scan (nominal uncalibrated camera pose) -> RANSAC table plane -> Mean HeightMap
     -> detect_storage_box + detect_clutter_grasps (local rim/handle/tab antipodal finder).
  2. Smooth IK transit to coarse hover above top-ranked clutter grasp.
  3. 10 Hz v3 Pure-Depth Closed-Loop RL Policy (DepthGraspPolicy) -> Grasp + Lift.
  4. Heightmap-guided choose_box_drop_xy -> Smooth IK transit over box rim -> Release & settle.
  5. Repeat until table is clear (up to 10 items per scene) and verify physical box containment!

Usage:
  .venv/bin/python scripts/eval_clutter10_sim.py --ckpt runs/depth_grasp_v3/best.pt --episodes 4 --video reports/clutter10_eval.mp4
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
    GRIP_SCAN_RAD,
    HIGH_SCAN_BASE_DEG,
    HIGH_SCAN_PANS_DEG,
)
from picking.orbbec import OrbbecFrame
from picking.perception import (
    DetectedBox,
    DetectedObject,
    HeightMap,
    build_heightmap,
    choose_box_drop_xy,
    detect_clutter_grasps,
    detect_storage_box,
    render_heightmap_hud,
)
from picking.rl.depth_policy import DEPTH_ACT_DIM, DepthGraspPolicy
from picking.rl.gpu_ik import BatchedSO101Kinematics
from picking.rl.grasp_env import (
    GRIP_MAX,
    GRIP_MIN,
    IMG_SIZE,
    MAX_DXY,
    MAX_DYAW,
    MAX_DZ,
    corrupt_depth_only_torch,
    grip_rad_to_width_torch,
)
from picking.rl.grasp_env_v3 import (
    DQ_LIM_V3_DEG,
    GRASP_V3_MAX_STEPS,
    HOLD_STEPS_V3,
    TORQUE_V3_MAX,
    TORQUE_V3_MIN,
    YAW_LEAD_V3_DEG,
    Z_MIN_V3,
)
from picking.rl.template_v3 import (
    ClutterEpisodeMeta,
    build_clutter_template,
    randomize_clutter_episode,
)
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
    rel = np.clip(0.5 * (depth_3ch[1] + 1.0), 0.0, 1.0)
    valid = depth_3ch[2] > 0.5
    u8 = np.clip(rel * 255.0, 0, 255).astype(np.uint8)
    cm = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    cm[~valid] = (20, 20, 25)
    return cv2.resize(cm, (size, size), interpolation=cv2.INTER_NEAREST)


class Clutter10SimEvaluator:
    def __init__(
        self,
        policy: DepthGraspPolicy,
        device: torch.device,
        seed: int = 700,
        ziptie_noise: bool = True,
        min_items: int = 8,
        max_items: int = 10,
        video_path: Path | None = None,
    ):
        self.policy = policy
        self.device = device
        self.ziptie_noise = ziptie_noise
        self.min_items = int(min_items)
        self.max_items = int(max_items)
        self.rng = np.random.default_rng(seed)

        self.m, self.ids = build_clutter_template(render_size=(IMG_SIZE, IMG_SIZE))
        self.d = mujoco.MjData(self.m)
        self.kin = Kinematics()
        self.bik = BatchedSO101Kinematics(device)
        self.T_cam_nominal = wrist_camera_nominal()
        self.T_cam_cal = self.T_cam_nominal.copy()

        self.r_scan = mujoco.Renderer(self.m, height=240, width=320)
        self.r_scan.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
        self.r_scan.enable_depth_rendering()

        self.r_pol = mujoco.Renderer(self.m, height=IMG_SIZE, width=IMG_SIZE)
        self.r_pol.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
        self.r_pol.enable_depth_rendering()

        self.r_ov = None
        self.writer = None
        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            self.r_ov = mujoco.Renderer(self.m, height=360, width=480)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(video_path), fourcc, 20.0, (720, 360))

        self.meta: ClutterEpisodeMeta | None = None
        self.q_cmd = np.zeros(6, dtype=np.float64)
        self._phase = "INIT"
        self._hud = np.zeros((240, 240, 3), dtype=np.uint8)
        self._last_depth_vis = np.zeros((240, 240, 3), dtype=np.uint8)
        self._tick = 0
        self.key_frames: list[np.ndarray] = []

    def close(self):
        self.r_scan.close()
        self.r_pol.close()
        if self.r_ov is not None:
            self.r_ov.close()
        if self.writer is not None:
            self.writer.release()

    def _compose_frame(self) -> np.ndarray | None:
        if self.r_ov is None:
            return None
        mujoco.mj_forward(self.m, self.d)
        self.r_ov.update_scene(self.d, camera="overview")
        ov = self.r_ov.render()
        canvas = np.full((360, 720, 3), 18, dtype=np.uint8)
        canvas[:, :480] = ov
        # Right column: top 180x240 heightmap HUD, bottom 180x240 pure-depth RL view
        hud_r = cv2.resize(self._hud, (180, 180), interpolation=cv2.INTER_AREA)
        dep_r = cv2.resize(self._last_depth_vis, (180, 180), interpolation=cv2.INTER_NEAREST)
        canvas[:180, 510:690] = hud_r
        canvas[180:360, 510:690] = dep_r
        cv2.putText(canvas, self._phase, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "HIGH-SCAN HM", (512, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 255, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, "RL DEPTH 96x96", (512, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 220, 180), 1, cv2.LINE_AA)
        return canvas

    def _step_sim(self, q6: np.ndarray, torque_nm: float = 0.40, substeps: int = 50, record_every: int = 2):
        self.q_cmd = np.asarray(q6, dtype=np.float64).copy()
        self.d.ctrl[:5] = self.q_cmd[:5]
        self.d.ctrl[5] = float(self.q_cmd[5])
        self.m.actuator_forcerange[5] = [-float(torque_nm), float(torque_nm)]
        for _ in range(substeps):
            mujoco.mj_step(self.m, self.d)
        self._tick += 1
        if self.writer is not None and (self._tick % record_every == 0):
            fr = self._compose_frame()
            if fr is not None:
                self.writer.write(fr[:, :, ::-1])

    def _move_joints(self, q_goal: np.ndarray, steps: int = 16, torque_nm: float = 0.42):
        q0 = self.d.qpos[self.ids.qadr_arm].copy()
        for k in range(1, steps + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            self._step_sim((1.0 - a) * q0 + a * q_goal, torque_nm=torque_nm, substeps=50)

    def _move_tcp(self, p_goal: np.ndarray, yaw_goal: float, grip_rad: float, steps: int = 16, torque_nm: float = 0.42):
        q_cur = self.d.qpos[self.ids.qadr_arm].copy()
        p0, R0 = self.kin.fk(q_cur[:5])
        y0 = self.kin.raw_yaw(R0)
        dy = float((yaw_goal - y0 + math.pi) % (2.0 * math.pi) - math.pi)
        q_prev = q_cur[:5].copy()
        for k in range(1, steps + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            pk = (1.0 - a) * p0 + a * p_goal
            yk = y0 + a * dy
            qk, err = self.kin.ik(pk, yk, q_prev)
            if err < 0.025:
                q_prev = qk
            self._step_sim(np.append(q_prev, grip_rad), torque_nm=torque_nm, substeps=50)

    def _capture_scan_frame(self, use_cal: bool = True) -> OrbbecFrame:
        mujoco.mj_forward(self.m, self.d)
        self.r_scan.update_scene(self.d, camera="orbbec")
        dep = self.r_scan.render().copy().astype(np.float32)
        h, w = dep.shape
        fovy = 55.0  # High-scan uses ONLY nominal intrinsics (uncalibrated zip-tie!)
        fy = 0.5 * h / math.tan(0.5 * math.radians(fovy))
        K = np.array([[fy, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p_g = self.d.xpos[self.ids.gripper_body].copy()
        R_g = self.d.xmat[self.ids.gripper_body].reshape(3, 3).copy()
        T_w_g = np.eye(4)
        T_w_g[:3, :3], T_w_g[:3, 3] = R_g, p_g
        T_w_c = T_w_g @ (self.T_cam_cal if use_cal else self.T_cam_nominal)
        return OrbbecFrame(
            rgb=np.zeros((h, w, 3), dtype=np.uint8),
            depth_m=dep,
            K=K,
            q6=self.d.qpos[self.ids.qadr_arm].copy(),
            cam_pos=T_w_c[:3, 3].copy(),
            cam_R=T_w_c[:3, :3].copy(),
        )

    def _self_level_camera(self, fr: OrbbecFrame):
        """1-shot pure-depth table self-leveling (exact mirror of real_depth_pick.py)."""
        from picking.orbbec import backproject_frame

        pts, _ = backproject_frame(fr, stride=2, min_z_cam=0.18, max_z_cam=0.80)
        m = (
            (pts[:, 0] >= 0.08) & (pts[:, 0] <= 0.36)
            & (pts[:, 1] >= -0.22) & (pts[:, 1] <= 0.22)
            & (pts[:, 2] >= -0.06) & (pts[:, 2] <= 0.05)
        )
        cand = pts[m]
        if len(cand) < 120:
            self.T_cam_cal = self.T_cam_nominal.copy()
            return
        z_q10 = float(np.percentile(cand[:, 2], 10))
        z_q50 = float(np.percentile(cand[:, 2], 50))
        cand_lo = cand[(cand[:, 2] >= z_q10 - 0.012) & (cand[:, 2] <= max(z_q50 + 0.012, z_q10 + 0.025))]
        if len(cand_lo) >= 150:
            cand = cand_lo
        rng_l = np.random.default_rng(0)
        if len(cand) > 3000:
            cand = cand[rng_l.choice(len(cand), 3000, replace=False)]
        best_n, best_d, best_cnt = np.array([0.0, 0.0, 1.0]), 0.0, -1
        for _ in range(180):
            p0, p1, p2 = cand[rng_l.choice(len(cand), 3, replace=False)]
            n = np.cross(p1 - p0, p2 - p0)
            nm = float(np.linalg.norm(n))
            if nm < 1e-6:
                continue
            n = n / nm
            if n[2] < 0:
                n = -n
            if n[2] < 0.94:
                continue
            d_pl = -float(n @ p0)
            cnt = int(np.sum(np.abs(np.einsum("ij,j->i", cand, n) + d_pl) < 0.004))
            if cnt > best_cnt:
                best_cnt, best_n, best_d = cnt, n, d_pl
        if best_cnt < 80:
            self.T_cam_cal = self.T_cam_nominal.copy()
            return
        inliers = cand[np.abs(np.einsum("ij,j->i", cand, best_n) + best_d) < 0.004]
        mu = inliers.mean(axis=0)
        _, _, vt = np.linalg.svd(inliers - mu, full_matrices=False)
        n = vt[-1]
        if n[2] < 0:
            n = -n
        z_up = np.array([0.0, 0.0, 1.0])
        v = np.cross(n, z_up)
        s = float(np.linalg.norm(v))
        c = float(np.dot(n, z_up))
        if s > 1e-6:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R_fix = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
        else:
            R_fix = np.eye(3)
        mu_rot = R_fix @ mu
        T_fix = np.eye(4)
        T_fix[:3, :3] = R_fix
        T_fix[2, 3] = -mu_rot[2]
        p_g = self.d.xpos[self.ids.gripper_body].copy()
        R_g = self.d.xmat[self.ids.gripper_body].reshape(3, 3).copy()
        T_w_g = np.eye(4)
        T_w_g[:3, :3], T_w_g[:3, 3] = R_g, p_g
        T_w_c_new = T_fix @ (T_w_g @ self.T_cam_nominal)
        self.T_cam_cal = np.linalg.inv(T_w_g) @ T_w_c_new

    def _capture_policy_depth(self) -> torch.Tensor:
        mujoco.mj_forward(self.m, self.d)
        self.r_pol.update_scene(self.d, camera="orbbec")
        dep = self.r_pol.render().copy().astype(np.float32)
        d3 = corrupt_depth_only_torch(torch.as_tensor(dep[None]), randomize=False).to(self.device)
        self._last_depth_vis = _depth_to_vis(d3[0].cpu().numpy(), size=240)
        return d3

    def _high_scan(self, prev_box: DetectedBox | None, calibrate: bool = False) -> tuple[HeightMap, DetectedBox | None, list]:
        self._phase = "HIGH-SCAN (PURE DEPTH)"
        frames: list[OrbbecFrame] = []
        base = np.asarray(HIGH_SCAN_BASE_DEG, dtype=np.float64)
        for pi_idx, pan_deg in enumerate(HIGH_SCAN_PANS_DEG):
            q_deg = base.copy()
            q_deg[0] = float(pan_deg)
            self._move_joints(np.append(np.deg2rad(q_deg), GRIP_SCAN_RAD), steps=12)
            if calibrate and pi_idx == 0:
                fr_nom = self._capture_scan_frame(use_cal=False)
                self._self_level_camera(fr_nom)
            frames.append(self._capture_scan_frame(use_cal=True))
        hm = build_heightmap(frames)
        box = detect_storage_box(hm)
        if box is None and prev_box is not None:
            box = prev_box
        clutter_grasps = detect_clutter_grasps(hm, box, min_h=0.008, max_candidates=12)
        objs = [
            DetectedObject(
                obj_id=g.obj_id,
                centroid_xy=g.xy.copy(),
                h_max=g.h_top,
                area_cm2=g.area_cm2,
                mask=np.zeros_like(hm.H, dtype=bool),
                mean_rgb=np.zeros(3, dtype=np.uint8),
                grasp=g,
            )
            for g in clutter_grasps
        ]
        self._hud = render_heightmap_hud(hm, box, objs, scale=2)
        return hm, box, objs

    @torch.no_grad()
    def _run_rl_grasp(self, target_xy: np.ndarray, target_yaw: float | None, label: str) -> tuple[bool, float]:
        hx = float(np.clip(target_xy[0], 0.132, 0.255))
        hy = float(np.clip(target_xy[1], -0.155, 0.155))
        r_xy = math.hypot(hx, hy)
        if r_xy < 0.140:
            hx *= 0.140 / max(r_xy, 1e-6)
            hy *= 0.140 / max(r_xy, 1e-6)
        pan_world = math.atan2(hy, hx)
        y_neut = float((pan_world + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi)
        if target_yaw is not None:
            dy = float((target_yaw - y_neut + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
            hyaw = float((y_neut + dy + math.pi) % (2.0 * math.pi) - math.pi)
        else:
            hyaw = y_neut

        self._phase = f"HOVER -> {label}"
        seed = np.array([-pan_world, -0.3, 0.4, 1.3, 0.0], dtype=np.float64)
        q_hov, err = self.kin.ik([hx, hy, 0.088], hyaw, seed)
        if err > 0.018:
            q_hov, err = self.kin.ik([hx, hy, 0.076], hyaw, seed)
        if err > 0.020:
            return False, 0.36
        self._move_joints(np.append(q_hov, 0.68), steps=14, torque_nm=0.45)

        # Closed-loop 10 Hz Pure-Depth v3 RL Policy!
        self._phase = f"RL GRASP ({label})"
        q_m = self.d.qpos[self.ids.qadr_arm].copy()
        p_m, R_m = self.kin.fk(q_m[:5])
        p_cmd = torch.as_tensor(p_m[None], dtype=torch.float32, device=self.device)
        yaw_cmd = torch.tensor([self.kin.raw_yaw(R_m)], dtype=torch.float32, device=self.device)
        q_cmd_arm = torch.as_tensor(q_m[:5][None], dtype=torch.float32, device=self.device)
        q_cmd_grip = torch.tensor([float(q_m[5])], dtype=torch.float32, device=self.device)
        prev_act = torch.zeros((1, DEPTH_ACT_DIM), dtype=torch.float32, device=self.device)
        h = self.policy.init_hidden(1, self.device)
        dq_lim = torch.tensor(DQ_LIM_V3_DEG, device=self.device) * (math.pi / 180.0)

        high_hold = 0
        descended = False
        last_tau = 0.38
        for step_i in range(GRASP_V3_MAX_STEPS):
            d3 = self._capture_policy_depth()
            q_now = torch.as_tensor(self.d.qpos[self.ids.qadr_arm][None], dtype=torch.float32, device=self.device)
            dq_now = torch.as_tensor(self.d.qvel[self.ids.dadr_arm][None], dtype=torch.float32, device=self.device)
            q_c = torch.cat([q_cmd_arm, q_cmd_grip.unsqueeze(-1)], dim=-1)
            prop = torch.cat([q_now, (dq_now * 0.2).clamp(-3.0, 3.0), q_c, prev_act], dim=-1)
            a, _, _, _, h = self.policy.step(d3, prop, h, deterministic=True)

            p_cur, R_cur, _, _ = self.bik.fk(q_now[:, :5])
            y_cur = self.bik.raw_yaw(R_cur)
            cy, sy = torch.cos(y_cur), torch.sin(y_cur)
            dx = a[:, 0] * MAX_DXY * sy + a[:, 1] * MAX_DXY * cy
            dy = -a[:, 0] * MAX_DXY * cy + a[:, 1] * MAX_DXY * sy
            dz = a[:, 2] * MAX_DZ

            p_next = p_cmd + torch.stack([dx, dy, dz], dim=-1)
            lead = p_next - p_cur
            ln = torch.linalg.norm(lead, dim=-1, keepdim=True).clamp(min=1e-6)
            p_next = torch.where(ln > 0.016, p_cur + lead * (0.016 / ln), p_next)
            p_next[:, 0] = p_next[:, 0].clamp(0.11, 0.280)
            p_next[:, 1] = p_next[:, 1].clamp(-0.175, 0.175)
            p_next[:, 2] = p_next[:, 2].clamp(Z_MIN_V3, 0.105)
            r_n = torch.hypot(p_next[:, 0], p_next[:, 1]).clamp(min=1e-6)
            tc = r_n < 0.138
            p_next[:, 0] = torch.where(tc, p_next[:, 0] * (0.138 / r_n), p_next[:, 0])
            p_next[:, 1] = torch.where(tc, p_next[:, 1] * (0.138 / r_n), p_next[:, 1])

            yl = (yaw_cmd + a[:, 3] * MAX_DYAW - y_cur + math.pi) % (2.0 * math.pi) - math.pi
            y_next = (y_cur + yl.clamp(-math.radians(YAW_LEAD_V3_DEG), math.radians(YAW_LEAD_V3_DEG)) + math.pi) % (2.0 * math.pi) - math.pi
            q_arm_raw, _ = self.bik.ik_step(p_next, y_next, q_now[:, :5], iters=10)
            q_arm = (q_now[:, :5] + (q_arm_raw - q_now[:, :5]).clamp(-dq_lim, dq_lim)).clamp(self.bik.lo, self.bik.hi)

            g_rad_raw = GRIP_MIN + 0.5 * (a[:, 4] + 1.0) * (GRIP_MAX - GRIP_MIN)
            g_rad = (q_cmd_grip + (g_rad_raw - q_cmd_grip).clamp(-0.45, 0.45)).clamp(GRIP_MIN, GRIP_MAX)
            g_tau = float((TORQUE_V3_MIN + 0.5 * (a[0, 5] + 1.0) * (TORQUE_V3_MAX - TORQUE_V3_MIN)).item())
            last_tau = g_tau

            self._step_sim(np.append(q_arm[0].cpu().numpy(), float(g_rad[0].item())), torque_nm=g_tau, substeps=100, record_every=1)
            p_cmd, yaw_cmd, q_cmd_arm, q_cmd_grip, prev_act = p_next, y_next, q_arm, g_rad, a

            tcp = self.d.site_xpos[self.ids.tcp_site]
            if tcp[2] < 0.045:
                descended = True
            q_g_now = float(self.d.qpos[self.ids.qadr_arm[5]])
            g_cmd_f = float(g_rad[0].item())
            gap_now = float(grip_rad_to_width_torch(torch.tensor([q_g_now])).item())
            dq_g = abs(float(self.d.qvel[self.ids.dadr_arm[5]]))
            # Require jaws commanded closed AND physically stalled on an object (zero half-open empty false confirms!)
            if descended and tcp[2] >= 0.064 and g_cmd_f < -0.02 and (q_g_now - g_cmd_f) >= 0.035 and gap_now >= 0.0072 and dq_g < 0.25:
                high_hold += 1
                if high_hold >= HOLD_STEPS_V3:
                    return True, max(last_tau, 0.48)
            else:
                high_hold = 0

        tcp = self.d.site_xpos[self.ids.tcp_site]
        q_g_end = float(self.d.qpos[self.ids.qadr_arm[5]])
        g_cmd_end = float(q_cmd_grip[0].item())
        gap_end = float(grip_rad_to_width_torch(torch.tensor([q_g_end])).item())
        return bool(descended and tcp[2] >= 0.055 and g_cmd_end < -0.02 and (q_g_end - g_cmd_end) >= 0.035 and gap_end >= 0.0072), max(last_tau, 0.48)

    def _place_in_box(self, box: DetectedBox, hm: HeightMap, hold_tau: float):
        drop_xy, h_loc = choose_box_drop_xy(hm, box, margin_m=0.025)
        r_d = float(math.hypot(drop_xy[0], drop_xy[1]))
        if r_d > 0.255:
            drop_xy = drop_xy * (0.255 / r_d)
        self._phase = f"PLACE -> BOX ({drop_xy[0]*100:.0f},{drop_xy[1]*100:+.0f}cm)"
        g_hold = -0.15
        carry_tau = max(float(hold_tau), 0.50)
        pan_b_est = -math.atan2(drop_xy[1], drop_xy[0])
        yaw_b = float((math.atan2(drop_xy[1], drop_xy[0]) + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi)
        z_release = float(np.clip(max(0.055, h_loc + 0.042), 0.055, 0.090))
        q_drop_arm, err_drop = self.kin.ik(
            [drop_xy[0], drop_xy[1], z_release], yaw_b, np.array([pan_b_est, -0.3, 0.4, 1.3, 0.0])
        )
        if err_drop > 0.020:
            cx, cy = float(box.center_xy[0]), float(box.center_xy[1])
            q_drop_arm, _ = self.kin.ik(
                [cx, cy, 0.075], yaw_b, np.array([-math.atan2(cy, cx), -0.3, 0.4, 1.3, 0.0])
            )
        # Low-tilt high-arc joint-space carry (z ~ 15.5 cm, tilt ~ 20 deg vs old 45 deg -> zero slippery-PLA drops!)
        q_now = self.d.qpos[self.ids.qadr_arm].copy()
        q_high_cur = np.array([q_now[0], math.radians(-25.0), math.radians(-5.0), math.radians(98.0), q_now[4], g_hold])
        q_high_box = np.array([q_drop_arm[0], math.radians(-25.0), math.radians(-5.0), math.radians(98.0), q_drop_arm[4], g_hold])
        self._move_joints(q_high_cur, steps=16, torque_nm=carry_tau)
        self._move_joints(q_high_box, steps=18, torque_nm=carry_tau)
        self._move_joints(np.append(q_drop_arm, g_hold), steps=14, torque_nm=carry_tau)
        q_open = self.d.qpos[self.ids.qadr_arm].copy()
        q_open[5] = 0.68
        self._move_joints(q_open, steps=8, torque_nm=0.50)
        q_high_box_open = q_high_box.copy()
        q_high_box_open[5] = 0.68
        self._move_joints(q_high_box_open, steps=14, torque_nm=0.50)

    def _count_in_box(self) -> tuple[int, int]:
        """Ground-truth check of how many active objects are settled inside the storage box."""
        assert self.meta is not None
        bx, by = float(self.meta.box_center_xy[0]), float(self.meta.box_center_xy[1])
        byaw = float(self.meta.box_yaw)
        ix, iy = float(self.meta.box_inner_xy[0]), float(self.meta.box_inner_xy[1])
        cb, sb = math.cos(-byaw), math.sin(-byaw)
        in_box = 0
        for oid in self.meta.active_obj_ids:
            op = self.d.xpos[self.ids.all_bodies[oid]]
            dx, dy = float(op[0] - bx), float(op[1] - by)
            lx = cb * dx - sb * dy
            ly = sb * dx + cb * dy
            if abs(lx) <= 0.5 * ix + 0.015 and abs(ly) <= 0.5 * iy + 0.015 and op[2] >= -0.01:
                in_box += 1
        return in_box, len(self.meta.active_obj_ids)

    def run_episode(self, ep_idx: int, max_attempts: int = 12) -> dict:
        self.meta = randomize_clutter_episode(
            self.m, self.d, self.ids, self.rng, mode="eval",
            ziptie_noise=self.ziptie_noise, min_active=self.min_items, max_active=self.max_items,
        )
        # Move arm high out of the way and let clutter settle
        q_hs = np.append(np.deg2rad(HIGH_SCAN_BASE_DEG), GRIP_SCAN_RAD)
        self.d.qpos[self.ids.qadr_arm] = q_hs
        self.d.ctrl[:] = q_hs
        for _ in range(150):
            mujoco.mj_step(self.m, self.d)
        if self.r_ov is not None:
            fr0 = self._compose_frame()
            if fr0 is not None:
                self.key_frames.append(fr0)

        box_det: DetectedBox | None = None
        picks_ok = 0
        attempts = 0
        miss_spots: list[np.ndarray] = []
        for rnd in range(max_attempts):
            hm, box_cur, objs = self._high_scan(box_det, calibrate=(rnd == 0))
            if box_cur is not None:
                box_det = box_cur
            if not objs:
                print(f"  [ep {ep_idx}] Table clear after {attempts} attempts!", flush=True)
                break
            if box_det is None:
                print(f"  [ep {ep_idx}] Box not detected in scan {rnd+1}; retrying.", flush=True)
                continue
            def _mc(o) -> int:
                p_xy = o.grasp.xy if o.grasp is not None else o.centroid_xy
                return sum(1 for ms in miss_spots if float(np.linalg.norm(p_xy - ms)) < 0.035)
            objs_ranked = sorted(objs, key=lambda o: (_mc(o), -o.grasp.score if o.grasp is not None else 0.0))
            if _mc(objs_ranked[0]) >= 2:
                print(f"  [ep {ep_idx}] All remaining candidates missed >=2x after {attempts} attempts.", flush=True)
                break
            tgt = objs_ranked[0]
            xy = (tgt.grasp.xy if tgt.grasp is not None else tgt.centroid_xy).copy()
            yaw = tgt.grasp.yaw if tgt.grasp is not None else None
            attempts += 1
            ok, hold_tau = self._run_rl_grasp(xy, yaw, f"ep{ep_idx} #{attempts}")
            if ok:
                picks_ok += 1
                miss_spots = [ms for ms in miss_spots if float(np.linalg.norm(ms - xy)) > 0.05]
                self._place_in_box(box_det, hm, hold_tau)
                # 0.5s post-release settle
                for _ in range(5):
                    self._step_sim(self.q_cmd, torque_nm=0.42, substeps=50)
            else:
                miss_spots.append(xy)
                q_ret = np.append(np.deg2rad(HIGH_SCAN_BASE_DEG), 0.68)
                self._move_joints(q_ret, steps=12, torque_nm=0.45)

        # Final settle + physical ground-truth verification
        for _ in range(10):
            self._step_sim(self.q_cmd, torque_nm=0.42, substeps=50)
        if self.r_ov is not None:
            fr1 = self._compose_frame()
            if fr1 is not None:
                self.key_frames.append(fr1)

        in_box, n_total = self._count_in_box()
        rec = {
            "episode": ep_idx,
            "n_items": n_total,
            "in_box": in_box,
            "clear_rate": in_box / max(1, n_total),
            "picks_ok": picks_ok,
            "attempts": attempts,
            "box_shape": self.meta.box_shape,
            "cam_err_mm": [round(float(x) * 1000.0, 1) for x in self.meta.cam_err_t],
            "cam_err_deg": [round(float(x), 1) for x in self.meta.cam_err_rot_deg],
        }
        print(f"[EP {ep_idx}] in_box={in_box}/{n_total} ({100*rec['clear_rate']:.1f}%) | "
              f"rl_lifts={picks_ok}/{attempts} | box={self.meta.box_shape} | "
              f"cam_err={rec['cam_err_mm']}mm {rec['cam_err_deg']}deg", flush=True)
        return rec


def main():
    ap = argparse.ArgumentParser(description="End-to-End 10-Item Cluttered Cleanup Eval (v3 Pure Depth)")
    ap.add_argument("--ckpt", type=str, default=str(ROOT / "runs/depth_grasp_v3/best.pt"))
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--min-items", type=int, default=8)
    ap.add_argument("--max-items", type=int, default=10)
    ap.add_argument("--max-attempts", type=int, default=12)
    ap.add_argument("--seed", type=int, default=700)
    ap.add_argument("--no-ziptie-noise", action="store_true")
    ap.add_argument("--video", type=str, default=str(ROOT / "reports/clutter10_eval.mp4"))
    ap.add_argument("--sheet", type=str, default=str(ROOT / "reports/clutter10_before_after.png"))
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    policy = _load_policy(Path(args.ckpt), device)
    ev = Clutter10SimEvaluator(
        policy, device, seed=args.seed, ziptie_noise=(not args.no_ziptie_noise),
        min_items=args.min_items, max_items=args.max_items,
        video_path=Path(args.video) if args.video else None,
    )
    t0 = time.time()
    recs = []
    try:
        for i in range(args.episodes):
            recs.append(ev.run_episode(i + 1, max_attempts=args.max_attempts))
    finally:
        if ev.key_frames and args.sheet:
            rows = []
            for k in range(0, len(ev.key_frames) - 1, 2):
                a, b = ev.key_frames[k][:, :480], ev.key_frames[k + 1][:, :480]
                rows.append(np.hstack([a, b]))
            if rows:
                sheet = np.vstack(rows)
                Path(args.sheet).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(args.sheet, sheet[:, :, ::-1])
                print(f"[sheet] Saved before/after sheet -> {args.sheet}", flush=True)
        ev.close()

    tot_in = sum(r["in_box"] for r in recs)
    tot_n = sum(r["n_items"] for r in recs)
    tot_ok = sum(r["picks_ok"] for r in recs)
    tot_att = sum(r["attempts"] for r in recs)
    print(f"\n=== SUMMARY ({len(recs)} cluttered 8-10 item unseen scenes, {time.time()-t0:.1f}s) ===", flush=True)
    print(f"Total objects placed in box: {tot_in}/{tot_n} ({100*tot_in/max(1,tot_n):.1f}%)", flush=True)
    print(f"Per-attempt RL lift rate:    {tot_ok}/{tot_att} ({100*tot_ok/max(1,tot_att):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
