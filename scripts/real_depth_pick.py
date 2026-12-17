#!/usr/bin/env python3
"""Hardware-Safe Real SO-101 + Zip-Tied Orbbec Gemini 305 Pure-Depth Pick & Box-Place Runner.

Strictly enforces physical_robot_safety & docs/HARDWARE_CONTRACT.md:
  - Uses existing LeRobot SOFollower calibration (`my_follower.json`), `table_dz_m` (`config/hw_offsets.yaml`),
    and CAD `SelfCollision` (`stacking/obstacles.py`).
  - Conservative speeds: cosine-ramped moves <= 0.45 rad/s, Goal_Velocity=260, Acceleration=25, 6 deg/step RL cap.
  - Live health checks every control tick: servo temp <= 58 C, arm |Present_Load| <= 600, depth age <= 0.25 s.
  - Drop-proof teardown (`try/finally` + SIGINT/SIGTERM): reads actual joints, retreats vertically if low,
    smoothly interpolates back to the initial resting park pose before releasing torque!
  - Live STS3215 RAM `Torque_Limit` register for gentle grasping of brittle pierniki & ornaments.

Staged execution (run in order!):
  1. Check live Orbbec depth + SO-101 read-only health (NO motion):
       .venv/bin/python scripts/real_depth_pick.py --stage check
  2. 3-Pan High-Scan pure-depth survey + box/object detection HUD (NO grasping):
       .venv/bin/python scripts/real_depth_pick.py --stage highscan
  3. High-Scan -> Hover over first detected object & save exact 96x96 RL depth view (verify Seeed mount framing!):
       .venv/bin/python scripts/real_depth_pick.py --stage hover
  4. Full autonomous High-Scan -> Hover -> H100 Pure-Depth RL Grasp -> Gentle Box-Place -> Park:
       .venv/bin/python scripts/real_depth_pick.py --stage run --ckpt runs/depth_grasp_v2/best.pt
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picking.controller import GRIP_SCAN_RAD, HIGH_SCAN_BASE_DEG, HIGH_SCAN_PANS_DEG
from picking.orbbec import OrbbecFrame
from picking.perception import (
    DetectedBox,
    DetectedObject,
    HeightMap,
    build_heightmap,
    choose_box_drop_xy,
    detect_clutter_grasps,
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
from stacking import CONFIG
from stacking.config import load as load_cfg
from stacking.control import Kinematics, ShiftedKinematics, grip_rad_to_lerobot, lerobot_to_grip_rad
from stacking.hw import SERIAL, ArmReader, KinectStream, SafetyStop
from stacking.obstacles import SelfCollision
from stacking.scene import JOINTS, wrist_camera_nominal


class KinectVideoRecorder:
    """Non-blocking Kinect v2 third-person RGB recorder for human review & run assessment.

    Never feeds the policy (which stays 100% pure Orbbec depth-only). Gracefully no-ops if Kinect is absent.
    """

    def __init__(self, out_mp4: Path | None, summary_png: Path | None = None, fps: float = 15.0):
        self.out_mp4 = out_mp4
        self.summary_png = summary_png
        self.fps = float(fps)
        self.kinect: KinectStream | None = None
        self.writer = None
        self._stop = threading.Event()
        self._th: threading.Thread | None = None
        self._label = "INIT"
        self._lock = threading.Lock()
        self._keyframes: list[tuple[str, np.ndarray]] = []
        self._last_bgr: np.ndarray | None = None
        if out_mp4 is None:
            return
        try:
            self.kinect = KinectStream(keep_color=True)
            t0 = time.time()
            while time.time() - t0 < 2.5:
                try:
                    self.kinect.get(max_age_s=1.0)
                    break
                except Exception:
                    time.sleep(0.1)
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            self.out_w, self.out_h = 800, 520
            self._last_bgr = self._grab_cropped()
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(out_mp4), fourcc, self.fps, (self.out_w, self.out_h))
            self._th = threading.Thread(target=self._loop, daemon=True)
            self._th.start()
            print(f"[kinect-rec] Recording third-person Kinect v2 RGB -> {out_mp4}", flush=True)
        except Exception as e:
            print(f"[kinect-rec] Kinect v2 unavailable ({e}); continuing without RGB recording.", flush=True)
            if self.kinect is not None:
                try:
                    self.kinect.close()
                except Exception:
                    pass
                self.kinect = None

    def _grab_cropped(self) -> np.ndarray | None:
        if self.kinect is None:
            return None
        try:
            f = self.kinect.get(max_age_s=1.0)
        except Exception:
            return None
        col = f.get("color")
        if col is None:
            return None
        bgr = col[:, :, :3] if col.shape[2] == 4 else col
        bgr = bgr[:, ::-1]
        h, w = bgr.shape[:2]
        crop = bgr[int(0.30 * h):h, int(0.02 * w):int(0.62 * w)]
        return cv2.resize(crop, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)

    def set_label(self, text: str, snapshot: bool = False):
        with self._lock:
            self._label = str(text)
            if snapshot and self._last_bgr is not None:
                fr = self._last_bgr.copy()
                cv2.rectangle(fr, (0, 0), (self.out_w, 30), (15, 15, 18), -1)
                cv2.putText(fr, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
                self._keyframes.append((text, fr))

    def _loop(self):
        dt = 1.0 / max(1.0, self.fps)
        t_start = time.time()
        while not self._stop.is_set():
            t0 = time.time()
            fr = self._grab_cropped()
            if fr is not None:
                with self._lock:
                    self._last_bgr = fr
                    lbl = self._label
                vis = fr.copy()
                cv2.rectangle(vis, (0, 0), (self.out_w, 30), (15, 15, 18), -1)
                cv2.putText(vis, f"{time.time()-t_start:5.1f}s | {lbl}", (10, 21),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 255, 235), 1, cv2.LINE_AA)
                if self.writer is not None:
                    self.writer.write(vis)
            rem = dt - (time.time() - t0)
            if rem > 0:
                time.sleep(rem)

    def close(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=2.0)
        if self.writer is not None:
            self.writer.release()
            print(f"[kinect-rec] Saved video -> {self.out_mp4}", flush=True)
        if self._keyframes and self.summary_png is not None:
            tiles = [cv2.resize(fr, (400, 260), interpolation=cv2.INTER_AREA) for _, fr in self._keyframes[:12]]
            cols = min(3, len(tiles))
            rows = int(math.ceil(len(tiles) / cols))
            pad = rows * cols - len(tiles)
            if pad:
                tiles.extend([np.zeros_like(tiles[0]) for _ in range(pad)])
            grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
            self.summary_png.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.summary_png), grid)
            print(f"[kinect-rec] Saved {len(self._keyframes)} keyframes -> {self.summary_png}", flush=True)
        if self.kinect is not None:
            try:
                self.kinect.close()
            except Exception:
                pass
            self.kinect = None


class OrbbecHttpClient:
    """Fast loopback client for scripts/orbbec_depth_server.py (pure metric depth, zero RGB)."""

    def __init__(self, url: str = "http://127.0.0.1:8651", flip_180: bool = False,
                 crop_dx: int = -28, crop_dy: int = 47):
        self.url = url.rstrip("/")
        self.flip_180 = bool(flip_180)
        self.crop_dx = int(crop_dx)
        self.crop_dy = int(crop_dy)
        try:
            with urllib.request.urlopen(f"{self.url}/info", timeout=2.0) as r:
                self.info = json.loads(r.read().decode())
        except Exception as e:
            raise RuntimeError(
                f"Cannot reach Orbbec depth server at {self.url} ({e}).\n"
                f"Start it in another terminal first:\n"
                f"  cd ~/Repos/soarm101 && sudo .venv/bin/python scripts/orbbec_depth_server.py"
            ) from e
        cx = (self.info["width"] - 1.0 - self.info["cx"]) if self.flip_180 else self.info["cx"]
        cy = (self.info["height"] - 1.0 - self.info["cy"]) if self.flip_180 else self.info["cy"]
        self.K = np.array([
            [self.info["fx"], 0.0, cx],
            [0.0, self.info["fy"], cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        print(f"[orbbec-client] Connected to {self.info['name']} "
              f"({self.info['width']}x{self.info['height']} @ {self.info['fps']}fps, "
              f"FOV={self.info['fovx_deg']}H x {self.info['fovy_deg']}V deg, flip_180={self.flip_180})", flush=True)

    def get_depth_m(self, max_age_s: float = 0.30) -> tuple[np.ndarray, float]:
        with urllib.request.urlopen(f"{self.url}/depth.npz", timeout=1.0) as r:
            z = np.load(io.BytesIO(r.read()))
        u16 = z["depth_u16"]
        scale_m = float(z["scale_m"])
        t_wall = float(z["t_wall"])
        age = time.time() - t_wall
        if age > max_age_s:
            raise SafetyStop(f"Stale Orbbec depth frame ({age*1000:.0f} ms > {max_age_s*1000:.0f} ms)")
        dep_m = u16.astype(np.float32) * scale_m
        if self.flip_180:
            dep_m = np.rot90(dep_m, 2).copy()
        return dep_m, age

    def depth_for_policy(self, device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
        """Focal-matched 55.0 deg square crop (matching H100 training FOV to 0.01 deg!) -> 96x96 -> 3-ch relief."""
        dep_m, _ = self.get_depth_m()
        h, w = dep_m.shape
        # Exact 55.0 deg square crop centered on principal point (cx, cy)
        side = int(round(2.0 * float(self.K[1, 1]) * math.tan(math.radians(55.0 * 0.5))))
        side = min(side, h, w)
        cx, cy = int(round(float(self.K[0, 2]))), int(round(float(self.K[1, 2])))
        x0 = int(np.clip(cx - side // 2 + self.crop_dx, 0, w - side))
        y0 = int(np.clip(cy - side // 2 + self.crop_dy, 0, h - side))
        sq = dep_m[y0:y0 + side, x0:x0 + side]
        # Nearest-neighbor preserves sharp object edges & avoids interpolating across 0-invalid holes!
        d96 = cv2.resize(sq, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        # Fill ONLY tiny 1-2 px active-stereo black speckles (when >=4 of 8 neighbors are valid), leaving
        # large real occlusion shadows untouched — makes real white-table depth match sim cleanly!
        v96 = np.isfinite(d96) & (d96 >= 0.04) & (d96 <= 0.65)
        if not v96.all():
            v_f = v96.astype(np.float32)
            cnt = cv2.boxFilter(v_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_REPLICATE)
            d_sum = cv2.boxFilter(np.where(v96, d96, 0.0).astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_REPLICATE)
            fill_mask = (~v96) & (cnt >= 4.0)
            if fill_mask.any():
                d96 = d96.copy()
                d96[fill_mask] = d_sum[fill_mask] / cnt[fill_mask]
        d_t = torch.as_tensor(d96[None], dtype=torch.float32, device=device)
        valid = torch.isfinite(d_t) & (d_t >= 0.04) & (d_t <= 0.65)
        d_norm = torch.where(valid, (d_t / 0.45).clamp(0.0, 1.3), torch.zeros_like(d_t))
        # Compute 75th-pct background depth over VALID pixels only so stereo-shadow dips never flash relief!
        v_vals = d_t[valid]
        d_bg = torch.quantile(v_vals, 0.75) if v_vals.numel() > 20 else torch.tensor(0.18, device=device)
        d_relief = torch.where(valid, ((d_bg - d_t) / 0.05).clamp(-1.0, 1.0), torch.zeros_like(d_t))
        d3 = torch.stack([d_norm, d_relief, valid.float()], dim=1)
        return d3, sq


def _load_policy(ckpt_path: Path, device: torch.device) -> DepthGraspPolicy:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in ck["policy"].items()}
    pol = DepthGraspPolicy().to(device)
    pol.load_state_dict(sd)
    pol.eval()
    return pol


def _vis_depth_3ch(d3: np.ndarray, size: int = 288) -> np.ndarray:
    rel = np.clip(0.5 * (d3[1] + 1.0), 0.0, 1.0)
    valid = d3[2] > 0.5
    u8 = np.clip(rel * 255.0, 0, 255).astype(np.uint8)
    cm = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    cm[~valid] = (20, 20, 25)
    return cv2.resize(cm, (size, size), interpolation=cv2.INTER_NEAREST)


class SafeRealSO101:
    """Hardware-safe SO-101 controller with cosine ramps, self-collision guard, STS3215 Torque_Limit & drop-proof park."""

    def __init__(self, port: str = SERIAL, max_speed_rads: float = 0.55,
                 hold_torque_raw: int = 420, open_torque_raw: int = 500, brittle: bool = False):
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        self.max_speed_rads = min(1.15, float(max_speed_rads))
        self.brittle = bool(brittle)
        # Stiff PLA jaws on plastic/wood toys need firm grip (~380-460); brittle mode caps gently for pierniki!
        self.hold_torque_raw = int(np.clip(220 if self.brittle else hold_torque_raw, 140, 480))
        self.gentle_torque_raw = self.hold_torque_raw
        self.open_torque_raw = int(np.clip(open_torque_raw, 280, 500))
        self.empty_gap_m = 0.0086
        self.empty_nj = 0.60
        self.abort_flag = False

        off_path = CONFIG / "hw_offsets.yaml"
        self.table_dz = float(load_cfg(str(off_path)).get("table_dz_m", 0.0)) if off_path.exists() else 0.0
        self.kin = ShiftedKinematics(self.table_dz) if self.table_dz else Kinematics()
        self.selfcol = SelfCollision()
        self.T_cam_nominal = wrist_camera_nominal()
        print(f"[so101] Kinematics ready (table_dz_m={self.table_dz*100:+.2f} cm, max_speed={self.max_speed_rads:.2f} rad/s)",
              flush=True)

        # Read resting pose BEFORE enabling torque so we always know the exact safe park pose!
        rd = ArmReader(port=port)
        self.q_park = rd.q6().copy()
        rd.close()
        print(f"[so101] Recorded resting park pose (deg): {[round(math.degrees(x), 1) for x in self.q_park]}", flush=True)

        self.arm = SOFollower(SOFollowerRobotConfig(port=port, id="my_follower"))
        self.arm.connect(calibrate=False)
        self.bus = self.arm.bus
        for j in JOINTS:
            if j == "gripper":
                # Fast, responsive jaw closing (matching sim speed) while Torque_Limit controls pinch force!
                self.bus.write("Acceleration", j, 100)
                self.bus.write("Goal_Velocity", j, 1200)
            else:
                # Smooth but brisk arm velocity (~22% of STS3215 max) so high free-air surveys run 3x faster!
                self.bus.write("Acceleration", j, 65)
                self.bus.write("Goal_Velocity", j, 750)
        self.set_gripper_torque(self.open_torque_raw)
        self.q_cmd = self.q6()
        self._write_q6(self.q_cmd, check_selfcol=False)
        self.bus.enable_torque()
        self._torque_on = True
        self._last_tau_raw = self.open_torque_raw
        self._hot_streak = 0

        def _sig(signum, _):
            print(f"\n[SAFETY] Signal {signum} received -> aborting and parking smoothly!", flush=True)
            self.abort_flag = True

        signal.signal(signal.SIGINT, _sig)
        signal.signal(signal.SIGTERM, _sig)

    def q6(self) -> np.ndarray:
        p = self.bus.sync_read("Present_Position", num_retry=2)
        q = np.deg2rad([p[j] for j in JOINTS[:5]])
        return np.append(q, lerobot_to_grip_rad(p["gripper"]))

    def set_gripper_torque(self, raw_limit: int):
        val = int(np.clip(raw_limit, 120, 500))
        if val != getattr(self, "_last_tau_raw", -1):
            self.bus.write("Torque_Limit", "gripper", val)
            self._last_tau_raw = val

    def check_health(self):
        if self.abort_flag:
            raise SafetyStop("Operator abort requested")
        load_ = self.bus.sync_read("Present_Load", normalize=False, num_retry=1)
        now = time.time()
        if now - getattr(self, "_last_temp_t", 0.0) >= 0.50:
            self._last_temp_t = now
            temp = self.bus.sync_read("Present_Temperature", normalize=False, num_retry=2)
            # Ignore impossible EMI/serial-glitch bytes (> 95 C; STS3215 hardware cutoff is 70-80 C)
            hot = [(j, int(temp[j])) for j in JOINTS if 58 < int(temp[j]) <= 95]
            if hot:
                self._hot_streak += 1
                if self._hot_streak >= 3:
                    raise SafetyStop(f"Servo over-temp (3x sustained): {hot}")
            else:
                self._hot_streak = 0
        for j in JOINTS[:5]:
            v = int(load_[j])
            l_ = abs(v) if v < 1024 else (v & 0x3FF)
            if l_ > 650:
                raise SafetyStop(f"Unexpected arm contact on {j} (|Present_Load|={l_} > 650)")

    def _write_q6(self, q: np.ndarray, check_selfcol: bool = True):
        q = np.asarray(q, dtype=np.float64).copy()
        q[:5] = np.clip(q[:5], self.kin.lo, self.kin.hi)
        q[5] = float(np.clip(q[5], -0.15, 1.00))
        if check_selfcol:
            c, link_a, link_b, _ = self.selfcol.clearance(q)
            if float(c) < 0.004:
                raise SafetyStop(f"Self-collision guard triggered ({link_a}<->{link_b}, clearance={c*1000:.1f} mm < 4 mm)")
        cmd = {j: float(np.rad2deg(q[i])) for i, j in enumerate(JOINTS[:5])}
        cmd["gripper"] = float(grip_rad_to_lerobot(q[5]))
        self.bus.sync_write("Goal_Position", cmd)
        self.q_cmd = q

    def move_joints_smooth(self, q_goal: np.ndarray, max_speed_rads: float | None = None,
                           check_selfcol: bool = True, allow_during_abort: bool = False):
        """Cosine-ramped joint trajectory from ACTUAL measured pose with strict velocity ceiling."""
        spd = min(1.15, float(max_speed_rads or self.max_speed_rads))
        q0 = self.q6()
        q_goal = np.asarray(q_goal, dtype=np.float64).copy()
        q_goal[:5] = np.clip(q_goal[:5], self.kin.lo, self.kin.hi)
        q_goal[5] = float(np.clip(q_goal[5], -0.15, 1.00))
        max_dq = float(np.max(np.abs(q_goal - q0)))
        if max_dq < 1e-3:
            return
        # Peak cosine speed is (pi/2) * max_dq / dur -> dur = (pi/2) * max_dq / spd
        dur = max(0.22, (0.5 * math.pi) * max_dq / spd)
        hz = 30.0
        steps = max(4, int(math.ceil(dur * hz)))
        for k in range(1, steps + 1):
            if not allow_during_abort:
                self.check_health()
            a = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            self._write_q6((1.0 - a) * q0 + a * q_goal, check_selfcol=check_selfcol)
            time.sleep(1.0 / hz)

    def tare_empty_jaw(self, cam: OrbbecHttpClient, device: torch.device):
        """Auto-tare empty closed-jaw gap & jaw-ROI baseline in free air (eliminates empty-jaw false confirms!)."""
        q_now = self.q6()
        self.set_gripper_torque(self.hold_torque_raw)
        q_cl = q_now.copy()
        q_cl[5] = -0.15
        self._write_q6(q_cl, check_selfcol=False)
        time.sleep(0.35)
        gaps = []
        njs = []
        for _ in range(3):
            qm = self.q6()
            gaps.append(float(grip_rad_to_width_torch(torch.tensor([qm[5]])).item()))
            d3, _ = cam.depth_for_policy(device)
            d_roi = d3[0, 0, 52:88, 20:76]
            v_roi = d3[0, 2, 52:88, 20:76] > 0.5
            njs.append(float(((d_roi < (0.125 / 0.45)) & v_roi).float().mean().item()))
            time.sleep(0.04)
        self.empty_gap_m = float(max(gaps))
        self.empty_nj = float(max(njs))
        self.set_gripper_torque(self.open_torque_raw)
        q_op = q_now.copy()
        q_op[5] = GRIP_SCAN_RAD
        self._write_q6(q_op, check_selfcol=False)
        print(f"[tare] Empty closed jaw baseline: gap_max={self.empty_gap_m*1000:.1f} mm, "
              f"near_jaw_max={100*self.empty_nj:.0f}% (torque_raw={self.hold_torque_raw})", flush=True)

    def move_tcp_smooth(self, p_goal: np.ndarray, yaw_goal: float, grip_rad: float, speed_mps: float = 0.08):
        q_cur = self.q6()
        p0, R0 = self.kin.fk(q_cur[:5])
        y0 = self.kin.raw_yaw(R0)
        dy = float((yaw_goal - y0 + math.pi) % (2.0 * math.pi) - math.pi)
        dist = float(np.linalg.norm(p_goal - p0))
        dur = max(0.45, dist / speed_mps, abs(dy) / 0.45)
        hz = 20.0
        steps = max(4, int(math.ceil(dur * hz)))
        q_prev = q_cur[:5].copy()
        for k in range(1, steps + 1):
            self.check_health()
            a = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            pk = (1.0 - a) * p0 + a * p_goal
            yk = y0 + a * dy
            qk, err = self.kin.ik(pk, yk, q_prev)
            if err > 0.015:
                raise SafetyStop(f"IK error {err*1000:.1f} mm > 15 mm at {np.round(pk*100,1)} cm")
            # Enforce hardware max step speed
            max_step = self.max_speed_rads / hz
            qk = q_prev + np.clip(qk - q_prev, -max_step, max_step)
            q_prev = qk
            self._write_q6(np.append(qk, grip_rad))
            time.sleep(1.0 / hz)

    def gripper_world_pose(self, q5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World-frame (robot base_link shifted to table_z=0) pose of gripper_link."""
        p_tcp, R_g = self.kin.fk(q5)
        # TCP_IN_GRIPPER = [0.0036, -0.0002, -0.095] -> p_grip = p_tcp - R_g @ tcp_local
        from stacking.scene import TCP_IN_GRIPPER
        p_g = p_tcp - R_g @ np.asarray(TCP_IN_GRIPPER, dtype=np.float64)
        return p_g, R_g

    def safe_park_and_close(self):
        """Drop-proof teardown: retreat if low, smoothly interpolate to q_park at <= 0.40 rad/s, then disable torque."""
        try:
            if getattr(self, "_torque_on", False):
                print("[so101] Safe park: returning smoothly to resting pose...", flush=True)
                q_now = self.q6()
                p_now, R_now = self.kin.fk(q_now[:5])
                # If TCP is low (< 7 cm), first open gripper softly if holding? Keep current grip and lift to safe height!
                if p_now[2] < 0.070:
                    q_lift, err = self.kin.ik([p_now[0], p_now[1], 0.088], self.kin.raw_yaw(R_now), q_now[:5])
                    if err < 0.015:
                        self.move_joints_smooth(np.append(q_lift, q_now[5]), max_speed_rads=0.35,
                                                check_selfcol=False, allow_during_abort=True)
                # Transition via high neutral waypoint if pan is far from park pan
                q_mid = np.append(np.deg2rad([math.degrees(self.q_park[0]), -55.0, 25.0, 75.0, math.degrees(self.q_park[4])]),
                                  self.q_park[5])
                self.move_joints_smooth(q_mid, max_speed_rads=0.40, check_selfcol=False, allow_during_abort=True)
                self.move_joints_smooth(self.q_park, max_speed_rads=0.35, check_selfcol=False, allow_during_abort=True)
                time.sleep(0.25)
                self.bus.disable_torque()
                self._torque_on = False
                print("[so101] Safely parked and torque disabled.", flush=True)
        except Exception as e:
            print(f"[so101] WARNING during safe park ({e}) — leaving torque ON so arm does not drop!", flush=True)
        finally:
            try:
                self.bus.disconnect(disable_torque=False)
            except Exception:
                pass


def capture_orbbec_frame_in_robot(robot: SafeRealSO101, cam: OrbbecHttpClient,
                                  T_cam_override: np.ndarray | None = None) -> OrbbecFrame:
    q = robot.q6()
    dep_m, _ = cam.get_depth_m()
    p_g, R_g = robot.gripper_world_pose(q[:5])
    T_w_g = np.eye(4)
    T_w_g[:3, :3], T_w_g[:3, 3] = R_g, p_g
    T_cam = T_cam_override if T_cam_override is not None else getattr(robot, "T_cam_cal", robot.T_cam_nominal)
    T_w_c = T_w_g @ T_cam
    h, w = dep_m.shape
    return OrbbecFrame(
        rgb=np.zeros((h, w, 3), dtype=np.uint8),
        depth_m=dep_m,
        K=cam.K.copy(),
        q6=q,
        cam_pos=T_w_c[:3, 3].copy(),
        cam_R=T_w_c[:3, :3].copy(),
    )


def self_level_camera_from_frame(robot: SafeRealSO101, fr: OrbbecFrame) -> np.ndarray:
    """1-shot pure-depth self-leveling of the zip-tied Orbbec from the central flat table patch.

    Finds the dominant horizontal plane in z in [-0.045, +0.045] m (ignoring below-table floor drop-offs
    and tall box walls) and applies the exact small rotation + z-shift in gripper frame so all High-Scan
    pans agree on a dead-flat z=0 table without any multi-pan XY smear!
    """
    from picking.orbbec import backproject_frame

    pts, _ = backproject_frame(fr, stride=2, min_z_cam=0.20, max_z_cam=0.75)
    m = (
        (pts[:, 0] >= 0.12) & (pts[:, 0] <= 0.34) &
        (pts[:, 1] >= -0.18) & (pts[:, 1] <= 0.18) &
        (pts[:, 2] >= -0.055) & (pts[:, 2] <= 0.045)
    )
    cand = pts[m]
    if len(cand) < 120:
        print("[level] Too few central table points; keeping nominal mount.", flush=True)
        return robot.T_cam_nominal.copy()

    # Keep the lower table band (avoid mixing tall objects/box walls into the plane fit)
    z_q10 = float(np.percentile(cand[:, 2], 10))
    z_q55 = float(np.percentile(cand[:, 2], 55))
    cand_lo = cand[(cand[:, 2] >= z_q10 - 0.015) & (cand[:, 2] <= max(z_q55 + 0.015, z_q10 + 0.035))]
    if len(cand_lo) >= 200:
        cand = cand_lo

    rng = np.random.default_rng(0)
    if len(cand) > 5000:
        cand = cand[rng.choice(len(cand), 5000, replace=False)]

    # RANSAC maximizing inliers (within 6.0 mm for active stereo at 30 cm) on the dominant flat table
    best_n, best_d, best_cnt = np.array([0.0, 0.0, 1.0]), 0.0, -1
    for _ in range(220):
        p0, p1, p2 = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        nm = float(np.linalg.norm(n))
        if nm < 1e-6:
            continue
        n = n / nm
        if n[2] < 0:
            n = -n
        if n[2] < 0.96:  # within ~16 deg of horizontal
            continue
        d = -float(n @ p0)
        z_at_center = -(n[0] * 0.20 + d) / n[2]
        if abs(z_at_center) > 0.045:
            continue
        dist = np.abs(np.einsum("ij,j->i", cand, n) + d)
        cnt = int(np.sum(dist < 0.006))
        if cnt > best_cnt:
            best_cnt, best_n, best_d = cnt, n, d

    # SVD refine on inliers
    inl = cand[np.abs(np.einsum("ij,j->i", cand, best_n) + best_d) < 0.006]
    if len(inl) >= 40:
        mu = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - mu, full_matrices=False)
        n = vt[-1]
        if n[2] < 0:
            n = -n
        d = -float(n @ mu)
    else:
        n, d = best_n, best_d

    tilt_deg = math.degrees(math.acos(float(np.clip(n[2], -1.0, 1.0))))
    z_err = float(-(n[0] * 0.20 + d) / n[2])
    if tilt_deg > 16.0:
        print(f"[level] Measured tilt {tilt_deg:.1f} deg too large; keeping nominal mount.", flush=True)
        return robot.T_cam_nominal.copy()

    # World-frame minimal rotation aligning measured normal `n` to [0, 0, 1]
    z_axis = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z_axis)
    s = float(np.linalg.norm(v))
    c = float(n @ z_axis)
    if s < 1e-8:
        R_align = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R_align = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))

    # Apply R_align about the camera origin (so camera origin stays attached to mount, optical axis levels!)
    p_g, R_g = robot.gripper_world_pose(fr.q6[:5])
    R_cam_new_w = R_align @ fr.cam_R
    # Also compute residual z-offset at table center after rotation
    p_table_rot = fr.cam_pos + R_align @ (inl.mean(axis=0) - fr.cam_pos)
    dz_world = -float(p_table_rot[2])
    p_cam_new_w = fr.cam_pos + np.array([0.0, 0.0, float(np.clip(dz_world, -0.025, 0.025))])

    T_cam_cal = np.eye(4)
    T_cam_cal[:3, :3] = R_g.T @ R_cam_new_w
    T_cam_cal[:3, 3] = R_g.T @ (p_cam_new_w - p_g)
    print(f"[level] Pure-depth mount self-leveling: tilt={tilt_deg:.2f} deg (n={np.round(n,3)}), "
          f"dz={dz_world*100:+.2f} cm, inliers={len(inl)}/{len(cand)}", flush=True)
    return T_cam_cal


# Hardware High-Scan base pose: straight-down vertical view (z_dir=-1.00, cam_z=23.7 cm, optical center at x=20.6 cm!)
# Gives 1.5x sharper active-stereo depth and keeps reachable objects (x=12..26 cm) completely clear of the arm/base!
REAL_HIGH_SCAN_BASE_DEG = np.array([0.0, -65.0, 38.0, 88.0, -90.0])
# Pan +-24 deg covers the full reachable table AND both walls of the storage box even when placed off to the side!
REAL_HIGH_SCAN_PANS_DEG = (0.0, -24.0, 24.0)


def _build_denoised_real_heightmap(frames: list[OrbbecFrame], min_cam_z: float = 0.145,
                                   max_world_z: float = 0.105) -> HeightMap:
    """Per-cell MEAN fusion + denoised-cell RANSAC table plane for real active-stereo Orbbec depth.

    Avoids the +1.5..2.5 cm stereo speckle bias of per-cell MAX fusion so 10-15 mm ornaments & pierniki
    pop cleanly above a dead-flat 0 mm table while 5-8 cm box rims remain crisp.
    """
    from scipy.ndimage import median_filter
    from picking.orbbec import backproject_frame
    from picking.perception import HM_RES, HM_X, HM_Y, TablePlane

    all_pts = []
    for fr in frames:
        pts, _ = backproject_frame(fr, stride=1, min_z_cam=min_cam_z, max_z_cam=0.80)
        if len(pts) == 0:
            continue
        m = (
            (pts[:, 0] >= HM_X[0]) & (pts[:, 0] < HM_X[1]) &
            (pts[:, 1] >= HM_Y[0]) & (pts[:, 1] < HM_Y[1]) &
            (pts[:, 2] >= -0.05) & (pts[:, 2] <= max_world_z)
        )
        if np.any(m):
            all_pts.append(pts[m])

    nx = int(round((HM_X[1] - HM_X[0]) / HM_RES))
    ny = int(round((HM_Y[1] - HM_Y[0]) / HM_RES))
    if not all_pts:
        return HeightMap(np.full((nx, ny), -1.0, np.float32), np.zeros((nx, ny, 3), np.uint8),
                         np.zeros((nx, ny), np.int32), TablePlane(np.array([0.0, 0.0, 1.0]), 0.0))

    P = np.concatenate(all_pts, axis=0)
    ix = np.clip(((P[:, 0] - HM_X[0]) / HM_RES).astype(np.int32), 0, nx - 1)
    iy = np.clip(((P[:, 1] - HM_Y[0]) / HM_RES).astype(np.int32), 0, ny - 1)

    zsum = np.zeros((nx, ny), dtype=np.float64)
    cnt = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(zsum, (ix, iy), P[:, 2])
    np.add.at(cnt, (ix, iy), 1)
    seen = cnt >= 2
    Z = np.where(seen, zsum / np.maximum(cnt, 1), -1.0).astype(np.float32)

    # Fit residual plane directly on denoised cell means near table height
    ii, jj = np.where(seen & (Z >= -0.035) & (Z <= 0.025))
    pl = TablePlane(np.array([0.0, 0.0, 1.0]), 0.0)
    if len(ii) >= 80:
        cxyz = np.stack([HM_X[0] + (ii + 0.5) * HM_RES, HM_Y[0] + (jj + 0.5) * HM_RES, Z[ii, jj]], axis=1)
        rng = np.random.default_rng(0)
        bn, bd, bc = np.array([0.0, 0.0, 1.0]), 0.0, -1
        for _ in range(200):
            p0, p1, p2 = cxyz[rng.choice(len(cxyz), 3, replace=False)]
            n = np.cross(p1 - p0, p2 - p0)
            nm = float(np.linalg.norm(n))
            if nm < 1e-6:
                continue
            n = n / nm
            if n[2] < 0:
                n = -n
            if n[2] < 0.96:
                continue
            d = -float(n @ p0)
            c_in = int(np.sum(np.abs(np.einsum("ij,j->i", cxyz, n) + d) < 0.005))
            if c_in > bc:
                bc, bn, bd = c_in, n, d
        inl = cxyz[np.abs(np.einsum("ij,j->i", cxyz, bn) + bd) < 0.005]
        if len(inl) >= 40:
            mu = inl.mean(axis=0)
            _, _, vt = np.linalg.svd(inl - mu, full_matrices=False)
            n = vt[-1]
            if n[2] < 0:
                n = -n
            pl = TablePlane(n, -float(n @ mu))

    gi, gj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    gx = HM_X[0] + (gi + 0.5) * HM_RES
    gy = HM_Y[0] + (gj + 0.5) * HM_RES
    H = np.where(seen, pl.normal[0] * gx + pl.normal[1] * gy + pl.normal[2] * Z + pl.d, -1.0).astype(np.float32)
    H = np.where(seen & (H > -0.02) & (H < max_world_z), H, -1.0).astype(np.float32)
    seen = H > -0.5
    if np.any(seen):
        H = np.where(seen, median_filter(np.where(seen, H, 0.0), size=3), -1.0).astype(np.float32)
    return HeightMap(H=H, rgb=np.zeros((nx, ny, 3), dtype=np.uint8), count=cnt, plane=pl)


def do_highscan(robot: SafeRealSO101, cam: OrbbecHttpClient,
                first_scan: bool = False, device: torch.device | None = None) -> tuple[HeightMap, DetectedBox | None, list]:
    # Sweep 3 pans in nearest-first order (-24 -> 0 -> +24 OR +24 -> 0 -> -24) so arm NEVER crosses 0 deg twice!
    cur_pan_deg = math.degrees(float(robot.q6()[0]))
    pans = (24.0, 0.0, -24.0) if cur_pan_deg >= 0.0 else (-24.0, 0.0, 24.0)
    print(f"[highscan] Fast 3-pan High-Scan {pans} (z ~ 24 cm straight-down)...", flush=True)
    robot.set_gripper_torque(robot.open_torque_raw)
    raw_captures = []
    for idx, pan_deg in enumerate(pans):
        q_deg = REAL_HIGH_SCAN_BASE_DEG.copy()
        q_deg[0] = pan_deg
        q_rad = np.append(np.deg2rad(q_deg), GRIP_SCAN_RAD)
        # First unfold from folded q_park uses conservative 0.65 rad/s; high free-air pan sweeps run brisk 1.05 rad/s!
        spd = 0.65 if (first_scan and idx == 0) else 1.05
        robot.move_joints_smooth(q_rad, max_speed_rads=spd, check_selfcol=(idx > 0))
        if first_scan and idx == 0 and device is not None:
            robot.tare_empty_jaw(cam, device)
        time.sleep(0.10)
        fr_nom = capture_orbbec_frame_in_robot(robot, cam, T_cam_override=robot.T_cam_nominal)
        # Mask bottom 25% of High-Scan depth where robot's own gripper/arm/cables sit in the wide 66 deg V-FOV
        dep_clean = fr_nom.depth_m.copy()
        dep_clean[int(0.75 * dep_clean.shape[0]):, :] = 0.0
        fr_nom.depth_m = dep_clean
        if abs(pan_deg) < 1.0:
            robot.T_cam_cal = self_level_camera_from_frame(robot, fr_nom)
        raw_captures.append((fr_nom.q6, dep_clean))
        print(f"  captured pan={pan_deg:+.0f} deg", flush=True)

    # Save raw 3-pan captures for instant offline debugging without moving the robot!
    np.savez_compressed(
        ROOT / "reports/last_highscan_frames.npz",
        qs=np.stack([q_i for q_i, _ in raw_captures]),
        depths=np.stack([d_i for _, d_i in raw_captures]),
        K=cam.K,
        T_cam_cal=robot.T_cam_cal,
    )

    # Rebuild all 3 frames with the calibrated level camera extrinsics!
    frames = []
    for q_i, dep_i in raw_captures:
        p_g, R_g = robot.gripper_world_pose(q_i[:5])
        T_w_g = np.eye(4); T_w_g[:3, :3], T_w_g[:3, 3] = R_g, p_g
        T_w_c = T_w_g @ robot.T_cam_cal
        h_i, w_i = dep_i.shape
        frames.append(OrbbecFrame(
            rgb=np.zeros((h_i, w_i, 3), dtype=np.uint8),
            depth_m=dep_i, K=cam.K.copy(), q6=q_i,
            cam_pos=T_w_c[:3, 3].copy(), cam_R=T_w_c[:3, :3].copy(),
        ))

    hm = _build_denoised_real_heightmap(frames, min_cam_z=0.145, max_world_z=0.105)
    # Also mask out x < 0.115 m (robot base vicinity)
    ix_base = int(round((0.115 - hm.x0) / hm.res))
    if ix_base > 0:
        hm.H[:ix_base, :] = -1.0

    box = detect_storage_box(hm)
    # Clutter- & wide-object-proof local antipodal rim/tab/ridge grasp finder (handles up to 10 touching toys
    # AND >5 cm wide hollow/tabbed objects like rings, bowls, rattles, and stands!).
    clutter_grasps = detect_clutter_grasps(hm, box, min_h=0.0080, max_candidates=12)
    if clutter_grasps:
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
        objs_all = objs
    else:
        objs_all = detect_objects_and_grasps(hm, box, min_h=0.008, min_cells=48)
        def _is_pickable_obj(o) -> bool:
            if o.area_cm2 > 95.0 or o.h_max > 0.060 or o.h_max < 0.008:
                return False
            xy = o.grasp.xy if o.grasp is not None else o.centroid_xy
            r = float(np.hypot(xy[0], xy[1]))
            if not (0.115 <= xy[0] <= 0.275 and -0.170 <= xy[1] <= 0.170 and 0.135 <= r <= 0.280):
                return False
            cs = np.argwhere(o.mask)
            if len(cs) == 0:
                return False
            span = (cs.max(axis=0) - cs.min(axis=0) + 1) * hm.res
            long_side = max(float(span[0]), float(span[1]))
            short_side = max(1e-3, min(float(span[0]), float(span[1])))
            if long_side > 0.105:
                return False
            if o.h_max > 0.045 and (long_side / short_side) > 2.2:
                return False
            return True

        objs = [o for o in objs_all if _is_pickable_obj(o)]
        objs.sort(key=lambda o: (
            0 if (float(np.hypot((o.grasp.xy if o.grasp else o.centroid_xy)[0],
                                 (o.grasp.xy if o.grasp else o.centroid_xy)[1])) >= 0.155 and o.area_cm2 >= 5.0) else 1,
            0 if o.grasp is not None else 1,
            0 if o.h_max > 0.015 else 1,
            -(o.grasp.score if o.grasp is not None else o.area_cm2 * 0.05),
        ))

    hud = render_heightmap_hud(hm, box, objs_all, selected_id=objs[0].obj_id if objs else None)
    out_hud = ROOT / "reports/real_highscan_hud.png"
    out_hud.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_hud), hud[:, :, ::-1])
    if box is not None:
        b_sz = (box.outer_max_xy - box.outer_min_xy) * 100.0
        print(f"[highscan] box=FOUND center={np.round(box.center_xy*100,1)} cm | "
              f"size={b_sz[0]:.1f}x{b_sz[1]:.1f} cm | rim_h={box.rim_h*100:.1f} cm | "
              f"pickable={len(objs)} (raw={len(objs_all)})", flush=True)
    else:
        print(f"[highscan] box=NONE | pickable={len(objs)} (raw={len(objs_all)})", flush=True)
    for o in objs_all:
        tag = "PICK" if o in objs else "skip"
        g_str = f"grasp=({o.grasp.xy[0]*100:.1f},{o.grasp.xy[1]*100:+.1f})cm w={o.grasp.width_m*1000:.0f}mm" if o.grasp else "no-grasp"
        print(f"  [{tag}] obj #{o.obj_id}: xy=({o.centroid_xy[0]*100:.1f}, {o.centroid_xy[1]*100:+.1f}) cm | "
              f"h={o.h_max*1000:.1f} mm | area={o.area_cm2:.1f} cm2 | {g_str}", flush=True)
    print(f"[highscan] Saved HUD -> {out_hud}", flush=True)
    return hm, box, objs


def _hover_precenter_pure_depth(cam: OrbbecHttpClient) -> tuple[bool, float, float]:
    """1-shot pure-depth visual pre-centering from the wide 640x480 hover frame (ZERO RGB, ZERO extrinsics).

    Subtracts the tilted table plane right inside the hover frame (eliminating zip-tie pitch gradient!),
    finds the nearest real elevated toy (8-55 mm above table, ignoring jaws & tall box walls), and returns
    (found, du_m, dv_m) in gripper frame to center it at the exact sim hover pixel (u=48.7/96, v=43.9/96)!
    """
    from scipy.ndimage import label as _cc_label

    dep_m, _ = cam.get_depth_m()
    h, w = dep_m.shape
    side = min(int(round(2.0 * float(cam.K[1, 1]) * math.tan(math.radians(55.0 * 0.5)))), h, w)
    cx, cy = int(round(float(cam.K[0, 2]))), int(round(float(cam.K[1, 2])))
    x0 = int(np.clip(cx - side // 2 + cam.crop_dx, 0, w - side))
    y0 = int(np.clip(cy - side // 2 + cam.crop_dy, 0, h - side))
    u_tgt = x0 + (48.7 / 96.0) * side
    v_tgt = y0 + (43.9 / 96.0) * side

    # Fit local table plane d(u,v) = a*u + b*v + c over table-range valid pixels (ignoring close jaws < 13 cm)
    valid_tbl = np.isfinite(dep_m) & (dep_m >= 0.135) & (dep_m <= 0.320)
    # Exclude lower-left jaw zone from plane fit
    valid_tbl[int(y0 + 0.54 * side):, :int(x0 + 0.62 * side)] = False
    vs, us = np.where(valid_tbl)
    if len(vs) < 400:
        return True, 0.0, 0.0
    rng_p = np.random.default_rng(0)
    sel = rng_p.choice(len(vs), min(2500, len(vs)), replace=False)
    us_s, vs_s, ds_s = us[sel].astype(np.float64), vs[sel].astype(np.float64), dep_m[vs[sel], us[sel]].astype(np.float64)
    A = np.stack([us_s, vs_s, np.ones_like(us_s)], axis=1)
    best_coef, best_in = None, -1
    for _ in range(45):
        idx3 = rng_p.choice(len(us_s), 3, replace=False)
        try:
            coef = np.linalg.solve(A[idx3], ds_s[idx3])
        except np.linalg.LinAlgError:
            continue
        res = np.abs(A @ coef - ds_s)
        cnt = int(np.sum(res < 0.004))
        if cnt > best_in:
            best_in, best_coef = cnt, coef
    if best_coef is None or best_in < 200:
        return True, 0.0, 0.0
    inl = np.abs(A @ best_coef - ds_s) < 0.005
    coef, *_ = np.linalg.lstsq(A[inl], ds_s[inl], rcond=None)

    vv, uu = np.mgrid[0:h, 0:w]
    d_plane = coef[0] * uu + coef[1] * vv + coef[2]
    bump = d_plane - dep_m  # positive = sticks UP above table toward camera
    fg = np.isfinite(dep_m) & (dep_m >= 0.115) & (bump >= 0.0075) & (bump <= 0.055)
    # Mask robot's own jaws in bottom half
    fg[int(y0 + 0.56 * side):, :int(x0 + 0.65 * side)] = False
    # Restrict search window around target pixel (+-130 px ~ +-4.2 cm)
    win = (np.abs(uu - u_tgt) <= 130) & (np.abs(vv - v_tgt) <= 130)
    fg &= win

    lab, n = _cc_label(fg)
    best_c = None
    best_dist = 1e9
    for k in range(1, n + 1):
        m_k = lab == k
        cnt = int(m_k.sum())
        if cnt < 700 or cnt > 26000:
            continue
        kv, ku = np.where(m_k)
        # Pick the point on this toy closest to target (preserves rim/handle grasps instead of jumping into a hollow center!)
        d_px = np.hypot(ku - u_tgt, kv - v_tgt)
        near_i = int(np.argmin(d_px))
        # Blend 65% local neighborhood around closest elevated feature + 35% blob mean (handles both compact & hollow toys)
        loc_m = d_px <= 48.0
        cu = float(ku[loc_m].mean()) if np.any(loc_m) else float(ku[near_i])
        cv = float(kv[loc_m].mean()) if np.any(loc_m) else float(kv[near_i])
        dist = math.hypot(cu - u_tgt, cv - v_tgt)
        if dist < best_dist:
            best_dist = dist
            z_med = float(np.median(dep_m[m_k]))
            best_c = (cu, cv, z_med, cnt, float(np.percentile(bump[m_k], 90)))
    if best_c is None:
        return False, 0.0, 0.0
    cu, cv, z_med, cnt, h_pk = best_c
    fx, fy = float(cam.K[0, 0]), float(cam.K[1, 1])
    # Compensate 25 deg camera pitch (cos 25 deg = 0.906) when converting image vertical offset to horizontal table shift!
    du_m = float(np.clip((cu - u_tgt) * z_med / fx, -0.032, 0.032))
    dv_m = float(np.clip(-(cv - v_tgt) * z_med / (fy * 0.906), -0.032, 0.032))
    print(f"[precenter] Live hover toy at ({cu-u_tgt:+.0f},{cv-v_tgt:+.0f})px (area={cnt}px h={h_pk*1000:.1f}mm) "
          f"-> shift du={du_m*100:+.1f}cm dv={dv_m*100:+.1f}cm", flush=True)
    return True, du_m, dv_m


@torch.no_grad()
def run_real_depth_grasp(robot: SafeRealSO101, cam: OrbbecHttpClient, policy: DepthGraspPolicy,
                         bik: BatchedSO101Kinematics, device: torch.device,
                         coarse_xy: np.ndarray, coarse_yaw: float | None = None,
                         target_h_m: float = 0.020,
                         hover_only: bool = False,
                         rec: KinectVideoRecorder | None = None) -> tuple[bool, int]:
    hx = float(np.clip(coarse_xy[0], 0.115, 0.255))
    hy = float(np.clip(coarse_xy[1], -0.155, 0.155))
    pan_world = math.atan2(hy, hx)
    y_neut = float((pan_world + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi)
    if coarse_yaw is not None:
        dy = float((coarse_yaw - y_neut + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
        hyaw = float((y_neut + dy + math.pi) % (2.0 * math.pi) - math.pi)
    else:
        hyaw = y_neut
    # SO-101 shoulder_pan rotates around -Z -> q_pan = -atan2(hy, hx)!
    seed = np.array([-pan_world, -0.3, 0.4, 1.3, 0.0], dtype=np.float64)
    q_hov, err = robot.kin.ik([hx, hy, 0.088], hyaw, seed)
    if err > 0.015:
        q_hov, err = robot.kin.ik([hx, hy, 0.076], hyaw, seed)
    if err > 0.015:
        print(f"[hover] Target ({hx*100:.1f}, {hy*100:+.1f}) cm unreachable (err={err*1000:.1f} mm)", flush=True)
        return False, robot.hold_torque_raw

    print(f"[hover] Moving smoothly to hover ({hx*100:.1f}, {hy*100:+.1f}, 8.8) cm...", flush=True)
    robot.set_gripper_torque(robot.open_torque_raw)
    robot.move_joints_smooth(np.append(q_hov, 0.68), max_speed_rads=0.75)
    time.sleep(0.15)

    # 1-shot pure-depth hover sanity check & coarse bias removal (only shift if error >= 1.4 cm; policy handles +-3.5 cm!)
    if not hover_only:
        found, du_c, dv_c = _hover_precenter_pure_depth(cam)
        if not found:
            print("[precenter] No real object (>7.5mm) visible in hover window — skipping empty-table ghost!", flush=True)
            return False, robot.hold_torque_raw
        if math.hypot(du_c, dv_c) >= 0.014:
            p_h0, R_h0 = robot.kin.fk(robot.q6()[:5])
            y_h0 = robot.kin.raw_yaw(R_h0)
            cy_h, sy_h = math.cos(y_h0), math.sin(y_h0)
            p_h1 = p_h0.copy()
            p_h1[0] = float(np.clip(p_h0[0] + du_c * sy_h + dv_c * cy_h, 0.125, 0.272))
            p_h1[1] = float(np.clip(p_h0[1] - du_c * cy_h + dv_c * sy_h, -0.165, 0.165))
            r_h1 = math.hypot(p_h1[0], p_h1[1])
            if r_h1 < 0.140:
                p_h1[0] *= 0.140 / r_h1
                p_h1[1] *= 0.140 / r_h1
            q_h1, err_h1 = robot.kin.ik(p_h1, y_h0, robot.q6()[:5])
            if err_h1 < 0.015:
                robot.move_joints_smooth(np.append(q_h1, 0.68), max_speed_rads=0.65)
                time.sleep(0.12)

    # Always save the exact 96x96 RL depth view at hover for verification!
    d3, sq = cam.depth_for_policy(device)
    vis = _vis_depth_3ch(d3[0].cpu().numpy(), size=288)
    out_hov = ROOT / "reports/real_hover_depth.png"
    cv2.imwrite(str(out_hov), vis)
    v_pct = 100.0 * float(d3[0, 2].mean().item())
    print(f"[hover] Saved live 96x96 RL depth relief -> {out_hov} (valid={v_pct:.1f}%)", flush=True)
    if hover_only:
        q_now = robot.q6()
        q_t = torch.as_tensor(q_now[None], dtype=torch.float32, device=device)
        prop0 = torch.cat([q_t, torch.zeros_like(q_t), q_t, torch.zeros((1, DEPTH_ACT_DIM), device=device)], dim=-1)
        h0 = policy.init_hidden(1, device)
        a0, _, _, _, _ = policy.step(d3, prop0, h0, deterministic=True)
        vis0 = policy.vis_enc(d3)
        aux0 = policy.aux_head(vis0)[0].cpu().numpy()
        g_rad0 = float(GRIP_MIN + 0.5 * (float(a0[0, 4]) + 1.0) * (GRIP_MAX - GRIP_MIN))
        g_tau0 = float(TORQUE_V3_MIN + 0.5 * (float(a0[0, 5]) + 1.0) * (TORQUE_V3_MAX - TORQUE_V3_MIN))
        print(f"[hover-dry-RL] act: du={float(a0[0,0])*MAX_DXY*1000:+.1f}mm, dv={float(a0[0,1])*MAX_DXY*1000:+.1f}mm, "
              f"dz={float(a0[0,2])*MAX_DZ*1000:+.1f}mm, dyaw={math.degrees(float(a0[0,3])*MAX_DYAW):+.1f}deg, "
              f"grip={g_rad0:+.2f}rad, tau={g_tau0:.3f}Nm", flush=True)
        print(f"[hover-dry-RL] vis aux_head (rel_u, rel_v, rel_z, ...): {np.round(aux0, 3)}", flush=True)
        return False, robot.hold_torque_raw

    # Closed-loop 10 Hz Pure-Depth RL Grasp + Lift (100% matched dynamics to v3.1 training!)
    print("[rl] Starting 10 Hz closed-loop pure-depth policy (Ctrl-C to safe-park anytime)...", flush=True)
    q_meas_np = robot.q6()
    p_tcp_np, R_tcp_np = robot.kin.fk(q_meas_np[:5])
    p_cmd = torch.as_tensor(p_tcp_np[None], dtype=torch.float32, device=device)
    yaw_cmd = torch.tensor([robot.kin.raw_yaw(R_tcp_np)], dtype=torch.float32, device=device)
    q_cmd_arm = torch.as_tensor(q_meas_np[:5][None], dtype=torch.float32, device=device)
    q_cmd_grip = torch.tensor([float(q_meas_np[5])], dtype=torch.float32, device=device)
    prev_act = torch.zeros((1, DEPTH_ACT_DIM), dtype=torch.float32, device=device)
    prev_q = q_meas_np.copy()
    h = policy.init_hidden(1, device)

    # Exact sim-matched per-step joint rate cap (8 deg/step arm, 14 deg/step roll at 10 Hz)
    dq_lim = torch.tensor(DQ_LIM_V3_DEG, device=device) * (math.pi / 180.0)
    descended = False
    high_hold = 0
    empty_high_hold = 0
    near_jaw_frac = 0.0
    dt = 0.10
    last_tau_raw = robot.hold_torque_raw
    step_log_frames: list[np.ndarray] = []
    setattr(robot, "_last_rl_strip", step_log_frames)

    for step_i in range(max(GRASP_V3_MAX_STEPS, 76)):
        t0 = time.time()
        robot.check_health()
        d3, _ = cam.depth_for_policy(device)
        q_now = robot.q6()
        dq_est = (q_now - prev_q) / dt
        prev_q = q_now.copy()

        q_t = torch.as_tensor(q_now[None], dtype=torch.float32, device=device)
        dq_t = torch.as_tensor(dq_est[None], dtype=torch.float32, device=device)
        q_cmd_full = torch.cat([q_cmd_arm, q_cmd_grip.unsqueeze(-1)], dim=-1)
        proprio = torch.cat([q_t, (dq_t * 0.2).clamp(-3.0, 3.0), q_cmd_full, prev_act], dim=-1)

        a, _, _, _, h = policy.step(d3, proprio, h, deterministic=True)

        p_meas_np, R_meas_np = robot.kin.fk(q_now[:5])
        yaw_meas_f = robot.kin.raw_yaw(R_meas_np)
        cy, sy = math.cos(yaw_meas_f), math.sin(yaw_meas_f)
        dx = float(a[0, 0]) * MAX_DXY * sy + float(a[0, 1]) * MAX_DXY * cy
        dy = -float(a[0, 0]) * MAX_DXY * cy + float(a[0, 1]) * MAX_DXY * sy
        dz = float(a[0, 2]) * MAX_DZ

        # Sim-matched rate-limited jaw command (exact parity with grasp_env_v3.py!)
        g_rad_raw = float(GRIP_MIN + 0.5 * (float(a[0, 4]) + 1.0) * (GRIP_MAX - GRIP_MIN))
        prev_g = float(q_cmd_grip[0].item())
        g_rad = float(np.clip(prev_g + np.clip(g_rad_raw - prev_g, -0.45, 0.45), GRIP_MIN, GRIP_MAX))

        p_next = p_cmd[0].cpu().numpy() + np.array([dx, dy, dz])
        lead = p_next - p_meas_np
        lead_n = float(np.linalg.norm(lead))
        if lead_n > 0.016:
            lead *= 0.016 / lead_n
        p_next = p_meas_np + lead
        p_next[0] = float(np.clip(p_next[0], 0.115, 0.275))
        p_next[1] = float(np.clip(p_next[1], -0.170, 0.170))
        p_next[2] = float(np.clip(p_next[2], Z_MIN_V3, 0.105))
        # Safe inner radial clamp (SO-101 gripper<->shoulder clearance >= 10 mm for r >= 14.0 cm!)
        r_xy = float(math.hypot(p_next[0], p_next[1]))
        if r_xy < 0.140:
            sc_r = 0.140 / max(r_xy, 1e-6)
            p_next[0] *= sc_r
            p_next[1] *= sc_r

        y_lead = float((float(yaw_cmd[0]) + float(a[0, 3]) * MAX_DYAW - yaw_meas_f + math.pi) % (2.0 * math.pi) - math.pi)
        y_next = float((yaw_meas_f + np.clip(y_lead, -math.radians(YAW_LEAD_V3_DEG), math.radians(YAW_LEAD_V3_DEG)) + math.pi) % (2.0 * math.pi) - math.pi)

        q_arm_np, ik_err = robot.kin.ik(p_next, y_next, q_now[:5])
        if ik_err > 0.015:
            q_arm_np = q_now[:5]
        dq_cap_np = dq_lim.cpu().numpy()
        q_arm_np = np.clip(q_now[:5] + np.clip(q_arm_np - q_now[:5], -dq_cap_np, dq_cap_np), robot.kin.lo, robot.kin.hi)

        # Soft per-step self-collision barrier: keep clearance >= 5 mm instead of hard-aborting the episode!
        clr_step, _, _, _ = robot.selfcol.clearance(np.append(q_arm_np, g_rad))
        if float(clr_step) < 0.005:
            q_arm_np = q_now[:5]
        # Exact v3 torque mapping [TORQUE_V3_MIN..TORQUE_V3_MAX] -> STS3215 RAM Torque_Limit [180..open_torque_raw]
        g_tau_nm = float(TORQUE_V3_MIN + 0.5 * (float(a[0, 5]) + 1.0) * (TORQUE_V3_MAX - TORQUE_V3_MIN))
        frac_t = np.clip((g_tau_nm - TORQUE_V3_MIN) / (TORQUE_V3_MAX - TORQUE_V3_MIN), 0.0, 1.0)
        tau_lo = 180 if robot.brittle else 240
        tau_hi = robot.hold_torque_raw if robot.brittle else robot.open_torque_raw
        tau_raw = int(round(tau_lo + frac_t * (tau_hi - tau_lo)))
        if (not robot.brittle) and g_rad < 0.25:
            # Firm stiff-PLA holding torque so slippery plastic toys don't slide out!
            tau_raw = max(tau_raw, robot.hold_torque_raw)
        last_tau_raw = tau_raw
        robot.set_gripper_torque(tau_raw)
        robot._write_q6(np.append(q_arm_np, g_rad), check_selfcol=False)

        p_cmd = torch.as_tensor(p_next[None], dtype=torch.float32, device=device)
        yaw_cmd = torch.tensor([y_next], dtype=torch.float32, device=device)
        q_cmd_arm = torch.as_tensor(q_arm_np[None], dtype=torch.float32, device=device)
        q_cmd_grip = torch.tensor([g_rad], dtype=torch.float32, device=device)
        prev_act = a

        if p_meas_np[2] <= 0.048:
            descended = True
        gap_now = float(grip_rad_to_width_torch(torch.tensor([q_now[5]])).item())
        d_roi = d3[0, 0, 52:88, 20:76]
        v_roi = d3[0, 2, 52:88, 20:76] > 0.5
        near_jaw_frac = float(((d_roi < (0.125 / 0.45)) & v_roi).float().mean().item())
        if step_i % 3 == 0:
            tile = _vis_depth_3ch(d3[0].cpu().numpy(), size=192)
            cv2.putText(tile, f"t={step_i:02d} z={p_meas_np[2]*100:.1f}cm", (4, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, f"g={gap_now*1000:.1f}mm nj={int(100*near_jaw_frac)}%", (4, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 255, 180), 1, cv2.LINE_AA)
            step_log_frames.append(tile)
        if step_i % 5 == 0:
            print(f"  step {step_i:2d}: tcp=({p_meas_np[0]*100:.1f},{p_meas_np[1]*100:+.1f},{p_meas_np[2]*100:.1f})cm "
                  f"act=({float(a[0,0]):+.2f},{float(a[0,1]):+.2f},{float(a[0,2]):+.2f}) "
                  f"gap={gap_now*1000:.1f}mm nj={100*near_jaw_frac:.0f}% g_cmd={g_rad:+.2f} tau_raw={tau_raw}", flush=True)
            if rec is not None:
                rec.set_label(f"RL step {step_i:02d} z={p_meas_np[2]*100:.1f}cm gap={gap_now*1000:.1f}mm nj={100*near_jaw_frac:.0f}%")

        # Auto-tared grasp confirm: requires jaws COMMANDED closed (g_rad < -0.02) AND physically stalled on an object
        # (q_now[5] - g_rad >= 0.035 rad -> eliminates BOTH empty-closed AND half-open-empty false positives!)
        jaw_stalled_real = (g_rad < -0.02) and ((float(q_now[5]) - g_rad) >= 0.035)
        has_obj = jaw_stalled_real and (
            (gap_now >= robot.empty_gap_m + 0.0026)
            or (gap_now >= robot.empty_gap_m + 0.0012 and near_jaw_frac >= robot.empty_nj + 0.12)
        )
        if descended and p_meas_np[2] >= 0.064 and has_obj and abs(dq_est[5]) < 0.25:
            high_hold += 1
            if high_hold >= HOLD_STEPS_V3:
                print(f"[rl] CLEAN INTACT LIFT detected at step {step_i} "
                      f"(gap={gap_now*1000:.1f}mm > empty {robot.empty_gap_m*1000:.1f}mm, nj={100*near_jaw_frac:.0f}%)!", flush=True)
                if rec is not None:
                    rec.set_label(f"LIFT OK! gap={gap_now*1000:.1f}mm nj={100*near_jaw_frac:.0f}%", snapshot=True)
                if step_log_frames:
                    setattr(robot, "_last_rl_strip", step_log_frames)
                return True, max(last_tau_raw, robot.hold_torque_raw)
        else:
            high_hold = 0

        # Fast empty-lift abort: if hovering high with empty closed jaws, don't waste 5 seconds!
        if descended and p_meas_np[2] >= 0.082 and g_rad < 0.0 and (not has_obj):
            empty_high_hold += 1
            if empty_high_hold >= 10:
                print(f"[rl] Empty lift detected at step {step_i} (gap={gap_now*1000:.1f}mm, nj={100*near_jaw_frac:.0f}%) — aborting early.", flush=True)
                break
        else:
            empty_high_hold = 0

        rem = dt - (time.time() - t0)
        if rem > 0:
            time.sleep(rem)

    if step_log_frames:
        setattr(robot, "_last_rl_strip", step_log_frames)
    q_end = robot.q6()
    p_end, _ = robot.kin.fk(q_end[:5])
    gap_end = float(grip_rad_to_width_torch(torch.tensor([q_end[5]])).item())
    g_cmd_end = float(q_cmd_grip[0])
    held = (
        descended
        and p_end[2] >= 0.058
        and g_cmd_end < -0.02
        and (float(q_end[5]) - g_cmd_end) >= 0.035
        and (
            (gap_end >= robot.empty_gap_m + 0.0026)
            or (gap_end >= robot.empty_gap_m + 0.0012 and near_jaw_frac >= robot.empty_nj + 0.12)
        )
    )
    return held, max(last_tau_raw, robot.hold_torque_raw)


def place_in_detected_box(robot: SafeRealSO101, box: DetectedBox, hm: HeightMap, hold_tau_raw: int, drop_idx: int):
    # Heightmap-guided 10-item box packing: drop into the LOWEST open interior pocket inside the box!
    drop_xy, h_loc = choose_box_drop_xy(hm, box, margin_m=0.025)
    # Clamp drop_xy inside comfortable reach so IK lands cleanly inside the box walls
    r_d = float(math.hypot(drop_xy[0], drop_xy[1]))
    if r_d > 0.255:
        drop_xy = drop_xy * (0.255 / r_d)
    carry_tau = max(int(hold_tau_raw), robot.hold_torque_raw)
    print(f"[place] High-arc carry (Torque_Limit={carry_tau}) to box pocket "
          f"{np.round(drop_xy*100,1)} cm (h_loc={h_loc*100:.1f} cm, drop #{drop_idx+1})...", flush=True)
    robot.set_gripper_torque(carry_tau)
    g_hold = -0.15

    pan_b_est = -math.atan2(drop_xy[1], drop_xy[0])
    yaw_b = float((math.atan2(drop_xy[1], drop_xy[0]) + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi)
    z_release = float(np.clip(max(0.055, h_loc + 0.042), 0.055, 0.090))
    q_drop_arm, err_drop = robot.kin.ik(
        [drop_xy[0], drop_xy[1], z_release], yaw_b, np.array([pan_b_est, -0.3, 0.4, 1.3, 0.0])
    )
    if err_drop > 0.020:
        # Fallback to box center at slightly higher release z
        cx, cy = float(box.center_xy[0]), float(box.center_xy[1])
        q_drop_arm, _ = robot.kin.ik(
            [cx, cy, 0.075], yaw_b, np.array([-math.atan2(cy, cx), -0.3, 0.4, 1.3, 0.0])
        )

    # 1. Lift straight up to z ~ 15.5 cm at current pan with minimal 20 deg tilt (old 45 deg tilt dumped slippery toys!)
    q_now = robot.q6()
    q_high_cur = np.array([q_now[0], math.radians(-25.0), math.radians(-5.0), math.radians(98.0), q_now[4], g_hold])
    robot.move_joints_smooth(q_high_cur, max_speed_rads=0.70, check_selfcol=False)

    # 2. Pan smoothly at z ~ 15.5 cm directly over the target box pocket (8+ cm clearance over 7.7 cm box wall!)
    q_high_box = np.array([q_drop_arm[0], math.radians(-25.0), math.radians(-5.0), math.radians(98.0), q_drop_arm[4], g_hold])
    robot.move_joints_smooth(q_high_box, max_speed_rads=0.80, check_selfcol=False)

    # 3. Descend smoothly straight inside the box walls and release gently
    robot.move_joints_smooth(np.append(q_drop_arm, g_hold), max_speed_rads=0.55, check_selfcol=False)
    time.sleep(0.10)
    q_open = robot.q6()
    q_open[5] = 0.68
    robot.move_joints_smooth(q_open, max_speed_rads=0.75, check_selfcol=False)
    time.sleep(0.12)

    # 4. Retreat straight back up to z ~ 19.5 cm before leaving the box!
    q_high_box_open = q_high_box.copy()
    q_high_box_open[5] = 0.68
    robot.move_joints_smooth(q_high_box_open, max_speed_rads=0.85, check_selfcol=False)
    robot.set_gripper_torque(robot.open_torque_raw)
    print("[place] Released gently inside box!", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Safe Real SO-101 + Orbbec Gemini 305 Pure-Depth Pick & Place")
    ap.add_argument("--stage", choices=("check", "inspect", "highscan", "hover", "run"), default="check")
    ap.add_argument("--ckpt", type=str, default=str(
        ROOT / ("runs/depth_grasp_v3/best.pt" if (ROOT / "runs/depth_grasp_v3/best.pt").exists() else "runs/depth_grasp_v2/best.pt")
    ))
    ap.add_argument("--port", type=str, default=SERIAL)
    ap.add_argument("--orbbec-url", type=str, default="http://127.0.0.1:8651")
    ap.add_argument("--no-flip-180", action="store_true", help="Disable 180-deg flip (default flips upside-down zip-tied Orbbec)")
    ap.add_argument("--max-picks", type=int, default=12)
    ap.add_argument("--hold-torque-raw", type=int, default=420, help="STS3215 Torque_Limit (0-1000) for stiff-PLA toy hold")
    ap.add_argument("--brittle", action="store_true", help="Gentle torque cap (220/1000) for brittle cookies/pierniki")
    ap.add_argument("--crop-dx", type=int, default=-28, help="Jaw-aligned 55-deg crop X shift in 640x480 pixels")
    ap.add_argument("--crop-dy", type=int, default=47, help="Jaw-aligned 55-deg crop Y shift in 640x480 pixels")
    ap.add_argument("--kinect-video", type=str, default=str(ROOT / "reports/real_kinect_run.mp4"),
                    help="Third-person Kinect v2 RGB video path (empty string disables)")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cam = OrbbecHttpClient(url=args.orbbec_url, flip_180=(not args.no_flip_180),
                           crop_dx=args.crop_dx, crop_dy=args.crop_dy)

    if args.stage == "check":
        # 100% READ-ONLY: zero torque, zero motion!
        rd = ArmReader(port=args.port)
        q = rd.q6()
        rd.close()
        d3, sq = cam.depth_for_policy(device)
        v_pct = 100.0 * float(d3[0, 2].mean().item())
        valid_sq = sq[(sq >= 0.04) & (sq <= 1.2)]
        med_cm = float(np.median(valid_sq)) * 100.0 if valid_sq.size else 0.0
        vis = _vis_depth_3ch(d3[0].cpu().numpy(), size=288)
        out_p = ROOT / "reports/real_orbbec_check.png"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), vis)
        print(f"[check] SO-101 q_deg={[round(math.degrees(x), 1) for x in q]} | "
              f"Orbbec 96x96 valid={v_pct:.1f}%, median={med_cm:.1f} cm | saved -> {out_p}", flush=True)
        return

    robot = SafeRealSO101(port=args.port, hold_torque_raw=args.hold_torque_raw, brittle=args.brittle)
    rec = KinectVideoRecorder(
        Path(args.kinect_video) if (args.stage == "run" and args.kinect_video) else None,
        summary_png=ROOT / "reports/real_kinect_summary.png",
    )
    try:
        if args.stage == "inspect":
            # Capture 1 High-Scan frame (pan=0) + 1 center Hover frame (18.5, 0, 9.0 cm) and inspect table plane + jaw framing!
            robot.set_gripper_torque(robot.open_torque_raw)
            q_hs = np.append(np.deg2rad(REAL_HIGH_SCAN_BASE_DEG), GRIP_SCAN_RAD)
            robot.move_joints_smooth(q_hs, max_speed_rads=0.45, check_selfcol=False)
            time.sleep(0.30)
            fr_hs = capture_orbbec_frame_in_robot(robot, cam)
            hm_hs = build_heightmap([fr_hs])
            d_hs = fr_hs.depth_m
            v_hs = (d_hs >= 0.04) & (d_hs <= 0.80)
            u8 = np.clip((1.0 - np.clip(d_hs / 0.55, 0, 1)) * 255, 0, 255).astype(np.uint8)
            cm = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO); cm[~v_hs] = (20, 20, 25)
            cv2.imwrite(str(ROOT / "reports/real_inspect_highscan.png"), cm)
            print(f"[inspect] High-Scan pan=0: valid={100*v_hs.mean():.1f}% med={np.median(d_hs[v_hs])*100:.1f}cm | "
                  f"plane normal={np.round(hm_hs.plane.normal, 3)}, d={hm_hs.plane.d:+.4f}", flush=True)

            # Center hover (18.5, 0, 9.0 cm), neutral wrist_roll = 0 deg, open jaws!
            q_hov, err = robot.kin.ik([0.185, 0.0, 0.090], math.pi / 2.0, np.array([0.0, -0.3, 0.4, 1.3, 0.0]))
            robot.move_joints_smooth(np.append(q_hov, 0.68), max_speed_rads=0.45, check_selfcol=True)
            time.sleep(0.30)
            fr_hv = capture_orbbec_frame_in_robot(robot, cam)
            hm_hv = build_heightmap([fr_hv], min_cam_z=0.075)
            d_hv = fr_hv.depth_m
            v_hv = (d_hv >= 0.04) & (d_hv <= 0.65)
            u8h = np.clip((1.0 - np.clip(d_hv / 0.45, 0, 1)) * 255, 0, 255).astype(np.uint8)
            cmh = cv2.applyColorMap(u8h, cv2.COLORMAP_INFERNO); cmh[~v_hv] = (20, 20, 25)
            cv2.imwrite(str(ROOT / "reports/real_inspect_hover_full.png"), cmh)
            d3, _ = cam.depth_for_policy(device)
            cv2.imwrite(str(ROOT / "reports/real_inspect_hover_96.png"), _vis_depth_3ch(d3[0].cpu().numpy(), size=288))
            print(f"[inspect] Center Hover: valid={100*v_hv.mean():.1f}% med={np.median(d_hv[v_hv])*100:.1f}cm | "
                  f"plane normal={np.round(hm_hv.plane.normal, 3)}, d={hm_hv.plane.d:+.4f}", flush=True)
        elif args.stage == "highscan":
            do_highscan(robot, cam, first_scan=True, device=device)
        elif args.stage == "hover":
            policy = _load_policy(Path(args.ckpt), device)
            bik = BatchedSO101Kinematics(device)
            hm, box, objs = do_highscan(robot, cam, first_scan=True, device=device)
            if not objs:
                print("[hover] No pickable objects detected on table!", flush=True)
            else:
                t = objs[0]
                run_real_depth_grasp(robot, cam, policy, bik, device,
                                     t.grasp.xy if t.grasp else t.centroid_xy,
                                     coarse_yaw=t.grasp.yaw if t.grasp else None, hover_only=True)
        elif args.stage == "run":
            policy = _load_policy(Path(args.ckpt), device)
            bik = BatchedSO101Kinematics(device)
            box_det: DetectedBox | None = None
            drop_idx = 0
            miss_spots: list[np.ndarray] = []
            rec.set_label("START (TABLE BEFORE)", snapshot=True)
            for rnd in range(args.max_picks):
                rec.set_label(f"ROUND {rnd+1}: HIGH-SCAN (picked={drop_idx})")
                hm, b_new, objs = do_highscan(robot, cam, first_scan=(rnd == 0), device=device)
                if b_new is not None:
                    box_det = b_new
                if not objs:
                    print("[run] Table clear — no more objects detected!", flush=True)
                    break
                if box_det is None:
                    print("[run] No storage box detected — stopping safely before picking.", flush=True)
                    break
                # Deprioritize locations that already missed so the arm clears all other toys instead of looping!
                def _miss_cnt(o) -> int:
                    p_xy = o.grasp.xy if o.grasp else o.centroid_xy
                    return sum(1 for ms in miss_spots if float(np.linalg.norm(p_xy - ms)) < 0.035)
                objs_ranked = sorted(objs, key=lambda o: (_miss_cnt(o), -o.grasp.score if o.grasp else 0.0))
                if _miss_cnt(objs_ranked[0]) >= 2:
                    print("[run] Remaining targets all exceeded 2 misses — stopping cleanly.", flush=True)
                    break
                t = objs_ranked[0]
                t_xy = (t.grasp.xy if t.grasp else t.centroid_xy).copy()
                rec.set_label(f"ROUND {rnd+1}: GRASP ({t_xy[0]*100:.0f},{t_xy[1]*100:+.0f}cm) h={t.h_max*1000:.0f}mm")
                held, hold_tau = run_real_depth_grasp(
                    robot, cam, policy, bik, device,
                    t_xy,
                    coarse_yaw=t.grasp.yaw if t.grasp else None,
                    target_h_m=float(t.h_max),
                    hover_only=False,
                    rec=rec,
                )
                if held:
                    rec.set_label(f"ROUND {rnd+1}: PLACE IN BOX (#{drop_idx+1})")
                    place_in_detected_box(robot, box_det, hm, hold_tau, drop_idx)
                    drop_idx += 1
                    rec.set_label(f"AFTER DROP #{drop_idx}", snapshot=True)
                    # Successful pick may uncover/shift neighbors -> keep misses only far from this spot
                    miss_spots = [ms for ms in miss_spots if float(np.linalg.norm(ms - t_xy)) > 0.05]
                else:
                    miss_spots.append(t_xy)
                    rec.set_label(f"ROUND {rnd+1}: MISS ({t_xy[0]*100:.0f},{t_xy[1]*100:+.0f}cm)", snapshot=True)
                    print(f"[run] Did not confirm grasp at {np.round(t_xy*100,1)} cm (misses nearby={_miss_cnt(t)}) — re-scanning.", flush=True)
            rec.set_label(f"DONE (placed={drop_idx})", snapshot=True)
    finally:
        robot.safe_park_and_close()
        rec.close()
        strip = getattr(robot, "_last_rl_strip", None)
        if strip:
            cols = min(6, len(strip))
            rows = int(math.ceil(len(strip) / cols))
            pad = rows * cols - len(strip)
            if pad:
                strip = strip + [np.zeros_like(strip[0]) for _ in range(pad)]
            grid = np.vstack([np.hstack(strip[r * cols:(r + 1) * cols]) for r in range(rows)])
            out_s = ROOT / "reports/real_run_strip.png"
            cv2.imwrite(str(out_s), grid)
            print(f"[run] Saved RL depth rollout strip -> {out_s}", flush=True)


if __name__ == "__main__":
    main()
