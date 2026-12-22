#!/usr/bin/env python3
"""Hardware-Safe Real SO-101 + Wrist Orbbec Gemini 305 Pure-Depth Toy Cleanup Runner.

Runs two pre-trained pure-depth recurrent policies (zero RGB, zero external camera, zero heuristics):
  1. Pick policy  (weights/toys/pick.pt):  surveys the tabletop from high altitude, swoops onto a toy,
     aligns the gripper, grasps with adaptive torque, and lifts cleanly.
  2. Place policy (weights/toys/place.pt): carries the grasped toy at survey height, locates the storage
     box from pure depth, descends safely inside the rim, releases, and retreats.

Usage:
  # Terminal 1: start the Orbbec Gemini 305 depth server (sudo needed on macOS for libuvc)
  sudo .venv/bin/python scripts/orbbec_depth_server.py

  # Terminal 2: read-only sensor + arm health check (zero motion, zero torque)
  .venv/bin/python scripts/real_depth_pick.py --stage check

  # Terminal 2: run autonomous pure-depth toy cleanup
  .venv/bin/python scripts/real_depth_pick.py --stage run
"""
from __future__ import annotations

import argparse
import io
import json
import math
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picking.ik import SO101Kinematics  # noqa: E402
from picking.policy import DepthPolicy, load_depth_policy  # noqa: E402
from picking.safety import (  # noqa: E402
    DQ_LIM_HIGH_DEG,
    DQ_LIM_LOW_DEG,
    GRIP_MAX,
    GRIP_MIN,
    HOLD_STEPS,
    IMG_SIZE,
    MAX_DYAW,
    PICK_MAX_STEPS,
    PLACE_MAX_STEPS,
    TORQUE_SCALE_MAX,
    TORQUE_SCALE_MIN,
    YAW_LEAD_DEG,
    apply_high_yaw_coupling,
    grip_rad_to_width_m,
    smooth_safety_barrier,
    step_scaling,
)
from stacking import CONFIG  # noqa: E402
from stacking.config import load as load_cfg  # noqa: E402
from stacking.control import Kinematics, ShiftedKinematics, grip_rad_to_lerobot, lerobot_to_grip_rad  # noqa: E402
from stacking.hw import SERIAL, ArmReader, KinectStream, SafetyStop  # noqa: E402
from stacking.obstacles import SelfCollision  # noqa: E402
from stacking.scene import JOINTS  # noqa: E402

GRIP_SCAN_RAD = 0.72
DEFAULT_PICK_CKPT = ROOT / "weights/toys/pick.pt"
DEFAULT_PLACE_CKPT = ROOT / "weights/toys/place.pt"


class KinectVideoRecorder:
    """Optional third-person Kinect v2 RGB recorder for human review (never read by the policies)."""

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
            print(f"[kinect-rec] Recording third-person RGB -> {out_mp4}", flush=True)
        except Exception as e:
            print(f"[kinect-rec] Kinect unavailable ({e}); continuing without RGB recording.", flush=True)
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
        rgb = col[:, :, :3] if col.shape[2] == 4 else col
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)[:, ::-1]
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
                cv2.putText(
                    vis,
                    f"{time.time() - t_start:5.1f}s | {lbl}",
                    (10, 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (235, 255, 235),
                    1,
                    cv2.LINE_AA,
                )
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
        if self.kinect is not None:
            try:
                self.kinect.close()
            except Exception:
                pass
            self.kinect = None


class OrbbecHttpClient:
    """Loopback HTTP client for scripts/orbbec_depth_server.py (16-bit metric depth, zero RGB)."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8651",
        flip_180: bool = True,
        crop_dx: int = -28,
        crop_dy: int = 47,
    ):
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
                "Start it in another terminal first:\n"
                "  sudo .venv/bin/python scripts/orbbec_depth_server.py"
            ) from e
        cx = (self.info["width"] - 1.0 - self.info["cx"]) if self.flip_180 else self.info["cx"]
        cy = (self.info["height"] - 1.0 - self.info["cy"]) if self.flip_180 else self.info["cy"]
        self.K = np.array(
            [[self.info["fx"], 0.0, cx], [0.0, self.info["fy"], cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        print(
            f"[orbbec] Connected to {self.info['name']} "
            f"({self.info['width']}x{self.info['height']} @ {self.info['fps']} fps, flip_180={self.flip_180})",
            flush=True,
        )

    def get_depth_m(self, max_age_s: float = 0.30) -> tuple[np.ndarray, float]:
        with urllib.request.urlopen(f"{self.url}/depth.npz", timeout=1.0) as r:
            z = np.load(io.BytesIO(r.read()))
        u16 = z["depth_u16"]
        scale_m = float(z["scale_m"])
        t_wall = float(z["t_wall"])
        age = time.time() - t_wall
        if age > max_age_s:
            raise SafetyStop(f"Stale Orbbec depth frame ({age * 1000:.0f} ms > {max_age_s * 1000:.0f} ms)")
        dep_m = u16.astype(np.float32) * scale_m
        if self.flip_180:
            dep_m = np.rot90(dep_m, 2).copy()
        return dep_m, age

    def depth_for_policy(self, device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
        """Extract focal-matched 55-deg square crop -> 96x96 -> 3-ch [depth/0.45, relief_5cm, valid]."""
        dep_m, _ = self.get_depth_m()
        h, w = dep_m.shape
        side = int(round(2.0 * float(self.K[1, 1]) * math.tan(math.radians(55.0 * 0.5))))
        side = min(side, h, w)
        cx, cy = int(round(float(self.K[0, 2]))), int(round(float(self.K[1, 2])))
        x0 = int(np.clip(cx - side // 2 + self.crop_dx, 0, w - side))
        y0 = int(np.clip(cy - side // 2 + self.crop_dy, 0, h - side))
        sq = dep_m[y0:y0 + side, x0:x0 + side]
        d96 = cv2.resize(sq, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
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
        valid_bg = valid & (d_t <= 0.48)
        v_vals = d_t[valid_bg] if int(valid_bg.sum().item()) > 20 else d_t[valid]
        d_bg = torch.quantile(v_vals, 0.75) if v_vals.numel() > 20 else torch.tensor(0.18, device=device)
        d_relief = torch.where(valid, ((d_bg - d_t) / 0.05).clamp(-1.0, 1.0), torch.zeros_like(d_t))
        d3 = torch.stack([d_norm, d_relief, valid.float()], dim=1)
        return d3, sq


def _vis_depth_3ch(d3: np.ndarray, size: int = 288) -> np.ndarray:
    rel = np.clip(0.5 * (d3[1] + 1.0), 0.0, 1.0)
    valid = d3[2] > 0.5
    u8 = np.clip(rel * 255.0, 0, 255).astype(np.uint8)
    cm = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    cm[~valid] = (20, 20, 25)
    return cv2.resize(cm, (size, size), interpolation=cv2.INTER_NEAREST)


class SafeRealSO101:
    """Hardware-safe SO-101 controller with cosine ramps, CAD self-collision guard, and drop-proof park."""

    def __init__(
        self,
        port: str = SERIAL,
        max_speed_rads: float = 0.55,
        hold_torque_raw: int = 420,
        open_torque_raw: int = 500,
    ):
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        self.max_speed_rads = min(1.15, float(max_speed_rads))
        self.hold_torque_raw = int(np.clip(hold_torque_raw, 140, 480))
        self.open_torque_raw = int(np.clip(open_torque_raw, 280, 500))
        self.empty_gap_m = 0.0086
        self.empty_nj = 0.60
        self.abort_flag = False

        off_path = CONFIG / "hw_offsets.yaml"
        if not off_path.exists():
            print(
                "[so101] WARNING: config/hw_offsets.yaml not found (using table_dz=0.0 cm). "
                "Run `scripts/hw_eval.py touchoff` first so the table height matches your desk!",
                flush=True,
            )
        self.table_dz = float(load_cfg(str(off_path)).get("table_dz_m", 0.0)) if off_path.exists() else 0.0
        self.kin = ShiftedKinematics(self.table_dz) if self.table_dz else Kinematics()
        self.selfcol = SelfCollision()
        print(f"[so101] Kinematics ready (table_dz={self.table_dz * 100:+.2f} cm)", flush=True)

        from stacking.hw import default_port
        port = default_port(port, strict=True)
        rd = ArmReader(port=port)
        self.q_park = rd.q6().copy()
        rd.close()
        print(f"[so101] Recorded park pose (deg): {[round(math.degrees(x), 1) for x in self.q_park]}", flush=True)

        self.arm = SOFollower(SOFollowerRobotConfig(port=port, id="my_follower"))
        self.arm.connect(calibrate=False)
        self.bus = self.arm.bus
        for j in JOINTS:
            if j == "gripper":
                self.bus.write("Acceleration", j, 55)
                self.bus.write("Goal_Velocity", j, 680)
            else:
                self.bus.write("Acceleration", j, 65)
                self.bus.write("Goal_Velocity", j, 750)
        self.set_gripper_torque(self.open_torque_raw)
        self.q_cmd = self.q6()
        self._write_q6(self.q_cmd, check_selfcol=False)
        self.bus.enable_torque()
        self._torque_on = True
        self._last_tau_raw = self.open_torque_raw
        self.last_load_norm = np.zeros(6, dtype=np.float32)
        self._v_nom = 12.0
        self._last_volt_norm = 0.0
        self._last_volt_t = 0.0
        try:
            v0 = int(self.bus.read("Present_Voltage", "shoulder_lift", normalize=False)) * 0.1
            if 5.0 <= v0 <= 15.0:
                self._v_nom = float(v0)
                print(f"[so101] Bus voltage: {self._v_nom:.1f} V", flush=True)
        except Exception:
            pass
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

    def read_voltage_norm(self) -> float:
        now = time.time()
        if now - getattr(self, "_last_volt_t", 0.0) >= 0.50:
            self._last_volt_t = now
            try:
                v_now = int(self.bus.read("Present_Voltage", "shoulder_lift", normalize=False)) * 0.1
                if 4.5 <= v_now <= 15.5:
                    self._last_volt_norm = float(np.clip((v_now / max(self._v_nom, 5.0) - 1.0) * 4.0, -3.0, 2.0))
            except Exception:
                pass
        return float(getattr(self, "_last_volt_norm", 0.0))

    def check_health(self):
        if self.abort_flag:
            raise SafetyStop("Operator abort requested")
        load_ = self.bus.sync_read("Present_Load", normalize=False, num_retry=1)
        for idx_j, j in enumerate(JOINTS):
            raw_v = int(load_[j])
            signed_v = -(raw_v & 0x3FF) if raw_v >= 1024 else raw_v
            denom = float(self.open_torque_raw) if j == "gripper" else 1000.0
            self.last_load_norm[idx_j] = float(np.clip(signed_v / max(denom, 1.0), -1.5, 1.5))
        now = time.time()
        if now - getattr(self, "_last_temp_t", 0.0) >= 0.50:
            self._last_temp_t = now
            temp = self.bus.sync_read("Present_Temperature", normalize=False, num_retry=2)
            hot = [(j, int(temp[j])) for j in JOINTS if 58 < int(temp[j]) <= 95]
            if hot:
                self._hot_streak += 1
                if self._hot_streak >= 3:
                    raise SafetyStop(f"Servo over-temperature: {hot}")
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
                raise SafetyStop(f"Self-collision guard ({link_a}<->{link_b}, {c * 1000:.1f} mm < 4 mm)")
        cmd = {j: float(np.rad2deg(q[i])) for i, j in enumerate(JOINTS[:5])}
        cmd["gripper"] = float(grip_rad_to_lerobot(q[5]))
        self.bus.sync_write("Goal_Position", cmd)
        self.q_cmd = q

    def move_joints_smooth(
        self,
        q_goal: np.ndarray,
        max_speed_rads: float | None = None,
        check_selfcol: bool = True,
        allow_during_abort: bool = False,
    ):
        spd = min(1.15, float(max_speed_rads or self.max_speed_rads))
        q0 = self.q6()
        q_goal = np.asarray(q_goal, dtype=np.float64).copy()
        q_goal[:5] = np.clip(q_goal[:5], self.kin.lo, self.kin.hi)
        q_goal[5] = float(np.clip(q_goal[5], -0.15, 1.00))
        max_dq = float(np.max(np.abs(q_goal - q0)))
        if max_dq < 1e-3:
            return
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
        """Measure empty closed-jaw gap and depth-ROI baseline in free air for reliable lift detection."""
        q_now = self.q6()
        self.set_gripper_torque(self.hold_torque_raw)
        q_cl = q_now.copy()
        q_cl[5] = -0.15
        self._write_q6(q_cl, check_selfcol=False)
        time.sleep(0.35)
        gaps, njs = [], []
        for _ in range(3):
            qm = self.q6()
            gaps.append(grip_rad_to_width_m(qm[5]))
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
        print(
            f"[tare] Empty jaw baseline: gap={self.empty_gap_m * 1000:.1f} mm, near_jaw={100 * self.empty_nj:.0f}%",
            flush=True,
        )

    def safe_park_and_close(self):
        """Retreat safely if low, interpolate smoothly back to the initial park pose, then disable torque."""
        try:
            if getattr(self, "_torque_on", False):
                print("[so101] Safe park: returning smoothly to resting pose...", flush=True)
                q_now = self.q6()
                p_now, R_now = self.kin.fk(q_now[:5])
                if p_now[2] < 0.070:
                    q_lift, err = self.kin.ik([p_now[0], p_now[1], 0.088], self.kin.raw_yaw(R_now), q_now[:5])
                    if err < 0.015:
                        self.move_joints_smooth(
                            np.append(q_lift, q_now[5]), max_speed_rads=0.35, check_selfcol=False, allow_during_abort=True
                        )
                q_mid = np.append(
                    np.deg2rad([math.degrees(self.q_park[0]), -55.0, 25.0, 75.0, math.degrees(self.q_park[4])]),
                    self.q_park[5],
                )
                self.move_joints_smooth(q_mid, max_speed_rads=0.40, check_selfcol=False, allow_during_abort=True)
                self.move_joints_smooth(self.q_park, max_speed_rads=0.35, check_selfcol=False, allow_during_abort=True)
                time.sleep(0.25)
                self.bus.disable_torque()
                self._torque_on = False
                print("[so101] Safely parked and torque disabled.", flush=True)
        except Exception as e:
            print(f"[so101] WARNING during safe park ({e}) -- leaving torque ON so arm does not drop!", flush=True)
        finally:
            try:
                self.bus.disconnect(disable_torque=False)
            except Exception:
                pass


def _make_kin_helpers(bik_cpu: SO101Kinematics, dz_shift: float):
    def fk_fn(q5_np: np.ndarray) -> tuple[np.ndarray, float]:
        p_t, R_t, _, _ = bik_cpu.fk(torch.as_tensor(q5_np[None], dtype=torch.float32))
        p_out = p_t[0].numpy().astype(np.float64)
        p_out[2] += dz_shift
        return p_out, float(bik_cpu.raw_yaw(R_t)[0].item())

    def ik_fn(p_np: np.ndarray, yaw_f: float, q_seed_np: np.ndarray, iters: int = 16) -> tuple[np.ndarray, float]:
        p_t = torch.tensor([[float(p_np[0]), float(p_np[1]), float(p_np[2]) - dz_shift]], dtype=torch.float32)
        y_t = torch.tensor([float(yaw_f)], dtype=torch.float32)
        s_t = torch.as_tensor(q_seed_np[None], dtype=torch.float32)
        q_t, err_t = bik_cpu.ik_step(p_t, y_t, s_t, iters=iters, smooth_high_tilt=True)
        return q_t[0].numpy().astype(np.float64), float(err_t[0].item())

    return fk_fn, ik_fn


def _step_robot_action(
    robot: SafeRealSO101,
    ik_fn,
    a_c: torch.Tensor,
    p_meas_np: np.ndarray,
    yaw_meas_f: float,
    q_now: np.ndarray,
    p_cmd: torch.Tensor,
    yaw_cmd: float,
    q_cmd_grip: torch.Tensor,
    torque_min_nm: float,
) -> tuple[torch.Tensor, float, np.ndarray, float, int]:
    hi_s_t, step_xy_t, step_z_t, max_lead_t = step_scaling(torch.tensor([float(p_meas_np[2])]))
    hi_s = float(hi_s_t[0].item())
    step_xy = float(step_xy_t[0].item())
    step_z = float(step_z_t[0].item())
    max_lead = float(max_lead_t[0].item())

    cy, sy = math.cos(yaw_meas_f), math.sin(yaw_meas_f)
    dx = float(a_c[0, 0]) * step_xy * sy + float(a_c[0, 1]) * step_xy * cy
    dy = -float(a_c[0, 0]) * step_xy * cy + float(a_c[0, 1]) * step_xy * sy
    dz = float(a_c[0, 2]) * step_z

    g_rad_raw = float(GRIP_MIN + 0.5 * (float(a_c[0, 4]) + 1.0) * (GRIP_MAX - GRIP_MIN))
    prev_g = float(q_cmd_grip[0].item())
    g_rad = float(np.clip(prev_g + np.clip(g_rad_raw - prev_g, -0.34, 0.34), GRIP_MIN, GRIP_MAX))

    p_cand_t = p_cmd + torch.tensor([[dx, dy, dz]], dtype=torch.float32)
    p_meas_t = torch.tensor([[float(p_meas_np[0]), float(p_meas_np[1]), float(p_meas_np[2])]], dtype=torch.float32)
    lead = p_cand_t - p_meas_t
    ln = float(torch.linalg.norm(lead).item())
    if ln > max_lead:
        p_cand_t = p_meas_t + lead * (max_lead / max(ln, 1e-6))

    y_lead = float((yaw_cmd + float(a_c[0, 3]) * MAX_DYAW - yaw_meas_f + math.pi) % (2.0 * math.pi) - math.pi)
    y_cand = float(
        (yaw_meas_f + np.clip(y_lead, -math.radians(YAW_LEAD_DEG), math.radians(YAW_LEAD_DEG)) + math.pi)
        % (2.0 * math.pi)
        - math.pi
    )
    y_cand_t = apply_high_yaw_coupling(p_meas_t, p_cand_t, torch.tensor([y_cand], dtype=torch.float32), hi_s_t)
    p_next_t, y_next_t = smooth_safety_barrier(p_meas_t, p_cand_t, y_cand_t)
    p_next_np = p_next_t[0].numpy().astype(np.float64)
    y_next = float(y_next_t[0].item())

    q_arm_np, ik_err = ik_fn(p_next_np, y_next, q_now[:5], iters=12)
    if ik_err > 0.015:
        q_arm_np = q_now[:5]
    dq_lo_np = np.deg2rad(DQ_LIM_LOW_DEG)
    dq_hi_np = np.deg2rad(DQ_LIM_HIGH_DEG)
    dq_cap_np = dq_lo_np + hi_s * (dq_hi_np - dq_lo_np)
    q_arm_np = np.clip(q_now[:5] + np.clip(q_arm_np - q_now[:5], -dq_cap_np, dq_cap_np), robot.kin.lo, robot.kin.hi)

    clr_step, _, _, _ = robot.selfcol.clearance(np.append(q_arm_np, g_rad))
    if float(clr_step) < 0.005:
        r_cur = max(float(math.hypot(p_meas_np[0], p_meas_np[1])), 1e-6)
        p_esc = p_meas_np.copy()
        p_esc[0] *= (r_cur + 0.012) / r_cur
        p_esc[1] *= (r_cur + 0.012) / r_cur
        q_esc, err_esc = ik_fn(p_esc, y_next, q_now[:5], iters=12)
        if err_esc < 0.015 and float(robot.selfcol.clearance(np.append(q_esc, g_rad))[0]) > float(clr_step):
            q_arm_np = np.clip(q_now[:5] + np.clip(q_esc - q_now[:5], -dq_cap_np, dq_cap_np), robot.kin.lo, robot.kin.hi)
        else:
            q_arm_np = q_now[:5]

    g_tau_nm = float(torque_min_nm + 0.5 * (float(a_c[0, 5]) + 1.0) * (TORQUE_SCALE_MAX - torque_min_nm))
    frac_t = np.clip((g_tau_nm - TORQUE_SCALE_MIN) / (TORQUE_SCALE_MAX - TORQUE_SCALE_MIN), 0.0, 1.0)
    tau_raw = int(round(240 + frac_t * (robot.open_torque_raw - 240)))
    robot.set_gripper_torque(tau_raw)
    robot._write_q6(np.append(q_arm_np, g_rad), check_selfcol=False)
    return p_next_t, y_next, q_arm_np, g_rad, tau_raw


@torch.no_grad()
def run_pick_cycle(
    robot: SafeRealSO101,
    cam: OrbbecHttpClient,
    policy: DepthPolicy,
    rt_cfg: dict,
    bik_cpu: SO101Kinematics,
    device: torch.device,
    survey_pan_deg: float = 0.0,
    rec: KinectVideoRecorder | None = None,
) -> tuple[bool, int]:
    """End-to-end pure-depth survey, grasp, and lift."""
    fk_fn, ik_fn = _make_kin_helpers(bik_cpu, float(robot.table_dz))
    torque_min_nm = float(rt_cfg.get("torque_min_nm", 0.30))

    pan_rad = math.radians(float(survey_pan_deg))
    p_surv = np.array([0.240 * math.cos(pan_rad), 0.240 * math.sin(pan_rad), 0.180], dtype=np.float64)
    hyaw_surv = float((pan_rad + math.pi) % (2.0 * math.pi) - math.pi)
    q_surv, err_surv = ik_fn(p_surv, hyaw_surv, np.array([-pan_rad, -0.4, 0.15, 1.45, -0.5 * math.pi]), iters=20)
    if err_surv > 0.012:
        p_surv = np.array([0.240, 0.0, 0.180], dtype=np.float64)
        q_surv, _ = ik_fn(p_surv, 0.0, np.array([0.0, -0.4, 0.15, 1.45, -0.5 * math.pi]), iters=20)

    print(f"[pick] Moving to survey pose (pan={survey_pan_deg:+.0f} deg)...", flush=True)
    robot.set_gripper_torque(robot.open_torque_raw)
    robot.move_joints_smooth(np.append(q_surv, GRIP_SCAN_RAD), max_speed_rads=0.80, check_selfcol=False)
    time.sleep(0.15)

    q_meas_np = robot.q6()
    p_tcp_np, yaw_tcp_f = fk_fn(q_meas_np[:5])
    pan_min = pan_max = float(math.atan2(float(p_tcp_np[1]), float(p_tcp_np[0])))
    p_cmd = torch.as_tensor(p_tcp_np[None], dtype=torch.float32)
    yaw_cmd = float(yaw_tcp_f)
    q_cmd_arm = torch.as_tensor(q_meas_np[:5][None], dtype=torch.float32, device=device)
    q_cmd_grip = torch.tensor([float(q_meas_np[5])], dtype=torch.float32, device=device)
    prev_act = torch.zeros((1, policy.act_dim), dtype=torch.float32, device=device)
    prev_q = q_meas_np.copy()
    t_prev = time.time()
    h = policy.init_hidden(1, device)

    descended = False
    high_hold = 0
    last_tau_raw = robot.hold_torque_raw

    for step_i in range(PICK_MAX_STEPS):
        t0 = time.time()
        robot.check_health()
        d3, _ = cam.depth_for_policy(device)
        q_now = robot.q6()
        dt_real = max(0.05, time.time() - t_prev)
        t_prev = time.time()
        dq_est = (q_now - prev_q) / dt_real
        prev_q = q_now.copy()

        p_meas_np, yaw_meas_f = fk_fn(q_now[:5])
        pan_cur_f = float(math.atan2(float(p_meas_np[1]), float(p_meas_np[0])))
        pan_min, pan_max = min(pan_min, pan_cur_f), max(pan_max, pan_cur_f)

        proprio = torch.cat(
            [
                torch.as_tensor(q_now[None], dtype=torch.float32, device=device),
                (torch.as_tensor(dq_est[None], dtype=torch.float32, device=device) * 0.2).clamp(-3.0, 3.0),
                torch.cat([q_cmd_arm, q_cmd_grip.unsqueeze(-1)], dim=-1),
                prev_act[:, :6],
                torch.as_tensor(robot.last_load_norm[None], dtype=torch.float32, device=device),
                torch.tensor([[robot.read_voltage_norm()]], dtype=torch.float32, device=device),
                torch.tensor([[p_meas_np[0] * 5.0, p_meas_np[1] * 5.0, p_meas_np[2] * 5.0, pan_min, pan_max]], dtype=torch.float32, device=device),
            ],
            dim=-1,
        )
        a, h = policy.step(d3, proprio, h)
        a_c = a.clamp(-1.0, 1.0)
        p_cmd, yaw_cmd, q_arm_np, g_rad, last_tau_raw = _step_robot_action(
            robot, ik_fn, a_c, p_meas_np, yaw_meas_f, q_now, p_cmd, yaw_cmd, q_cmd_grip, torque_min_nm
        )
        q_cmd_arm = torch.as_tensor(q_arm_np[None], dtype=torch.float32, device=device)
        q_cmd_grip = torch.tensor([g_rad], dtype=torch.float32, device=device)
        prev_act = a_c

        if p_meas_np[2] <= 0.055:
            descended = True
        gap_now = grip_rad_to_width_m(q_now[5])
        d_roi = d3[0, 0, 52:88, 20:76]
        v_roi = d3[0, 2, 52:88, 20:76] > 0.5
        near_jaw_frac = float(((d_roi < (0.125 / 0.45)) & v_roi).float().mean().item())

        if step_i % 6 == 0:
            print(
                f"  [pick t={step_i:3d}] tcp=({p_meas_np[0] * 100:.1f},{p_meas_np[1] * 100:+.1f},{p_meas_np[2] * 100:.1f})cm "
                f"gap={gap_now * 1000:.1f}mm nj={100 * near_jaw_frac:.0f}%",
                flush=True,
            )
            if rec is not None:
                rec.set_label(f"pick t={step_i:03d} z={p_meas_np[2] * 100:.1f}cm gap={gap_now * 1000:.1f}mm")

        jaw_stalled = (g_rad < -0.02) and ((float(q_now[5]) - g_rad) >= 0.035)
        has_obj = jaw_stalled and (
            (gap_now >= robot.empty_gap_m + 0.0026)
            or (gap_now >= robot.empty_gap_m + 0.0012 and near_jaw_frac >= robot.empty_nj + 0.12)
        )
        if descended and p_meas_np[2] >= 0.064 and has_obj and abs(dq_est[5]) < 0.25:
            high_hold += 1
            if high_hold >= HOLD_STEPS:
                print(f"[pick] Lift confirmed at step {step_i} (gap={gap_now * 1000:.1f} mm)!", flush=True)
                if rec is not None:
                    rec.set_label(f"LIFT OK gap={gap_now * 1000:.1f}mm", snapshot=True)
                return True, max(last_tau_raw, robot.hold_torque_raw)
        else:
            high_hold = 0

        rem = 0.10 - (time.time() - t0)
        if rem > 0:
            time.sleep(rem)

    return False, max(last_tau_raw, robot.hold_torque_raw)


@torch.no_grad()
def run_place_cycle(
    robot: SafeRealSO101,
    cam: OrbbecHttpClient,
    place_policy: DepthPolicy,
    rt_cfg: dict,
    bik_cpu: SO101Kinematics,
    device: torch.device,
    hold_tau_raw: int,
    rec: KinectVideoRecorder | None = None,
) -> bool:
    """End-to-end pure-depth box search, carry, descent, and release."""
    fk_fn, ik_fn = _make_kin_helpers(bik_cpu, float(robot.table_dz))
    torque_min_nm = float(rt_cfg.get("torque_min_nm", 0.28))

    robot.set_gripper_torque(max(int(hold_tau_raw), robot.hold_torque_raw))
    q_now = robot.q6()
    p_now, _ = fk_fn(q_now[:5])
    if p_now[2] < 0.145:
        pan_cur = math.atan2(float(p_now[1]), float(p_now[0]))
        r_hi = float(np.clip(math.hypot(float(p_now[0]), float(p_now[1])), 0.205, 0.270))
        p_up = np.array([r_hi * math.cos(pan_cur), r_hi * math.sin(pan_cur), 0.185], dtype=np.float64)
        y_up = float((pan_cur + math.pi) % (2.0 * math.pi) - math.pi)
        q_up, err_up = ik_fn(p_up, y_up, np.array([-pan_cur, -0.4, 0.15, 1.45, -0.5 * math.pi]), iters=20)
        if err_up < 0.015:
            robot.move_joints_smooth(np.append(q_up, -0.15), max_speed_rads=0.70, check_selfcol=False)
            time.sleep(0.10)

    print("[place] Searching for storage box and placing...", flush=True)
    q_meas_np = robot.q6()
    q_grip_start = float(q_meas_np[5])
    g_hold_init = float(max(GRIP_MIN, q_grip_start - 0.14))
    p_tcp_np, yaw_tcp_f = fk_fn(q_meas_np[:5])
    pan_min = pan_max = float(math.atan2(float(p_tcp_np[1]), float(p_tcp_np[0])))
    p_cmd = torch.as_tensor(p_tcp_np[None], dtype=torch.float32)
    yaw_cmd = float(yaw_tcp_f)
    q_cmd_arm = torch.as_tensor(q_meas_np[:5][None], dtype=torch.float32, device=device)
    q_cmd_grip = torch.tensor([g_hold_init], dtype=torch.float32, device=device)
    g_act0 = float(np.clip(2.0 * (g_hold_init - GRIP_MIN) / (GRIP_MAX - GRIP_MIN) - 1.0, -1.0, 1.0))
    prev_act = torch.tensor([[0.0, 0.0, 0.0, 0.0, g_act0, 0.85]], dtype=torch.float32, device=device)
    prev_q = q_meas_np.copy()
    t_prev = time.time()
    h = place_policy.init_hidden(1, device)
    open_hold = 0

    for step_i in range(PLACE_MAX_STEPS):
        t0 = time.time()
        robot.check_health()
        d3, _ = cam.depth_for_policy(device)
        q_now = robot.q6()
        dt_real = max(0.05, time.time() - t_prev)
        t_prev = time.time()
        dq_est = (q_now - prev_q) / dt_real
        prev_q = q_now.copy()

        p_meas_np, yaw_meas_f = fk_fn(q_now[:5])
        pan_cur_f = float(math.atan2(float(p_meas_np[1]), float(p_meas_np[0])))
        pan_min, pan_max = min(pan_min, pan_cur_f), max(pan_max, pan_cur_f)

        proprio = torch.cat(
            [
                torch.as_tensor(q_now[None], dtype=torch.float32, device=device),
                (torch.as_tensor(dq_est[None], dtype=torch.float32, device=device) * 0.2).clamp(-3.0, 3.0),
                torch.cat([q_cmd_arm, q_cmd_grip.unsqueeze(-1)], dim=-1),
                prev_act[:, :6],
                torch.as_tensor(robot.last_load_norm[None], dtype=torch.float32, device=device),
                torch.tensor([[robot.read_voltage_norm()]], dtype=torch.float32, device=device),
                torch.tensor([[p_meas_np[0] * 5.0, p_meas_np[1] * 5.0, p_meas_np[2] * 5.0, pan_min, pan_max]], dtype=torch.float32, device=device),
            ],
            dim=-1,
        )
        a, h = place_policy.step(d3, proprio, h)
        a_c = a.clamp(-1.0, 1.0)
        p_cmd, yaw_cmd, q_arm_np, g_rad, _ = _step_robot_action(
            robot, ik_fn, a_c, p_meas_np, yaw_meas_f, q_now, p_cmd, yaw_cmd, q_cmd_grip, torque_min_nm
        )
        q_cmd_arm = torch.as_tensor(q_arm_np[None], dtype=torch.float32, device=device)
        q_cmd_grip = torch.tensor([g_rad], dtype=torch.float32, device=device)
        prev_act = a_c

        if step_i % 6 == 0:
            print(
                f"  [place t={step_i:2d}] tcp=({p_meas_np[0] * 100:.1f},{p_meas_np[1] * 100:+.1f},{p_meas_np[2] * 100:.1f})cm "
                f"g={q_now[5]:+.2f}",
                flush=True,
            )
            if rec is not None:
                rec.set_label(f"place t={step_i:02d} z={p_meas_np[2] * 100:.1f}cm")

        rel_thr = max(0.38, q_grip_start + 0.12)
        if q_now[5] > rel_thr and g_rad > rel_thr:
            open_hold += 1
            if open_hold >= 3:
                print(f"[place] Released inside box at step {step_i} -- retreating up!", flush=True)
                robot.set_gripper_torque(robot.open_torque_raw)
                pan_ret = math.atan2(float(p_meas_np[1]), float(p_meas_np[0]))
                r_ret = float(np.clip(math.hypot(float(p_meas_np[0]), float(p_meas_np[1])), 0.195, 0.270))
                p_ret = np.array([r_ret * math.cos(pan_ret), r_ret * math.sin(pan_ret), 0.175], dtype=np.float64)
                y_ret = float((pan_ret + math.pi) % (2.0 * math.pi) - math.pi)
                q_ret, err_ret = ik_fn(p_ret, y_ret, np.array([-pan_ret, -0.4, 0.15, 1.45, -0.5 * math.pi]), iters=20)
                if err_ret < 0.015:
                    robot.move_joints_smooth(np.append(q_ret, 0.70), max_speed_rads=0.80, check_selfcol=False)
                return True
        else:
            open_hold = 0

        rem = 0.10 - (time.time() - t0)
        if rem > 0:
            time.sleep(rem)

    robot.set_gripper_torque(robot.open_torque_raw)
    return False


def main():
    ap = argparse.ArgumentParser(description="Safe Real SO-101 + Orbbec Gemini 305 Pure-Depth Toy Cleanup")
    ap.add_argument("--stage", choices=("check", "run"), default="check")
    ap.add_argument("--ckpt", type=str, default=str(DEFAULT_PICK_CKPT), help="pick policy weights (.pt)")
    ap.add_argument("--place-ckpt", type=str, default=str(DEFAULT_PLACE_CKPT), help="place policy weights (.pt)")
    ap.add_argument("--port", type=str, default=SERIAL, help="SO-101 USB serial device path")
    ap.add_argument("--orbbec-url", type=str, default="http://127.0.0.1:8651")
    ap.add_argument("--no-flip-180", action="store_true", help="disable 180-deg image rotation")
    ap.add_argument("--max-picks", type=int, default=12, help="maximum pick-and-place rounds")
    ap.add_argument("--hold-torque-raw", type=int, default=420, help="STS3215 gripper Torque_Limit (140-480)")
    ap.add_argument("--crop-dx", type=int, default=None, help="55-deg depth crop X offset in px (default -28 flipped, 0 unflipped)")
    ap.add_argument("--crop-dy", type=int, default=None, help="55-deg depth crop Y offset in px (default 47 flipped, 0 unflipped)")
    ap.add_argument("--kinect-video", type=str, default="", help="optional third-person Kinect v2 RGB MP4 output path")
    args = ap.parse_args()

    flip_180 = not args.no_flip_180
    crop_dx = args.crop_dx if args.crop_dx is not None else (-28 if flip_180 else 0)
    crop_dy = args.crop_dy if args.crop_dy is not None else (47 if flip_180 else 0)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    cam = OrbbecHttpClient(
        url=args.orbbec_url,
        flip_180=flip_180,
        crop_dx=crop_dx,
        crop_dy=crop_dy,
    )

    if args.stage == "check":
        rd = ArmReader(port=args.port)
        q = rd.q6()
        rd.close()
        d3, sq = cam.depth_for_policy(device)
        v_pct = 100.0 * float(d3[0, 2].mean().item())
        valid_sq = sq[(sq >= 0.04) & (sq <= 1.2)]
        med_cm = float(np.median(valid_sq)) * 100.0 if valid_sq.size else 0.0
        out_p = ROOT / "reports/orbbec_check.png"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        vis = _vis_depth_3ch(d3[0].cpu().numpy(), size=288)
        # Draw expected jaw-zone target box & center crosshair to help tune --crop-dx / --crop-dy
        cv2.line(vis, (144, 0), (144, 288), (80, 220, 80), 1)
        cv2.rectangle(vis, (60, 156), (228, 264), (80, 220, 80), 1)
        cv2.putText(vis, "jaws center here", (68, 278), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(vis, f"dx={crop_dx} dy={crop_dy} flip={int(flip_180)}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_p), vis)
        print(
            f"[check] SO-101 q_deg={[round(math.degrees(x), 1) for x in q]} | "
            f"Orbbec 96x96 valid={v_pct:.1f}%, median={med_cm:.1f} cm | saved -> {out_p}",
            flush=True,
        )
        return

    pick_policy, pick_rt = load_depth_policy(args.ckpt, device)
    place_policy, place_rt = load_depth_policy(args.place_ckpt, device)
    bik_cpu = SO101Kinematics("cpu")

    robot = SafeRealSO101(port=args.port, hold_torque_raw=args.hold_torque_raw)
    rec = KinectVideoRecorder(
        Path(args.kinect_video) if args.kinect_video else None,
        summary_png=ROOT / "reports/kinect_summary.png" if args.kinect_video else None,
    )
    try:
        q_t0 = np.append(np.deg2rad([0.0, -55.0, 25.0, 80.0, -90.0]), GRIP_SCAN_RAD)
        robot.move_joints_smooth(q_t0, max_speed_rads=0.65, check_selfcol=False)
        robot.tare_empty_jaw(cam, device)
        rec.set_label("START", snapshot=True)

        placed = 0
        consec_misses = 0
        survey_pans = [0.0, 22.0, -22.0]
        for rnd in range(args.max_picks):
            pan_deg = survey_pans[rnd % len(survey_pans)]
            rec.set_label(f"ROUND {rnd + 1}: PICK (pan={pan_deg:+.0f}, placed={placed})")
            held, hold_tau = run_pick_cycle(robot, cam, pick_policy, pick_rt, bik_cpu, device, survey_pan_deg=pan_deg, rec=rec)
            if held:
                consec_misses = 0
                rec.set_label(f"ROUND {rnd + 1}: PLACE (#{placed + 1})")
                run_place_cycle(robot, cam, place_policy, place_rt, bik_cpu, device, hold_tau, rec=rec)
                placed += 1
                rec.set_label(f"AFTER DROP #{placed}", snapshot=True)
            else:
                consec_misses += 1
                rec.set_label(f"ROUND {rnd + 1}: NO GRASP ({consec_misses}/3)", snapshot=True)
                if consec_misses >= 3:
                    print("[run] 3 consecutive empty surveys -- table appears clear!", flush=True)
                    break
        print(f"[run] Finished: placed {placed} item(s).", flush=True)
    finally:
        robot.safe_park_and_close()
        rec.close()


if __name__ == "__main__":
    main()
