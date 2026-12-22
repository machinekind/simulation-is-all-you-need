"""Hardware interface for SO-101 + Kinect v2 (+ optional wrist camera) with live safety checks.

Safety guards (checked every control tick; any violation holds the pose and stops):
  * stale depth frames (> max_depth_age_s)
  * missing or invalid Kinect calibration (when required)
  * bus read/write faults or servo over-temperature
  * unexpected arm contact (|Present_Load| above limit or persistent joint stall)
  * CAD self-collision clearance (forearm / gripper / wrist camera vs base / shoulder)
  * optional Kinect obstacle keep-out map (--wall-guard)
  * workspace Cartesian bounds and per-step joint speed caps
  * Ctrl-C holds the current pose; the 12 V supply switch is the hardware emergency stop.
"""
from __future__ import annotations

import glob
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import CONFIG, ROOT
from .camera import CameraModel
from .config import camera_config, load
from .control import CartesianController, Kinematics, ShiftedKinematics, grip_rad_to_lerobot, lerobot_to_grip_rad
from .obs import History, build_goal, build_proprio
from .perception import StackLevelEstimator
from .preprocess import DepthPreprocessor
from .scene import JOINTS
from .servo import GoalFilter


def default_port(explicit: str | None = None, strict: bool = False) -> str:
    """Resolve SO-101 USB serial port from CLI arg, $SO101_PORT, or auto-detection."""
    if explicit:
        return explicit
    env_p = os.environ.get("SO101_PORT", "").strip()
    if env_p:
        return env_p
    for pat in ("/dev/tty.usbmodem*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]
    if strict:
        raise RuntimeError(
            "No SO-101 USB serial port found. Connect the arm and set SO101_PORT=/dev/tty... or pass --port."
        )
    return ""


SERIAL = default_port(strict=False)


class SafetyStop(RuntimeError):
    pass


class KinectStream:
    """Background-thread Kinect v2 reader exposing undistorted depth frames with timestamps."""

    def __init__(self, keep_rgb: bool = False, pipeline: str = "cpu", keep_color: bool = False, **cfg):
        from lerobot_camera_kinect2 import pykinect2
        for attempt in range(4):
            try:
                self.dev = pykinect2.Kinect(pipeline, True, **cfg)
                break
            except RuntimeError:
                if attempt == 3:
                    raise
                time.sleep(1.5)
        self.keep_rgb = keep_rgb
        self.keep_color = keep_color
        self.lock = threading.Lock()
        self.latest = None
        self.n = 0
        self.err = None
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    @property
    def info(self) -> dict:
        return {
            "serial": self.dev.serial,
            "firmware": self.dev.firmware,
            "intrinsics": self.dev.intrinsics,
            "config": self.dev.config,
        }

    def _loop(self):
        while not self._stop.is_set():
            try:
                f = self.dev.get(2000, False)
                rec = {
                    "depth_mm": f["depth"],
                    "ir": f["ir"],
                    "depth_timestamp": f["depth_timestamp"],
                    "depth_sequence": f["depth_sequence"],
                    "host_time": f["host_time"],
                    "wall_time": time.time(),
                }
                if self.keep_rgb:
                    rec["rgb_small"] = f["color"][::4, ::4].copy()
                if self.keep_color:
                    rec["color"] = f["color"]
                with self.lock:
                    self.latest = rec
                    self.n += 1
            except Exception as e:  # noqa: BLE001
                self.err = e
                time.sleep(0.05)

    def get(self, max_age_s: float = 0.2) -> dict:
        with self.lock:
            rec = self.latest
        if rec is None:
            raise SafetyStop(f"no depth frame yet ({self.err})")
        age = time.time() - rec["wall_time"]
        if age > max_age_s:
            raise SafetyStop(f"stale depth: newest frame is {age * 1000:.0f} ms old ({self.err})")
        return {**rec, "age_s": age}

    def color_for_depth_roi(self, color: np.ndarray, depth_roi_m: np.ndarray, roi) -> np.ndarray:
        """Sample registered RGB for every pixel of the undistorted depth ROI (holes included)."""
        import cv2
        x0, y0, w, h = roi
        z = depth_roi_m.astype(np.float32) * 1000.0
        m = (z > 0).astype(np.float32)
        num = cv2.GaussianBlur(z * m, (0, 0), 12)
        den = cv2.GaussianBlur(m, (0, 0), 12)
        guess = np.where(den > 1e-3, num / np.maximum(den, 1e-6), np.median(z[z > 0]) if (z > 0).any() else 700.0)
        z = np.where(m > 0, z, guess).astype(np.float32)
        u, v = np.meshgrid(np.arange(x0, x0 + w, dtype=np.int32), np.arange(y0, y0 + h, dtype=np.int32))
        cc = self.dev.depth_to_color(u.ravel(), v.ravel(), z.ravel()).reshape(h, w, 2)
        return cv2.remap(color, cc[..., 0].astype(np.float32), cc[..., 1].astype(np.float32), cv2.INTER_LINEAR)

    def close(self):
        self._stop.set()
        self.th.join(timeout=3)
        self.dev.close()


class ArmReader:
    """Read-only SO-101 joint reader (opens the servo bus without enabling torque)."""

    def __init__(self, port: str = SERIAL):
        from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
        port = default_port(port, strict=True)
        candidates = [
            Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json",
            ROOT / "calibration/robots/so_follower/my_follower.json",
        ]
        cal_path = next((p for p in candidates if p.exists()), None)
        if cal_path is None:
            raise RuntimeError(
                "No SO-101 motor calibration found. Run `lerobot-calibrate` for your arm first (see README.md)."
            )
        cal = json.loads(cal_path.read_text())
        motors = {
            j: Motor(cal[j]["id"], "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else MotorNormMode.DEGREES)
            for j in JOINTS
        }
        calib = {j: MotorCalibration(**cal[j]) for j in JOINTS}
        self.bus = SerialMotorsBus(port, motors, calibration=calib)
        self.bus.connect()

    def q6(self) -> np.ndarray:
        """Measured joints in URDF radians (gripper = jaw angle)."""
        p = self.bus.sync_read("Present_Position", num_retry=2)
        q = np.deg2rad([p[j] for j in JOINTS[:5]])
        return np.append(q, lerobot_to_grip_rad(p["gripper"]))

    def hold(self):
        """Enable torque holding the current measured pose."""
        pos = self.bus.sync_read("Present_Position", num_retry=2)
        self.bus.sync_write("Goal_Position", pos)
        self.bus.enable_torque()

    def release(self):
        """Disable torque (support the arm first so it does not drop)."""
        self.bus.disable_torque()

    def close(self):
        self.bus.disconnect(disable_torque=False)


@dataclass
class HwLimits:
    max_depth_age_s: float = 0.2
    load_limit: int = 600
    temp_limit_c: int = 60
    max_joint_step_deg: float = 6.0
    goal_velocity: int = 300
    accel: int = 30
    calib_residual_max_m: float = 0.004
    obstacle_margin_m: float = 0.03
    self_margin_m: float = 0.005
    track_err_deg: float = 15.0
    track_err_steps: int = 3


def rig_crop_roi(rig_cfg: dict, box: dict, pad: int = 4) -> tuple[int, int, int, int]:
    """Square raw-frame pixel window around a robot-frame box using calibrated Kinect extrinsics."""
    i, ex = rig_cfg["intrinsics"], rig_cfg["extrinsics"]
    W, H = 512, 424
    T_cr = np.linalg.inv(np.asarray(ex["T_rc"], float))
    P = np.array([[x, y, z] for x in box["x"] for y in box["y"] for z in box["z"]])
    pc = (T_cr[:3, :3] @ P.T).T + T_cr[:3, 3]
    u = i["fx"] * pc[:, 0] / pc[:, 2] + i["cx"]
    v = i["fy"] * pc[:, 1] / pc[:, 2] + i["cy"]
    if ex.get("mirror_x", False):
        u = (W - 1) - u
    u0, v0 = int(np.floor(u.min())) - pad, int(np.floor(v.min())) - pad
    u1, v1 = int(np.ceil(u.max())) + pad, int(np.ceil(v.max())) + pad
    side = max(u1 - u0, v1 - v0)
    side = min(side + side % 2, W, H)
    cu, cv = (u0 + u1) // 2, (v0 + v1) // 2
    x0 = int(np.clip(cu - side // 2, 0, W - side))
    y0 = int(np.clip(cv - side // 2, 0, H - side))
    return x0, y0, side, side


class HardwareRobot:
    """SO-101 follower via LeRobot + Kinect v2. Holds the pose on any safety stop."""

    def __init__(
        self,
        port: str = SERIAL,
        limits: HwLimits | None = None,
        require_calibration: bool = True,
        keep_rgb: bool = True,
        viewpoint_agnostic: bool = False,
        wrist_size: int = 0,
        da_px: int = 0,
        da_wrist_px: int | None = None,
        wrist_rgb_px: int = 128,
        use_offsets: bool = True,
        n_hist: int = 0,
        obstacle_map: bool = False,
        self_collision: bool = True,
        rig_keepout: bool = False,
        crop_box: dict | None = None,
        unmirror: bool | None = None,
        use_kinect: bool = True,
    ):
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
        self.lim = limits or HwLimits()
        self.agnostic = viewpoint_agnostic
        cam_cfg = self._check_calibration(require_calibration and not viewpoint_agnostic)
        self.cam = CameraModel.from_config(cam_cfg)
        if viewpoint_agnostic and use_kinect:
            crop = CONFIG / "workspace_crop.yaml"
            if not crop.exists():
                raise SafetyStop("no workspace crop: run scripts/calib_gui.py and save config/workspace_crop.yaml")
            self.cam.roi = tuple(int(v) for v in load(str(crop))["native_roi"])
        rig = CONFIG / "rig_camera_extrinsics.yaml"
        rig_cfg = load(str(rig)) if rig.exists() else None
        # libfreenect2 delivers horizontally mirrored depth frames by default.
        self.unmirror = (
            bool(rig_cfg["extrinsics"].get("mirror_x", True)) if rig_cfg else True
        ) if unmirror is None else bool(unmirror)
        if crop_box is not None:
            if rig_cfg is None:
                raise SafetyStop("crop_box requires config/rig_camera_extrinsics.yaml")
            self.cam.roi = rig_crop_roi(rig_cfg, crop_box)
        self.task = load("jenga_runtime")
        off = CONFIG / "hw_offsets.yaml"
        self.table_dz = float(load(str(off)).get("table_dz_m", 0.0)) if off.exists() and use_offsets else 0.0
        self.kin = ShiftedKinematics(self.table_dz) if self.table_dz else Kinematics()
        if self.table_dz:
            print(f"hardware frame shifted by {self.table_dz * 100:+.1f} cm in z (config/hw_offsets.yaml)", flush=True)
        self.ctrl = CartesianController.from_task(self.kin, self.task)
        ws = CONFIG / "hw_workspace.yaml"
        if rig_keepout and ws.exists():
            import yaml
            over = yaml.safe_load(ws.read_text()).get("bounds", {})
            b = {k: list(v) for k, v in self.ctrl.bounds.items()}
            for ax, (lo_, hi_) in over.items():
                b[ax] = [max(b[ax][0], float(lo_)), min(b[ax][1], float(hi_))]
            self.ctrl.bounds = b
            print(f"rig workspace (config/hw_workspace.yaml): x {b['x']} y {b['y']} z {b['z']} m", flush=True)
        self.ctrl.max_joint_step = np.deg2rad(self.lim.max_joint_step_deg)
        self.pre = DepthPreprocessor(
            self.cam,
            cam_cfg["roi"]["policy_size"][0],
            ref_point=(*self.task["workspace"]["stack_region"]["center"], 0.03),
        )
        self.est = StackLevelEstimator(self.pre)
        self._ref_from_crop = viewpoint_agnostic
        self.da = da_px > 0
        self.wrist = None
        self.dap = None
        # Initialize depth model BEFORE enabling arm torque so any first-run model download never stalls live servos.
        if self.da:
            from .da_obs import DAProcessor
            from .wrist_live import WristRGBStream
            self.dap = DAProcessor(px=da_px, S=wrist_size or 96, wrist_px=da_wrist_px)
            self.wrist_rgb_px = wrist_rgb_px
            self.wrist = WristRGBStream()
        elif wrist_size:
            from .wrist_live import WristDepthStream
            self.wrist = WristDepthStream(wrist_size)
        port = default_port(port, strict=True)
        self.arm = SOFollower(SOFollowerRobotConfig(port=port, id="my_follower"))
        self.arm.connect(calibrate=False)
        self.bus = self.arm.bus
        for j in JOINTS:
            self.bus.write("Acceleration", j, self.lim.accel)
            self.bus.write("Goal_Velocity", j, self.lim.goal_velocity)
        self.hold()
        self.kinect = KinectStream(keep_rgb=keep_rgb, keep_color=self.da) if use_kinect else None
        self.obst = self._build_obstacle_map() if (obstacle_map and self.kinect is not None) else None
        self.selfcol = None
        if self_collision:
            from .obstacles import SelfCollision
            self.selfcol = SelfCollision(self.obst.arm if self.obst is not None else None)
        self._prev_cmd, self._lag_n = None, 0
        self.dt = 1.0 / self.task["control"]["rate_hz"]
        self.stack_c0 = np.array(self.task["workspace"]["stack_region"]["center"])
        self.prev_action = np.zeros(5, np.float32)
        self.prev_q = self.q6()
        self.history = History(n_hist) if n_hist else None
        self.goal_filter = GoalFilter(self.prev_q[:5])
        self.stopped = False

    def _check_calibration(self, required: bool) -> dict:
        cal = CONFIG / "camera_calibrated.yaml"
        if not cal.exists():
            if required:
                raise SafetyStop("invalid calibration: config/camera_calibrated.yaml missing (run scripts/kinect_calibrate.py)")
            return camera_config()
        cfg = load(str(cal))
        ex = cfg.get("extrinsics", {})
        res = ex.get("residual_median_m", 1.0)
        if required and (
            ex.get("verdict") != "OK"
            or ex.get("arm_inlier_frac_5mm", 0.0) < 0.7
            or res > self.lim.calib_residual_max_m
        ):
            raise SafetyStop(
                f"invalid calibration: verdict {ex.get('verdict')}, arm inliers "
                f"{ex.get('arm_inlier_frac_5mm', 0):.0%}, residual {res * 1000:.1f} mm"
            )
        return cfg

    def q6(self) -> np.ndarray:
        try:
            p = self.bus.sync_read("Present_Position", num_retry=2)
        except Exception as e:  # noqa: BLE001
            raise SafetyStop(f"controller fault: {e}") from e
        q = np.deg2rad([p[j] for j in JOINTS[:5]])
        return np.append(q, lerobot_to_grip_rad(p["gripper"]))

    def hold(self):
        pos = self.bus.sync_read("Present_Position")
        self.bus.sync_write("Goal_Position", pos)
        self.bus.enable_torque()

    def check_health(self, expect_contact: bool = False):
        try:
            load_ = self.bus.sync_read("Present_Load", normalize=False, num_retry=1)
            temp = self.bus.sync_read("Present_Temperature", normalize=False, num_retry=1)
        except Exception as e:  # noqa: BLE001
            raise SafetyStop(f"controller fault: {e}") from e
        for j in JOINTS[:5]:
            v = int(load_[j])
            l_ = abs(v) if v < 1024 else v & 0x3FF
            if l_ > self.lim.load_limit and not expect_contact:
                raise SafetyStop(f"unexpected contact: {j} load {l_}")
        hot = {j: t for j, t in temp.items() if t > self.lim.temp_limit_c}
        if hot:
            try:
                temp2 = self.bus.sync_read("Present_Temperature", normalize=False, num_retry=1)
            except Exception as e:  # noqa: BLE001
                raise SafetyStop(f"controller fault: overheating {hot}, re-read failed: {e}") from e
            hot2 = {j: temp2[j] for j in hot if temp2[j] > self.lim.temp_limit_c}
            if hot2:
                raise SafetyStop(f"controller fault: overheating {hot2} (confirmed)")
            print(f"[health] ignored single bad temp read {hot}; re-read { {j: temp2[j] for j in hot} }", flush=True)

    def _build_obstacle_map(self, n: int = 15):
        from .obstacles import ObstacleMap
        cal = CONFIG / "rig_camera_extrinsics.yaml"
        if not cal.exists():
            raise SafetyStop("no obstacle map: config/rig_camera_extrinsics.yaml missing")
        cfg = load(str(cal))
        ex, it = cfg["extrinsics"], cfg["intrinsics"]
        t0 = time.time()
        frames, seq = [], -1
        while len(frames) < n:
            if time.time() - t0 > 15:
                raise SafetyStop("obstacle map: Kinect delivered no frames")
            with self.kinect.lock:
                rec = self.kinect.latest
            if rec is not None and rec["depth_sequence"] != seq:
                seq = rec["depth_sequence"]
                frames.append(rec["depth_mm"].astype(np.float32))
            time.sleep(0.01)
        D = np.stack(frames)
        nv = (D > 0).sum(0)
        depth = np.where(nv >= int(0.8 * n), D.sum(0) / np.maximum(nv, 1), 0) / 1000.0
        q = self.q6()
        m = ObstacleMap.from_depth(
            depth,
            np.array(ex["T_rc"]),
            q,
            float(ex.get("table_z_m", 0.0)),
            it["fx"],
            it["fy"],
            it["cx"],
            it["cy"],
            mirror_x=bool(ex.get("mirror_x", False)),
        )
        c, _ = m.clearance(q)
        print(
            f"obstacle map: {int(m.occ.sum())} occupied 1 cm voxels; arm clearance {c * 100:.1f} cm "
            f"(margin {self.lim.obstacle_margin_m * 100:.0f} cm)",
            flush=True,
        )
        return m

    def _avoid_self_collision(self, q_meas6, q_goal5, grip_rad):
        if self.selfcol is None:
            return q_goal5
        q_goal5 = np.asarray(q_goal5, float)
        m = self.lim.self_margin_m + 0.001
        if self.selfcol.clearance(np.append(q_goal5[:5], grip_rad))[0] >= m:
            return q_goal5
        q_from = self._prev_cmd if self._prev_cmd is not None else np.asarray(q_meas6, float)[:5]
        if self.selfcol.clearance(np.append(q_from[:5], grip_rad))[0] < m:
            return q_goal5
        lo_a, hi_a = 0.0, 1.0
        for _ in range(8):
            a = 0.5 * (lo_a + hi_a)
            if self.selfcol.clearance(np.append(q_from[:5] + a * (q_goal5[:5] - q_from[:5]), grip_rad))[0] >= m:
                lo_a = a
            else:
                hi_a = a
        return q_from[:5] + lo_a * (q_goal5[:5] - q_from[:5])

    def check_self_collision(self, q_meas6, q_goal5, grip_rad):
        if self.selfcol is None:
            return
        for what, q in (
            ("measured pose", np.asarray(q_meas6, float)),
            ("commanded pose", np.append(np.asarray(q_goal5, float)[:5], grip_rad)),
        ):
            c, mov, stat, pt = self.selfcol.clearance(q)
            if c < self.lim.self_margin_m:
                raise SafetyStop(
                    f"self-collision: {what} brings {mov} within {c * 1000:.0f} mm of {stat} "
                    f"(at {np.round(pt * 100, 1)} cm, margin {self.lim.self_margin_m * 1000:.0f} mm)"
                )

    def check_clearance(self, q_goal5, grip_rad):
        if self.obst is None:
            return
        c, pt = self.obst.clearance(np.append(np.asarray(q_goal5, float)[:5], grip_rad))
        if c < self.lim.obstacle_margin_m:
            raise SafetyStop(
                f"obstacle: commanded pose brings the arm within {c * 100:.1f} cm of an obstacle "
                f"(at {np.round(pt * 100, 1)} cm, margin {self.lim.obstacle_margin_m * 100:.0f} cm)"
            )

    def send(self, q_goal5: np.ndarray, grip_rad: float):
        self.check_clearance(q_goal5, grip_rad)
        self._last_sent = np.asarray(q_goal5, float)[:5].copy()
        goals = {j: float(np.rad2deg(v)) for j, v in zip(JOINTS[:5], q_goal5)}
        goals["gripper"] = float(np.clip(grip_rad_to_lerobot(grip_rad), 0, 100))
        try:
            self.bus.sync_write("Goal_Position", goals)
        except Exception as e:  # noqa: BLE001
            raise SafetyStop(f"controller fault: {e}") from e

    def reset_controller(self):
        q = self.q6()
        self.ctrl.reset(q[:5], 1.0)
        self.last_goal = q[:5].copy()
        self._prev_cmd, self._lag_n, self._last_sent, self._q_meas_prev = None, 0, None, None
        self.goal_filter = GoalFilter(q[:5])
        if self.history is not None:
            self.history.reset(q, self.ctrl.q_cmd)
        self.prev_q = q
        self.prev_action[:] = 0
        self.est.reset()

    def observe(self, stack_c, stack_yaw, n_total, lift_only: bool = False) -> tuple[dict, dict]:
        f = self.kinect.get(self.lim.max_depth_age_s)
        q = self.q6()
        if self.obst is not None:
            self.obst.carve(f["depth_mm"] / 1000.0)
        depth_roi = self.pre.crop_native(f["depth_mm"] / 1000.0)
        if self._ref_from_crop and (depth_roi > 0).any():
            self.pre.z_ref = float(np.median(depth_roi[depth_roi > 0]))
            self._ref_from_crop = False
        img = self.pre(depth_roi[:, ::-1] if self.unmirror else depth_roi)
        tcp, _ = self.kin.fk(q[:5])
        level = self.est.update(depth_roi, stack_c, tcp)
        obs = {
            "proprio": build_proprio(self.kin, q, self.ctrl, self.prev_action, self.prev_q, self.dt, self.stack_c0),
            "goal": build_goal(stack_c, self.stack_c0, stack_yaw, level, n_total, False),
            "depth": img,
            "cam": np.concatenate([
                np.zeros(16, np.float32) if self.agnostic else self.cam.info_vector(),
                [f["age_s"]],
            ]).astype(np.float32),
        }
        if self.history is not None:
            obs["hist"] = self.history.push(q, self.ctrl.q_cmd, self.prev_action)
        self.prev_q = q
        raw = {"q6": q, "depth_roi_m": depth_roi, "frame": f, "level": level, "tcp": tcp}
        if self.da:
            import cv2
            try:
                wf = self.wrist.get(max_age_s=0.5)
            except RuntimeError as e:
                raise SafetyStop(f"wrist camera: {e}") from e
            if wf["brightness"] < 15:
                raise SafetyStop(f"wrist camera frame is dark (mean {wf['brightness']:.0f}/255)")
            if wf.get("frozen", 0) >= 5:
                raise SafetyStop(f"wrist camera stream is frozen ({wf['frozen']} identical frames)")
            WR = 128
            rgb = wf["rgb"]
            hh, ww = rgb.shape[:2]
            sq = rgb[:, (ww - hh) // 2:(ww - hh) // 2 + hh]
            krgb = self.kinect.color_for_depth_roi(f["color"], depth_roi, self.cam.roi)
            if self.unmirror:
                krgb = np.ascontiguousarray(krgb[:, ::-1])
            obs["wrist_rgb"] = cv2.resize(
                sq, (self.wrist_rgb_px, self.wrist_rgb_px), interpolation=cv2.INTER_AREA
            ).transpose(2, 0, 1).copy()
            obs["kinect_rgb"] = cv2.resize(krgb, (WR, WR), interpolation=cv2.INTER_AREA).transpose(2, 0, 1).copy()
            raw["wrist"] = {
                "rgb_small": cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA),
                "age_s": wf["age_s"],
                "brightness": wf["brightness"],
            }
            raw["kinect_rgb"] = obs["kinect_rgb"]
            raw["depth_raw_obs"] = obs["depth"].copy()
            obs = self.dap.single(obs)
        elif self.wrist is not None:
            try:
                wf = self.wrist.get(max_age_s=0.5)
            except RuntimeError as e:
                raise SafetyStop(f"wrist camera: {e}") from e
            if wf["brightness"] < 15:
                raise SafetyStop(f"wrist camera frame is dark (mean {wf['brightness']:.0f}/255)")
            obs["wrist"] = wf["obs"]
            raw["wrist"] = wf
        return obs, raw

    def act(self, action: np.ndarray, q6: np.ndarray, duration: float = 0.0, rate_hz: float = 100.0):
        if self.stopped:
            raise SafetyStop("stopped")
        p_meas, _, _ = self.kin.tcp_pose(q6[:5])
        b = self.ctrl.bounds
        if not (b["x"][0] - 0.01 <= p_meas[0] <= b["x"][1] + 0.01 and b["y"][0] - 0.01 <= p_meas[1] <= b["y"][1] + 0.01):
            raise SafetyStop(f"TCP {np.round(p_meas * 100, 1)} cm outside workspace {b}")
        if self._prev_cmd is not None and getattr(self, "_last_sent", None) is not None:
            lag = np.rad2deg(np.abs(q6[:5] - self._last_sent))
            mv = np.rad2deg(np.abs(q6[:5] - self._q_meas_prev)) if getattr(self, "_q_meas_prev", None) is not None else np.full(5, 99.0)
            stalled = (lag > self.lim.track_err_deg) & (mv < 0.5)
            self._lag_n = self._lag_n + 1 if stalled.any() else 0
            if self._lag_n >= self.lim.track_err_steps:
                raise SafetyStop(f"contact? joints {np.round(lag, 1)} deg behind goals for {self._lag_n} steps")
        self._q_meas_prev = q6[:5].copy()
        q_goal, g = self.ctrl.step(action, q6[:5])
        lo, hi = self.kin.lo, self.kin.hi
        q_goal = np.clip(q_goal, lo, hi)
        q_goal = self._avoid_self_collision(q6, q_goal, g)
        self.check_self_collision(q6, q_goal, g)
        self.check_clearance(q_goal, g)
        self._prev_cmd = q_goal.copy()
        n = int(duration * rate_hz)
        if n < 2:
            self.send(q_goal, g)
            self.goal_filter.reset(q_goal)
        else:
            t0 = time.time()
            for k, x in enumerate(self.goal_filter.run(q_goal, duration, rate_hz, lo, hi), 1):
                self.send(x, g)
                time.sleep(max(0.0, t0 + k / rate_hz - time.time()))
        self.last_goal = q_goal.copy()
        self.prev_action = np.clip(np.asarray(action, np.float32), -1, 1)
        return q_goal, g

    def stop(self, reason: str = ""):
        self.stopped = True
        try:
            self.hold()
        finally:
            print(f"[SAFETY STOP] {reason} -> holding pose (torque on). Use the 12 V switch for a hard stop.")

    def close(self, limp: bool = False):
        try:
            if not getattr(self, "released", False):
                self.hold()
            if limp:
                self.bus.disable_torque()
        finally:
            if self.kinect is not None:
                self.kinect.close()
            if self.wrist is not None:
                self.wrist.close()
            self.arm.disconnect() if limp else self.bus.disconnect(disable_torque=False)
