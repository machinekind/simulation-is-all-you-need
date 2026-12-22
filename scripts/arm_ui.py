"""Web UI to inspect and drive the SO-101 arm: joint sliders, gripper-tip x/y/z IK targets, and optional Kinect view.

Run:  .venv/bin/python scripts/arm_ui.py [PORT]   then open http://127.0.0.1:8642
Starts holding the current pose (torque on). Turning torque on sets every goal to the current pose so nothing jumps.
x/y/z are in cm in the robot base frame (URDF): x forward, y left, z up, origin at the base.
"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking.hw import default_port  # noqa: E402
from recorder import Recorder

SERIAL = default_port(sys.argv[1] if len(sys.argv) > 1 else None, strict=True)
HTTP_PORT = 8642
MARGIN_DEG = 3.0  # stay this far inside the calibrated range
ACCEL = 30  # servo acceleration register (0-254); low = gentle starts/stops

arm = SOFollower(SOFollowerRobotConfig(port=SERIAL, id="my_follower"))
arm.connect(calibrate=False)  # torque off, position mode
bus = arm.bus
lock = threading.Lock()
JOINTS = list(bus.motors)
ARM_JOINTS = JOINTS[:5]  # everything but the gripper

URDF = Path(__file__).resolve().parent.parent / "urdf/so101/so101_new_calib.urdf"
kin = RobotKinematics(str(URDF), "gripper_frame_link", ARM_JOINTS)
kin_lock = threading.Lock()  # placo solver is not thread-safe
STEP_M = 0.005  # Cartesian path step (5 mm)
MAX_IK_ERR_M = 0.01  # reject targets the arm can't reach within 1 cm

# Optional Kinect v2 view (640x360 RGB + aligned depth). The UI works without Kinect installed.
try:
    from lerobot_camera_kinect2 import Kinect2Camera, Kinect2CameraConfig
    cam = Kinect2Camera(Kinect2CameraConfig(width=640, height=360, use_depth=True))
    cam.connect(warmup=False)
except Exception as e:
    print(f"Kinect not available ({e}); running without camera.")
    cam = None


def joint_limits() -> dict[str, list[float]]:
    """Calibrated range per joint in UI units (degrees; gripper 0-100)."""
    res = bus.resolution("sts3215") - 1
    out = {}
    for j in JOINTS:
        c = bus.calibration[j]
        if j == "gripper":
            out[j] = [0.0, 100.0]
        elif j == "wrist_roll":
            out[j] = [-170.0, 170.0]
        else:
            half = (c.range_max - c.range_min) / 2 * 360 / res
            out[j] = [round(-half + MARGIN_DEG, 1), round(half - MARGIN_DEG, 1)]
    return out


LIMITS = joint_limits()
state = {"pos": {}, "load": {}, "temp": {}, "torque": False, "goal": {}, "error": None,
         "xyz": None, "target_xyz": None, "ik_msg": ""}
motion_id = 0  # bumped by every new command; a running Cartesian move stops when it changes


def fk_cm(q: dict[str, float]) -> list[float]:
    with kin_lock:
        T = kin.forward_kinematics(np.array([q[j] for j in ARM_JOINTS], float))
    return [round(float(v) * 100, 1) for v in T[:3, 3]]


def clamp(j: str, v: float) -> float:
    lo, hi = LIMITS[j]
    return max(lo, min(hi, float(v)))


def set_speed(steps_per_s: int) -> None:
    for j in JOINTS:
        bus.write("Acceleration", j, ACCEL)
        bus.write("Goal_Velocity", j, int(steps_per_s))


def reconnect() -> None:
    """USB dropped (cable/board reset): reopen the port. The servos keep their own torque and goal."""
    global motion_id
    motion_id += 1  # stop any running x/y/z move
    with lock:
        try:
            bus.disconnect(disable_torque=False)
        except Exception:
            pass
        try:
            bus.connect()
            state["error"] = "USB link dropped and was reconnected."
        except Exception as e:
            state["error"] = f"USB link lost, retrying… ({e})"
            time.sleep(1)


def poll() -> None:
    n = 0
    while True:
        try:
            with lock:
                state["pos"] = {k: round(v, 1) for k, v in bus.sync_read("Present_Position", num_retry=2).items()}
            state["xyz"] = fk_cm(state["pos"])
            with lock:
                if n % 10 == 0:
                    state["load"] = bus.sync_read("Present_Load", normalize=False, num_retry=1)
                    state["temp"] = bus.sync_read("Present_Temperature", normalize=False, num_retry=1)
            state["error"] = None
        except Exception as e:  # keep the UI alive through a dropped packet
            state["error"] = str(e)
            if "No such device" in str(e) or "not connected" in str(e).lower():
                reconnect()
        n += 1
        time.sleep(0.05)


def torque(on: bool) -> None:
    global motion_id
    motion_id += 1  # cancel any running x/y/z move
    with lock:
        if on:
            pos = bus.sync_read("Present_Position")
            goal = dict(pos)  # hold exactly where it is (may sit just past the soft limits at rest)
            bus.sync_write("Goal_Position", goal)
            state["goal"] = goal
            bus.enable_torque()
        else:
            bus.disable_torque()
    state["torque"] = on


def solve_ik(seed: np.ndarray, target_m: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, float]:
    """Joint angles (deg) putting the gripper tip at target_m, keeping orientation R loosely."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, target_m
    q = seed.copy()
    with kin_lock:
        for _ in range(4):
            q = kin.inverse_kinematics(q, T, position_weight=1.0, orientation_weight=0.01, max_iters=15)
        q = np.array([clamp(j, v) for j, v in zip(ARM_JOINTS, q)])
        err = float(np.linalg.norm(kin.forward_kinematics(q)[:3, 3] - target_m))
    return q, err


def move_xyz(target_cm: list[float]) -> str:
    """Plan a straight-line path to the target, check every step is reachable, then run it."""
    global motion_id
    if not state["torque"]:
        return "Enable torque first."
    q0 = np.array([state["goal"].get(j, state["pos"][j]) for j in ARM_JOINTS], float)
    with kin_lock:
        T0 = kin.forward_kinematics(q0).copy()
    start, target = T0[:3, 3], np.array(target_cm, float) / 100
    n = max(1, int(np.ceil(np.linalg.norm(target - start) / STEP_M)))
    path, q = [], q0
    for i in range(1, n + 1):
        q, err = solve_ik(q, start + (target - start) * i / n, T0[:3, :3])
        if err > MAX_IK_ERR_M:
            return f"Unreachable: {err * 100:.1f} cm off at step {i}/{n}. Nothing moved."
        path.append(q)
    motion_id += 1
    my_id = motion_id
    state["target_xyz"] = [round(v, 1) for v in target_cm]

    def run():
        for qs in path:
            if motion_id != my_id or not state["torque"]:
                return
            goals = dict(zip(ARM_JOINTS, map(float, qs)))
            with lock:
                bus.sync_write("Goal_Position", goals)
            state["goal"].update(goals)
            time.sleep(0.04)  # 5 mm / 40 ms ≈ 12 cm/s max along the path
        # Closed-loop touch-up: gravity makes joints settle short of their goals (soft P gain),
        # so measure where the tip really is and re-aim by the leftover error.
        aim, q = target.copy(), path[-1]
        for _ in range(4):
            for _ in range(30):  # wait (max 3 s) until the joints stop moving
                time.sleep(0.1)
                if motion_id != my_id or not state["torque"]:
                    return
                a = dict(state["pos"])
                time.sleep(0.1)
                if all(abs(state["pos"][j] - a[j]) < 0.3 for j in ARM_JOINTS):
                    break
            miss = target - np.array(state["xyz"]) / 100
            if np.linalg.norm(miss) < 0.003 or np.linalg.norm(miss) > 0.03:
                break  # close enough, or something is wrong (blocked / pushed) - don't chase it
            aim = aim + miss
            if np.linalg.norm(aim - target) > 0.03:
                break
            q, err = solve_ik(q, aim, T0[:3, :3])
            if err > MAX_IK_ERR_M:
                break
            goals = dict(zip(ARM_JOINTS, map(float, q)))
            with lock:
                bus.sync_write("Goal_Position", goals)
            state["goal"].update(goals)

    threading.Thread(target=run, daemon=True).start()
    return f"Moving {n * STEP_M * 100:.1f} cm in {n} steps."


def move(goals: dict[str, float]) -> None:
    global motion_id
    if not state["torque"]:
        return
    motion_id += 1  # a slider drag cancels a running x/y/z move
    goals = {j: clamp(j, v) for j, v in goals.items() if j in JOINTS}
    with lock:
        bus.sync_write("Goal_Position", goals)
    state["goal"].update(goals)


def read_state() -> dict[str, float]:
    with lock:
        return bus.sync_read("Present_Position", num_retry=2)


def read_action() -> dict[str, float]:
    # Torque on: what we command. Torque off (arm guided by hand): {} -> recorder uses the measured pose.
    return dict(state["goal"]) if state["torque"] else {}


recorder = Recorder(cam, JOINTS, read_state, read_action) if cam else None


def depth_vis(d: np.ndarray) -> np.ndarray:
    d = d[..., 0].astype(np.float32)
    v = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(d, 0, 2000), alpha=255 / 2000), cv2.COLORMAP_TURBO)
    v[d == 0] = 0
    return v


PAGE = (Path(__file__).with_name("arm_ui.html")).read_text


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json", code=200):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self._send(PAGE(), "text/html; charset=utf-8")
        elif self.path == "/state":
            rec = recorder.status if recorder else None
            self._send(json.dumps({**state, "limits": LIMITS, "joints": JOINTS, "cam": cam is not None, "rec": rec}))
        elif self.path.startswith(("/cam.mjpg", "/depth.mjpg")) and cam:
            self._stream(depth=self.path.startswith("/depth"))
        else:
            self._send("{}", code=404)

    def _stream(self, depth: bool):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                try:
                    img = depth_vis(cam.read_latest_depth(1000)) if depth else \
                        cv2.cvtColor(cam.read_latest(1000), cv2.COLOR_RGB2BGR)
                except Exception:
                    time.sleep(0.2)
                    continue
                jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                time.sleep(1 / 15)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        try:
            if self.path == "/torque":
                torque(bool(body["on"]))
            elif self.path == "/move":
                move(body)
            elif self.path == "/xyz":
                msg = move_xyz([float(body["x"]), float(body["y"]), float(body["z"])])
                state["ik_msg"] = msg
                return self._send(json.dumps({"ok": not msg.startswith(("Unreachable", "Enable")), "msg": msg}))
            elif self.path == "/record":
                if not recorder:
                    return self._send(json.dumps({"ok": False, "msg": "No camera, so no recording."}))
                act = body.get("action")
                msg = recorder.start(body.get("task", "")) if act == "start" else recorder.stop(save=act == "stop")
                return self._send(json.dumps({"ok": True, "msg": msg}))
            elif self.path == "/speed":
                with lock:
                    set_speed(int(body["value"]))
            else:
                return self._send("{}", code=404)
            self._send(json.dumps({"ok": True}))
        except Exception as e:
            self._send(json.dumps({"ok": False, "error": str(e)}), code=500)


if __name__ == "__main__":
    with lock:
        set_speed(400)
    # The follower driver leaves torque ON after connecting; hold the current pose so the UI matches.
    torque(True)
    threading.Thread(target=poll, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", HTTP_PORT), Handler)
    srv.daemon_threads = True  # don't wait for open video streams on exit
    print(f"Arm UI on http://127.0.0.1:{HTTP_PORT}  (Ctrl-C to quit; torque is released on exit)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if recorder:
            print("\nSaving any open episode…")
            recorder.close()
        if cam:
            cam.disconnect()
        with lock:
            bus.disable_torque()
        arm.disconnect()
        print("\nTorque off, disconnected.")
