# Hardware Setup, Calibration & Safety Guide

This repository contains the hardware runtime, calibration utilities, and pre-trained inference weights for running two autonomous depth-based manipulation policies on a **Seeed Studio SO-ARM101 Pro** follower arm:

1. **Jenga Block Stacking** (`scripts/hw_eval.py`, `scripts/run_tower.sh`) — SO-ARM101 + Kinect v2 + wrist USB camera.
2. **Pure-Depth Toy Cleanup** (`scripts/orbbec_depth_server.py`, `scripts/real_depth_pick.py`) — SO-ARM101 + wrist-mounted Orbbec Gemini 305 (depth only, no RGB, no external camera).

---

## 1. Supported Hardware

| Component | Specification | Notes |
|---|---|---|
| Robot arm | Seeed Studio SO-ARM101 Pro follower (6 × Feetech STS3215, 12 V supply) | Controlled via LeRobot 0.7.0 (`SOFollower`) |
| URDF | `urdf/so101/so101_new_calib.urdf` | Joint zero = midpoint of LeRobot calibrated range |
| Experiment 1 cameras | Microsoft Kinect v2 (512×424 depth @ 30 Hz via `libfreenect2`) + 32×32/38×38 USB wrist camera (`scripts/wristcam_server.py`) | Depth-Anything-V2-Small fills Kinect holes and converts wrist frames to relative depth |
| Experiment 2 camera | Orbbec Gemini 305 active-stereo depth camera (640×480 @ 30 Hz) | 3D-printable wrist mount STL/STEP in `hardware/orbbec305_wrist_mount/` |
| Host computer | macOS (Apple Silicon, PyTorch MPS) or Linux (CPU / CUDA) | 10 Hz policy loop (~5–15 ms inference) |

---

## 2. Coordinate Frames & Control Interface

- **Robot base frame:** URDF `base_link` (`+x` forward, `+y` left, `+z` up, units in metres and radians).
- **TCP (tool center point):** centered between the fixed and moving gripper pads, `9 mm` above the pad tips (`TCP_IN_GRIPPER = [3.6, -0.2, -95.0] mm` in `gripper_link`).
- **Table height offset (`config/hw_offsets.yaml`):** measured once per desk via `scripts/hw_eval.py touchoff` so the physical table plane aligns with `z = 0`.
- **Policy control rate:** `10 Hz`. Both runners enforce smooth joint interpolation, workspace bounds, and CAD self-collision checks on every control tick.

---

## 3. Calibration Checklist

1. **Servo bus discovery & joint calibration:**
   ```bash
   # Find your USB serial port (e.g., /dev/tty.usbmodem* on macOS or /dev/ttyACM0 on Linux)
   ls /dev/tty.usbmodem* /dev/ttyACM* 2>/dev/null
   export SO101_PORT=/dev/tty.usbmodemXXXXXXXX

   # Calibrate your specific follower arm with LeRobot:
   .venv/bin/lerobot-calibrate --robot.type=so101_follower --robot.port="$SO101_PORT" --robot.id=my_follower
   ```
   LeRobot writes your personal calibration directly to `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json`, which all kinematics and hardware scripts read automatically (`calibration/robots/so_follower/my_follower.example.json` is provided as a reference template only).

2. **Table height touch-off (shared by both experiments):**
   ```bash
   .venv/bin/python scripts/hw_eval.py touchoff --port "$SO101_PORT"
   ```
   Make sure nothing is under the gripper. The arm descends slowly at 2 mm/step until contact is detected and writes `config/hw_offsets.yaml`.

3. **Experiment 1 (Jenga) — Kinect workspace crop & wrist camera:**
   - Start the wrist camera bridge: `.venv/bin/python scripts/wristcam_server.py`
   - Run the Kinect crop GUI: `.venv/bin/python scripts/calib_gui.py` (saves `config/workspace_crop.yaml`).
   - Optionally run full Kinect extrinsics calibration:
     ```bash
     .venv/bin/python scripts/kinect_calibrate.py record --poses 15
     .venv/bin/python scripts/kinect_calibrate.py solve
     ```

4. **Experiment 2 (Toys) — Orbbec Gemini 305 mount & depth check:**
   - Print and install `hardware/orbbec305_wrist_mount/orbbec305_wrist_mount.stl` (see `hardware/orbbec305_wrist_mount/README.md`).
   - Start the depth server (`sudo` is required on macOS for `libuvc`; on Linux install Orbbec udev rules or run with `sudo`):
     ```bash
     sudo .venv/bin/python scripts/orbbec_depth_server.py
     ```
   - Verify live depth framing and joint telemetry (read-only, zero motion, zero torque):
     ```bash
     .venv/bin/python scripts/real_depth_pick.py --stage check --port "$SO101_PORT"
     ```
   - Open `reports/orbbec_check.png` and verify the gripper jaws sit centered in the green target box at the bottom of the 96×96 depth view (pass `--no-flip-180` if mounted right-side up, or tune `--crop-dx` / `--crop-dy`, and pass the same flags to `--stage run`).

---

## 4. Safety Guards

Every hardware runner enforces:
- **Stale sensor guard:** stops if depth frames are older than 200–300 ms.
- **Thermal & load guard:** monitors STS3215 `Present_Temperature` and `Present_Load` on every tick.
- **CAD self-collision guard:** verifies minimum mesh clearance between distal arm links (and kit wrist camera geometry) and the base/shoulder before every command.
- **Drop-proof parking:** catches `Ctrl-C` / `SIGTERM`, lifts clear if low, smoothly returns to the initial resting pose, and only then disables torque.
- **Emergency stop:** always keep a hand near the arm's **12 V power switch**.
