# Simulation Is All You Need

Pre-trained inference weights, calibration tools, and hardware runtime for autonomous depth-based manipulation on the **Seeed Studio SO-ARM101 Pro** robot arm.

Two complete real-world manipulation skills are included — ready to run directly on hardware with **zero real-world demonstrations** and **zero per-object programming**:

| Experiment | Task | Sensors Required | Pre-Trained Weights |
|---|---|---|---|
| **1. Jenga Stacking** | Pick wooden Jenga blocks and stack them into a tower | Kinect v2 + USB wrist camera | `weights/jenga/grasp.pt`, `weights/jenga/place.pt` |
| **2. Pure-Depth Toy Cleanup** | Autonomously survey a cluttered desk, pick arbitrary unseen toys, and drop them into a storage box | Wrist-mounted Orbbec Gemini 305 (pure depth only, zero RGB, zero external camera) | `weights/toys/pick.pt`, `weights/toys/place.pt` |

<p align="center">
  <img src="docs/media/tower_3blocks_hero.gif" width="48%" alt="SO-101 Jenga stacking"/>
  <img src="docs/media/real_tower_place_block3.gif" width="48%" alt="SO-101 placing block 3"/>
</p>

---

## Quick Start

### 1. Install Dependencies

Requires Python 3.12 (`uv` is used if installed; falls back to `python3.12 -m venv` + `pip`). On macOS (Apple Silicon) or Linux:

```bash
# Base setup (SO-101 + Orbbec Gemini 305 Toy Cleanup)
./setup.sh

# Add --kinect if you also want to run Kinect v2 Jenga Stacking
./setup.sh --kinect
```

### 2. Calibrate Your Arm & Table Height

Find your SO-101 USB serial port (scripts auto-detect `/dev/tty.usbmodem*` or `/dev/ttyACM*` when `SO101_PORT` is unset) and calibrate your specific arm with LeRobot (once per arm):

```bash
export SO101_PORT=/dev/tty.usbmodemXXXXXXXX   # or /dev/ttyACM0 on Linux

# Verify the servo bus is reachable
.venv/bin/python scripts/scan_bus.py

# Calibrate YOUR arm's servo endpoints (saved to ~/.cache/huggingface/lerobot/calibration/...)
.venv/bin/lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port="$SO101_PORT" \
  --robot.id=my_follower

# Measure your desk height relative to the robot base -> writes config/hw_offsets.yaml
.venv/bin/python scripts/hw_eval.py touchoff --port "$SO101_PORT"
```

> **Important:** Never reuse another arm's `my_follower.json` homing offsets (`calibration/robots/so_follower/my_follower.example.json` is included as a schema reference only). If `lerobot-calibrate` asks whether to reuse an existing file, type `c` to calibrate fresh for your servos.

> **Safety:** Always clear the table and keep a hand near the arm's **12 V power switch**. Pressing `Ctrl-C` holds the current pose or parks safely before releasing torque. See [docs/HARDWARE.md](docs/HARDWARE.md) for the full safety & calibration checklist.

---

## Running Experiment 1: Jenga Block Stacking

**Hardware:** SO-ARM101 Pro + Kinect v2 (side/overhead view of the workspace) + USB wrist camera (`32×32` or `38×38` UVC module on the kit mount) + standard `75 × 23 × 13 mm` wooden blocks.

1. **Start the wrist camera bridge** (Terminal 1):
   ```bash
   # macOS (list camera names with: ffmpeg -f avfoundation -list_devices true -i "")
   .venv/bin/python scripts/wristcam_server.py --name "USB HD Camera"

   # Linux (V4L2)
   .venv/bin/python scripts/wristcam_server.py --backend opencv --index 0
   ```
2. **Set the Kinect workspace crop** (once, Terminal 2):
   ```bash
   .venv/bin/python scripts/calib_gui.py
   ```
   Follow the browser UI to click the 4 corners of the workspace and save `config/workspace_crop.yaml`.
3. **Run the pre-trained Jenga tower builder** (Terminal 2):
   ```bash
   # Build a 3-block tower using both learned grasp and place policies
   N=3 PLACE=policy scripts/run_tower.sh

   # Or run a single grasp -> place cycle directly
   .venv/bin/python scripts/hw_eval.py chain --port "$SO101_PORT" --place-level 1
   ```
   *(First run downloads `Depth-Anything-V2-Small-hf` from Hugging Face before enabling arm torque.)*

A scripted wrist-camera baseline is also included (`scripts/run_scripted_tower.sh`).

---

## Running Experiment 2: Pure-Depth Toy Cleanup

**Hardware:** SO-ARM101 Pro + **Orbbec Gemini 305** mounted on the wrist (3D-printable mount STL/STEP in [`hardware/orbbec305_wrist_mount/`](hardware/orbbec305_wrist_mount/)). No RGB camera and no external third-person camera are needed — both the pick and box-placement policies run end-to-end from a single `96 × 96` wrist depth stream and joint telemetry.

1. **Start the Orbbec depth server** (Terminal 1):
   ```bash
   # macOS requires sudo for libuvc; on Linux run without sudo once Orbbec udev rules are installed (or with sudo)
   sudo .venv/bin/python scripts/orbbec_depth_server.py
   ```
2. **Run a read-only sensor & arm check** (Terminal 2 — zero torque, zero motion):
   ```bash
   .venv/bin/python scripts/real_depth_pick.py --stage check --port "$SO101_PORT"
   ```
   Inspect `reports/orbbec_check.png` — the green target box marks where the gripper jaws should appear at the bottom-center of the `96 × 96` depth view. If your camera is mounted right-side up, pass `--no-flip-180`; adjust `--crop-dx` / `--crop-dy` as needed and pass the same flags to `--stage run`.
3. **Run autonomous toy cleanup** (Terminal 2):
   ```bash
   .venv/bin/python scripts/real_depth_pick.py --stage run --port "$SO101_PORT"
   # (include --no-flip-180 / --crop-dx / --crop-dy if customized above)
   ```
   Scatter small toys on the desk and place an open storage box within reach. The arm surveys the table from high altitude, picks each toy, locates the box purely from depth, drops the toy inside, and parks cleanly once the table is clear.

---

## Repository Layout

```text
├── config/                   # Hardware workspace bounds, offsets, and example camera configs
├── calibration/              # Example SO-101 calibration and ChArUco board PDF/PNG
├── docs/HARDWARE.md          # Hardware specs, frames, calibration, and safety limits
├── hardware/                 # 3D-printable Orbbec Gemini 305 wrist mount (STL, STEP, CAD)
├── lerobot_camera_kinect2/   # Kinect v2 pybind11 + LeRobot camera plugin
├── picking/                  # Pure-depth toy cleanup inference runtime (IK, safety, policy)
├── scripts/                  # Hardware runners, camera bridges, and calibration tools
├── stacking/                 # Jenga stacking inference runtime and shared SO-101 drivers
├── urdf/so101/               # SO-101 URDF and STL meshes
└── weights/                  # Inference-only policy weights for both experiments
    ├── jenga/{grasp,place}.pt
    └── toys/{pick,place}.pt
```

---

## Utilities

- **Interactive arm teleop & browser UI:** `.venv/bin/python scripts/arm_ui.py`
- **Single-joint hardware smoke test:** `.venv/bin/python scripts/test_follower_move.py`
- **Low-speed Cartesian tracking check:** `.venv/bin/python scripts/hw_eval.py lowspeed --no-calibration-ok`

## License

MIT — see [LICENSE](LICENSE).
