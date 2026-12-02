# soarm101 — home VLA rig on a Mac

A Seeed **SO-ARM101 Pro** follower arm and a **Kinect v2** (RGB + depth), driven from a Mac with
[LeRobot](https://github.com/huggingface/lerobot) 0.7.0. The goal is a home setup for VLA
research: record demonstrations into a LeRobot dataset, then train SmolVLA / π0 / ACT on them.
A wrist camera and leader-arm teleop come later.

What works today:

- **Web UI** (`scripts/arm_ui.py`, http://127.0.0.1:8642):
  - joint sliders and gripper-tip **x/y/z targets** solved with IK (placo + SO-101 URDF);
  - torque on/off;
  - live Kinect RGB and depth streams;
  - a **Record** button.
- **Kinect v2 as a LeRobot camera:**
  - the `lerobot_camera_kinect2` plugin (type `kinect2`);
  - 640×360 RGB plus depth aligned to it pixel-for-pixel, in mm;
  - about 30 fps.
- **Recorder** (`scripts/recorder.py`) writes LeRobot episodes to `data/soarm101_kinect`. Each frame holds:
  - `observation.state`: the 6 joints;
  - `action`: the commanded joint goals;
  - `observation.images.front` (RGB) and `observation.images.front_depth` (depth);
  - the task text.

  Tested on one 183-frame episode at 30.1 fps.

## Depth-only sim-to-real block stacking (`stacking/`)

A MuJoCo simulation of this exact rig, plus PPO training, Kinect recording/calibration/replay tools and a
safety-wrapped hardware evaluator. The goal is to build a six-block tower from depth alone. Read these first:
- [`docs/HARDWARE_CONTRACT.md`](docs/HARDWARE_CONTRACT.md): frames, units, actions, observations, safety, open items.
- [`docs/SIM2REAL_REPORT.md`](docs/SIM2REAL_REPORT.md): what is implemented, simulated results, real results (none yet), blockers.

```bash
uv pip install --python .venv/bin/python mujoco scipy tensorboard matplotlib   # once
# Simulation (depth rendering needs OpenGL: run outside sandboxes that block the GPU)
.venv/bin/python scripts/sim_validate.py                         # physics + integrity checks -> reports/sim_validation.json
.venv/bin/python scripts/train.py --obs state --rand full --name diag_state --steps 8e6 --ent 0.002   # diagnostic only
.venv/bin/python scripts/train.py --obs depth --rand full --name depth_full_s0 --seed 0 --steps 2e7
.venv/bin/python scripts/evaluate.py --ckpt runs/depth_full_s0/latest.pt --task six_block --cond full --split select
# Kinect suitability (step 2), camera calibration, replay
.venv/bin/python scripts/kinect_record.py --list
.venv/bin/python scripts/kinect_analyze.py
.venv/bin/python scripts/calib_gui.py          # http://127.0.0.1:8643: quick setup (live view + workspace crop) or full calibration
.venv/bin/python scripts/kinect_calibrate.py record --poses 15 && .venv/bin/python scripts/kinect_calibrate.py solve   # scripted alternative
.venv/bin/python scripts/replay.py --ckpt runs/depth_full_s0/latest.pt --session data/kinect/heldout/<id> --video
# Hardware (staged; freeze before held-out trials)
.venv/bin/python scripts/hw_eval.py lowspeed
.venv/bin/python scripts/freeze.py runs/depth_full_s0/<ckpt>.pt
.venv/bin/python scripts/hw_eval.py one_on_base --ckpt runs/depth_full_s0/<ckpt>.pt --heldout --trials 20
.venv/bin/python scripts/hw_report.py
```

## Setup

```bash
./setup.sh                          # brew deps, .venv, libfreenect2 build, Kinect binding, calibration
.venv/bin/python scripts/arm_ui.py  # [serial port]; default /dev/tty.usbmodem5B901033731
```

The UI starts with torque **on** and holds the current pose. Ctrl-C turns torque off, which leaves the
arm limp, and releases the Kinect.

## Layout

| Path | What |
|---|---|
| `scripts/arm_ui.py`, `arm_ui.html` | The UI server (stdlib HTTP, MJPEG streams, JSON API: `/state`, `/record`, …) |
| `scripts/recorder.py` | `Recorder`: a 30 Hz loop that writes into `LeRobotDataset` |
| `scripts/kinect_grab.py` | Kinect smoke test: fps, depth stats, saves `kinect_preview.png` |
| `scripts/status.py`, `scan_bus.py` | Read servo registers; scan the bus for IDs and baud rates |
| `scripts/live_leader.py` | Live joint readout of the leader arm |
| `scripts/test_follower_move.py` | The smallest real move: wrist_roll +10° and back |
| `scripts/diag/` | One-off servo experiments from debugging the "servos answer but don't move" problem |
| `lerobot_camera_kinect2/` | The LeRobot camera plugin, plus its own pybind11 binding to libfreenect2 (`pykinect2.cpp`, `build.sh`) |
| `urdf/so101/` | SO-101 URDF and meshes (follower `so101_new_calib.urdf`, leader) |
| `calibration/` | `my_follower` / `my_leader` calibration; `setup.sh` copies them into `~/.cache/huggingface/lerobot/calibration` |

## Things we learned

### Power and servos

- **The follower needs the 12 V adapter.** The Pro kit ships two supplies: 5 V for the leader and 12 V for the follower.
  - On 5 V the follower's STS3215 servos answer on the bus, report sane positions, and accept goals — but never move.
  - Two signs of a power problem: hours of register-level debugging (`scripts/diag/`) found nothing, and the 12 V adapter fixed it at once.
  - If the servos stop answering altogether, check that the 12 V supply is on.
- **USB drops** show up as `Failed to sync read 'Present_Position' … No such device or address`.
  - The UI now reconnects the bus by itself: `disconnect(disable_torque=False)` + `connect()`.
  - That path has not been tested with a real unplug yet.
- **LeRobot's follower `connect()` leaves torque ON.** `configure()` runs inside `torque_disabled()`, which turns torque back on when it exits.
  - So the UI turns torque on explicitly at startup, with goals set to the current pose. That way the UI state and the hardware agree.
- **The soft P gain (16) makes joints sag under gravity.** They settle a few mm short of their goals.
  - x/y/z moves therefore do a closed-loop touch-up, up to 4 times:
    1. wait for the joints to settle;
    2. measure the miss;
    3. re-aim and re-solve the IK.
  - It stops when the miss is under 3 mm or over 3 cm, and when the total re-aim offset passes 3 cm.
- **Cancel moves on torque changes.** Each move runs in a thread with a `motion_id`; toggling torque bumps the id.
  - Without this, a stale move thread once kept chasing a large miss after the user had toggled torque.
- `ACCEL = 30`, written to the `Acceleration` register, gives gentle starts and stops. Joint limits come from calibration, minus a 3° margin.

### Kinect v2 on macOS

- **It needs a real USB 3 (5 Gb/s) port.** On a dock's USB 2 side, or anything that enumerates at 480 Mb/s, the device is detected but never streams.
- **Build libfreenect2 from source:**
  - CPU depth pipeline, OpenGL on, OpenCL off;
  - TurboJPEG from Homebrew;
  - `CMAKE_POLICY_VERSION_MINIMUM=3.5` for new CMake.
- **`pylibfreenect2` doesn't build with current Cython**, so this repo has its own small pybind11 binding:
  - `Kinect.get()` returns color, depth, IR, registered, and optional `color_depth`;
  - the GIL is released while it waits for frames.
- **Depth aligned to the color image** comes from `Registration::apply`'s "bigdepth" output:
  - 1920×1082, with one padding row at the top and one at the bottom to strip;
  - pixels with no reading are `+inf`. Map them to 0 *before* the uint16 cast, otherwise they become 65535 and coverage looks like 100%.
  - Resize depth with nearest-neighbour so object edges don't get mixed depths.
  - Real coverage in a room is about 40–50%. Windows and glare kill the depth.
- Opening the device on macOS sometimes fails (`LIBUSB_ERROR_OTHER`). `connect()` retries 4 times.
- The CPU pipeline gives about 30 fps on Apple silicon.

### LeRobot plumbing

- **Third-party cameras plug in by package name.**
  - Any installed package named `lerobot_camera_*` is imported.
  - `@CameraConfig.register_subclass("kinect2")` registers the config.
  - The factory finds the camera class by dropping "Config" from the config class name.
  - For depth, implement `use_depth` and `read_latest_depth()`.
- **A `(H, W, 1)` feature becomes a depth map** in `hw_to_dataset_features`.
- **Use `save_episode(parallel_encoding=False)` when recording from inside an app.**
  - The default encodes video in a process pool. Its spawned workers re-import the main script, and here that would reconnect the arm.
  - Also call `finalize()` after each episode so the parquet files are closed, and reopen with `LeRobotDataset.resume()`.
- `lerobot[dataset]` is needed for recording; it brings `datasets` and `torchcodec`.
- OpenCV, PyAV and Homebrew ffmpeg each bundle FFmpeg/SDL dylibs. macOS warns about duplicate objc classes. This has been harmless so far.

### Working with the arm

- **Keep test moves small.** There is expensive equipment within reach, so use a few degrees, or wrist_roll first.
- The arm on the Mac's USB is the follower (`my_follower`). The leader isn't wired for teleop yet.
- Aim the Kinect at the workspace, not at the room: in the first test the arm was a small part of the frame.

## Next

- Leader-arm teleop while recording; demos are better than moving sliders.
- A wrist camera.
- Collect episodes and fine-tune SmolVLA.
