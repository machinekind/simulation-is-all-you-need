# Hardware contract: depth-only block stacking

This document fixes how the simulator, recorded data and the real rig talk to the policy. Code that
implements each item is linked. Items marked **OPEN** must be measured before held-out hardware evaluation.

## 1. Discovered hardware and software (2026-11-25)

| Item | Value | Source |
|---|---|---|
| Arm | Seeed SO-ARM101 Pro follower, 6 × Feetech STS3215 (12 V supply), USB `/dev/tty.usbmodem5B901033731` | README, `scripts/arm_ui.py` |
| Controller API | LeRobot 0.7.0 `SOFollower` / `FeetechMotorsBus`; position control only (`Goal_Position`), `Goal_Velocity`, `Acceleration`; feedback `Present_Position`, `Present_Load`, `Present_Temperature` | `lerobot/robots/so_follower` |
| Units on the bus | `DEGREES` mode, 0° = middle of the calibrated range; gripper `RANGE_0_100` | `motors_bus._normalize` |
| URDF | `urdf/so101/so101_new_calib.urdf`; URDF rad = deg2rad(LeRobot deg) (what `arm_ui.py` already feeds placo) | |
| Joint limits | calibrated range − 3° margin: pan ±117.0°, lift ±101.8°, elbow ±94.4°, wrist flex ±100.6°, wrist roll ±170° | `stacking/scene.py::calibrated_limits` |
| Gripper | one fixed jaw + one rotating jaw. Pads (collision boxes fitted to the mesh): fixed pad inner face 7.9 mm from the jaw axis; pads 29 mm long, 16 mm wide; closed gap ≈ 6 mm, policy "open" = 0.40 rad ≈ 42 mm gap | `stacking/scene.py`, `env._jaw_gap_table` |
| Camera | Kinect v2, serial 065486640947, firmware 4.0.3917.0, libfreenect2 (CPU pipeline, ~25–30 fps) | `pykinect2.cpp` |
| Depth mode | 512×424 @ 30 Hz (the only mode), z-depth in mm, 0 = invalid, undistorted via `Registration::apply`; range 0.5–4.5 m; bilateral + edge-aware filters ON (driver defaults, now explicit and recorded) | `KinectStream.info` |
| Depth intrinsics | fx = fy = 367.797, cx = 259.496, cy = 209.888; distortion k1 0.0874, k2 −0.2689, k3 0.0987 (factory) | device |
| Computer | Apple M5 Pro (18 CPU cores, 20-core GPU, Metal/MPS), no CUDA | system_profiler |

## 2. Simulator and training framework

The repository had no simulator or RL framework (LeRobot provides imitation learning and HIL-SERL, not PPO).
Choice: **MuJoCo 4.0.1** (CPU physics, OpenGL/CGL depth rendering) + **PPO written in PyTorch 2.15**
(`stacking/ppo.py`). GPU-batched simulators (Isaac Lab, ManiSkill, MJX/MuJoCo Warp, Genesis) need CUDA or
Vulkan, or lack maintained depth rendering on macOS. MuJoCo imports the repo's URDF directly. CPU
multiprocessing (`stacking/vecenv.py`) gives ~1,800–3,500 steps/s in state mode and ~130 steps/s per
process with depth rendering.

Physics settings, chosen by `scripts/sim_validate.py`:
- timestep 1 ms, implicit-fast integrator;
- elliptic friction cone, impratio 10;
- contacts on pads, blocks, table and arm links: solref (0.01, 1), solimp (0.9, 0.99, 0.002).

Collision model:
- finger pads are boxes (the gripper mesh's convex hull would fill the gap between the jaws);
- arm-link meshes collide with the table and blocks only;
- blocks are boxes, so per-episode size randomization can edit the model.

## 3. Frames and units
- **Robot frame**: URDF `base_link`. x forward, y left, z up; metres, radians, seconds.
- **Camera frame**: OpenCV optical (x right, y down, z forward). `T_rc` = camera pose in the robot frame.
- **TCP** (control point) = grasp centre between the pads: gripper_link (3.6, −0.2, −95.0) mm. That is
  11.5 mm from the fixed pad's inner face (half a 23 mm grip) and 9 mm above the pad bottoms. The URDF
  `gripper_frame_link` sits on the fixed jaw's face; centring it over a block lands the fixed pad on top.
- **Tool yaw** ψ: angle of gripper_link y (along the pads) in the xy plane. It is **absolute**: ψ and ψ+π put
  the moving jaw on opposite sides of the block.
- **Joint vector** q6: 5 arm joints (rad) + jaw angle (rad).
- **Gripper mapping** LeRobot 0–100 ↔ jaw rad: linear over the URDF range (−0.1745 … 1.7453 rad).
  **OPEN G1**: measure the jaw gap at 0/25/50/75/100.

## 4. Action semantics (identical in sim and on hardware: `stacking/control.py`)
Policy rate 10 Hz. Action a ∈ [−1, 1]⁵:
- a[0:3]: commanded-TCP increment, × 10 mm per step;
- a[3]: yaw increment, × 8° per step;
- a[4]: absolute gripper command (−1 closed … +1 open = 42 mm).

The controller turns that into joint goals:
1. Integrate the commanded target.
2. Clip it to the workspace bounds (x 0.11–0.27, y ±0.17, z 0.003–0.10 m).
3. Keep it within 15 mm of the **measured** TCP. This anti-windup lead also caps the force a blocked arm can press with (~6 N).
4. Clip the yaw so the implied wrist roll stays 10° inside its range.
5. Solve gripper-down damped-least-squares IK.
6. Cap the per-step joint change: 12° in sim, 6° on hardware.
7. Send Goal_Position.

The STS3215 internal position loop does the servoing. No torque control is used.

**Reach limit.** With the gripper pointing down and the calibrated limits, the TCP can rise above
z ≈ 0.085 m only for x ∈ [0.17, 0.20] m (z_max ≈ 0.10 m). So the stack region is centred at
(0.185, 0.0); a six-block tower top (78 mm) leaves ~30 mm of clearance.

## 5. Observations (actor = deployable inputs only)
Built by the same functions in all three interfaces (`stacking/obs.py`, `preprocess.py`, `perception.py`).

| Key | Shape | Content |
|---|---|---|
| `depth` | 2×96×96 | Native ROI crop (square, from calibration: 184 px nominal) → valid-weighted area resample. ch0 = metric depth − depth of the stack centre (×10); ch1 = validity mask. Preprocessing version `pre_v1`. |
| `cam` | 17 | Crop intrinsics (4), ESTIMATED extrinsic R (9) and t (3), frame age (s) |
| `proprio` | 29 | Measured joints, FK TCP, tool yaw (sin/cos of 2ψ and ψ), jaw, command lead, gripper cmd, previous action, joint velocity estimate |
| `goal` | 8 | Stack-region centre offset, stack yaw, **depth-estimated** stack level, blocks in the target tower, task one-hot |

RGB never reaches the policy. It may be saved separately (JPEG, `rgb/`) for human review.

`priv` (simulator state) feeds only the critic and the diagnostic state policy. `scripts/sim_validate.py::check_leak`
verifies that changing simulator-only state leaves every actor input bit-identical.

## 6. Timing
- Kinect device timestamps tick at 0.125 ms; frames arrive at 33.3 ms intervals, with 18–46 ms host-arrival jitter (measured).
- Each logged frame stores `depth_sequence`, `depth_timestamp`, `host_time` and `wall_time`.
- Arm reads store `q6_time`.
- On hardware, `cam[-1]` is the frame age at observation time. In sim it is the simulated latency plus stale-frame age.
- Obs→action latency is logged per step (`obs_to_action_s`).

## 7. Interfaces
| Interface | Class | Depth source | Joints |
|---|---|---|---|
| Simulation | `stacking/env.py::StackingEnv` | MuJoCo render of the ROI → `KinectToFModel` | MuJoCo qpos + noise |
| Recorded data | `stacking/recording.py::Session`, `scripts/replay.py` | `data/kinect/<split>/<session>/chunk_*.npz` | logged `q6` |
| Hardware | `stacking/hw.py::HardwareRobot` | `KinectStream` (background thread) | `Present_Position` |

## 8. Safety on hardware (`stacking/hw.py`)
Any of these holds the current pose (torque on):
- stale depth (> 200 ms);
- missing or poor calibration (residual > 4 mm);
- bus read/write errors;
- servo temperature > 60 °C;
- |Present_Load| > 600 on an arm joint (unexpected contact; provisional threshold, tune during pilot trials);
- IK error > 10 mm;
- Ctrl-C.

The arm also runs slower than in sim: Goal_Velocity 300, Acceleration 30, 6°/step joint cap. The 12 V switch is the hard stop. There is no exploratory RL on hardware.

## 9. Open items (measure before held-out hardware evaluation)
- **B1** Block dimensions and mass (calipers, scale) → `task_v1.block`, `randomization.scene.block_size_scale`, `dynamics.block_density`.
- **G1** Gripper command ↔ jaw gap map; pad friction.
- **T1** Table height relative to `base_link` (the calibration solves for it: `extrinsics.table_z_m`).
- **C1** Kinect mount at the recommended pose (≈0.7 m from the stack, from the robot's right, ~45° down), then `kinect_calibrate.py`.
- **S1** Servo model: run `hw_eval.py lowspeed` and fit `servo_kp_scale` / sag to the measured tracking error.
- **K1** Kinect suitability recordings (`config/kinect_protocol.yaml`) → `kinect_analyze.py` → randomization v2 with measured ranges.
