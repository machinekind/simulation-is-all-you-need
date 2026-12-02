# Depth-only sim-to-real stacking: status report

Three things are kept strictly apart here: **implemented** (code that exists and was exercised),
**simulated performance** (numbers from MuJoCo), and **measured real performance** (numbers from the
physical rig). Nothing in this report claims real-world transfer.

## A. Implemented

| Deliverable | Where | Exercised how |
|---|---|---|
| Hardware contract (frames, units, actions, observations, timing, safety) | `docs/HARDWARE_CONTRACT.md` | — |
| MuJoCo model of the rig (repo URDF, box finger pads, table, 6 blocks, Kinect depth camera) | `stacking/scene.py` | `sim_validate.py` |
| Shared Cartesian controller (bounded increments → gripper-down IK → joint goals) | `stacking/control.py` | sim; hardware not run |
| Kinect v2 time-of-flight corruption model (range-dependent AR(1) noise, spatially correlated noise, persistent invalid blobs, edge dropout, flying pixels, corner multipath bias, scale/offset/bias field, warm-up drift) | `stacking/sensor_model.py` | sim |
| Shared depth preprocessing (`pre_v1`), depth-only stack-level perception | `stacking/preprocess.py`, `stacking/perception.py` | sim, synthetic sessions |
| Gymnasium env: 5-stage curriculum, release/retreat/settle placement logic, collapse/drop/collision accounting, asymmetric critic state, frame latency/stale/missing frames, per-episode randomization | `stacking/env.py` | sim |
| Versioned randomization (all ranges currently `provisional`) and task definition | `config/randomization_v1.yaml`, `config/task_v1.yaml` | — |
| PPO (asymmetric critic, curriculum promotion, earlier-stage replay, truncation bootstrapping) | `stacking/ppo.py`, `scripts/train.py` | sim runs below |
| Simulation evaluation (held-out seeds, held-out parameter extrapolation, two/six-block tasks, failure videos) | `scripts/evaluate.py` | oracle + policies |
| Kinect binding extended (depth config, raw depth, device timestamps/sequence, firmware) | `lerobot_camera_kinect2/.../pykinect2.cpp` | live device |
| Kinect recording protocol + recorder (calibration vs held-out split, RGB kept for humans only) | `config/kinect_protocol.yaml`, `scripts/kinect_record.py` | not yet with the rig set up |
| Kinect analysis (noise vs range, temporal/spatial correlation, invalid blobs, edges, flatness, drift, latency, 13 mm feasibility; repeatability separate from accuracy) | `scripts/kinect_analyze.py` | synthetic sessions (`kinect_synth_sessions.py`) |
| Depth-only camera-to-robot calibration (table plane → arm ICP → render-and-compare refinement) | `scripts/kinect_calibrate.py` | synthetic self-test |
| Recorded-observation replay with action inspection | `scripts/replay.py` | needs real recordings |
| Safety-wrapped hardware interface + staged evaluator + freeze + report | `stacking/hw.py`, `scripts/hw_eval.py`, `scripts/freeze.py`, `scripts/hw_report.py` | not run on hardware |

### Engineering findings that changed the design
- **Reach.** Gripper-down reach above z ≈ 0.085 m exists only for x ∈ [0.17, 0.20] m (calibrated limits; the
  URDF limits are tighter). The stack region was moved to (0.185, 0), and transit heights are capped at 0.10 m.
- **TCP.** The URDF `gripper_frame_link` lies on the fixed jaw's inner face. The control point is now the
  grasp centre; grasping on this one-sided gripper needs a ~5 mm approach offset toward the fixed jaw.
- **Tool yaw must be absolute** (which side the moving jaw is on), with the yaw command limited by the wrist-roll range.
- **Anti-windup lead** of the commanded target set to 15 mm. At 30 mm a blocked arm pressed ~12 N into the tower.
- **Contacts.** solref 0.005 at 2 ms blew up when a 12–16 g block was squeezed (3/40 episodes). The chosen
  setting (solref 0.01, solimp 0.9/0.99/2 mm, 1 ms) had 0/60 blow-ups. A guard ends any remaining blow-up
  episode with zero reward, so it can't be exploited.
- **Servo deadband** must act on the position error (as in the STS3215), not on goal changes.
- **Shaping.** Releasing the block used to drop the potential by ~2.5, which taught the policy to never let go.
  The potential now keeps credit for a block resting on the support, and adds +5 per completed level.
- **Curriculum.** Stages must share the same scene and goal encoding. Otherwise the stage-1 skill doesn't
  transfer: a stage-1 policy with 80 % lift success grasped 0/8 times in stage-2 scenes. Privileged block rows
  are also ordered canonically (nearest candidate first), not by block index.
- **Depth-only stack-level estimator.** It needs table-relative heights and horizontal-surface (normal)
  filtering. The oblique camera's view of the tower side faces otherwise swamps the top face.

## B. Simulated performance

### Pre-RL validation (`reports/sim_validation.json`)
FILLED BELOW AT THE END OF THE RUN.

### Training
FILLED BELOW.

## C. Measured real performance
**None yet.** The Kinect and the arm are connected and stream, but the Kinect currently looks at the room,
not the workspace. No suitability recordings, calibration or hardware trials have been run. No transfer is claimed.

## D. Remaining blockers
FILLED BELOW.
