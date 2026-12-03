# simulation-is-all-you-need

An **SO-101 robot arm that stacks wooden blocks**: a 3D-printed hobby arm, a Kinect v2, a wrist camera and a Mac.

**On the real arm, it already builds towers.** A scripted teacher surveys the table with the wrist camera, then for each block it:
1. picks the block;
2. carries it to the tower;
3. lowers it on top with the yaw aligned;
4. squeezes the top two layers flush.

It has built 3-block towers on its own, starting from a messy table. Alongside that, we train a **camera-only learned student** in a MuJoCo simulation of the same rig to do the whole job without any scripted perception. The student is sim-only so far.

<p align="center">
  <img src="docs/media/real_tower_place_block3.gif" width="720" alt="Real SO-101 placing the third block on a tower: Kinect view on the left, wrist camera on the right"><br>
  <em>Real arm, 2x speed: block 3 goes on the tower, then the jaws squeeze the layers flush. Kinect view on the left, wrist camera on the right. Scripted wrist-camera teacher, no learned policy.</em>
</p>

<p align="center">
  <img src="reports/tower_3blocks_kinect.jpg" width="420" alt="The real SO-101 arm next to a 3-block tower it built">
  <img src="reports/tower_3blocks_wrist.png" width="300" alt="The same tower seen from the wrist camera"><br>
  <em>The finished 3-block tower, from the side and from the wrist camera.</em>
</p>

## Status

| Piece | Where it stands |
|---|---|
| **Real-arm tower (scripted wrist-camera teacher)** | **Works: 3-block towers built from a messy table.** It uses [`scripts/scripted_tower.py`](scripts/scripted_tower.py). It handles blocks on their edge, tangles and touching blocks, and re-measures the tower after each placement. It stopped at 3 only because no more blocks were left in reach. |
| Simulation of the rig (arm, blocks, Kinect, wrist camera, randomisation) | Works. It is used for all training. |
| Scripted expert (privileged, sim only) | 90–100 % complete on 0–2-block scenes, 84 % on 3 blocks, 65 % on 4 blocks. Correct stop 96 %. |
| Learned camera-only student | **Sim only so far.** From the home pose: empty table ~80–90 % correct stop, **1-block scenes ~25 % complete**, 2+ blocks rarely complete. See [`docs/BUILD_STUDENT.md`](docs/BUILD_STUDENT.md). |
| Learned student on the real arm | **Not tried yet.** First it has to finish 1-block scenes reliably in sim. |

The teacher is hand-coded perception and motion, not a learned policy. The learned student's goal is to replace it with a policy that runs from camera pixels alone.

## The real-arm tower teacher

[`scripts/scripted_tower.py`](scripts/scripted_tower.py) with [`stacking/wrist_locate.py`](stacking/wrist_locate.py). All motion goes through the `stacking/hw.py` safety wrapper.

```mermaid
flowchart LR
  cal["Kinect self-calibration<br/>table plane + moving-arm ICP<br/>(re-solved if the camera moved)"] --> survey
  survey["Wrist-camera survey<br/>arm sweeps poses; wood-colour<br/>segmentation, CAD jaw mask,<br/>split touching blocks"] --> pick["Pick the nearest flat block<br/>refine with the camera turned 90°,<br/>top-down grasp across the block"]
  pick --> touch{"Touch test:<br/>block on its edge?"}
  touch -- "yes" --> topple["Topple / flatten sweep"] --> survey
  touch -- "no" --> carry["Lift and carry to the tower"]
  carry --> place["Lower onto the MEASURED top block,<br/>yaw aligned, release"]
  place --> squeeze["Squeeze: open jaws span the top two<br/>layers, close, open → flush"]
  squeeze --> check["Re-measure the tower height"]
  check -- "next level" --> survey
  check -- "tower failed" --> undo["Take the remains apart, restart<br/>(run_scripted_tower.sh)"]
```

Lessons that made it work:
- **Wrist camera over Kinect for block positions.** The Kinect's camera-to-robot transform kept drifting because the camera got bumped, and daylight washes out table depth near the window.
- **Place on the measured top block**, not on the nominal tower spot.
- **The squeeze step** gives mechanical alignment across the block width and in yaw. It is what made 3-high towers come out flush.

## How it fits together

```mermaid
flowchart LR
  subgraph SIM["MuJoCo sim of the rig (stacking/)"]
    direction TB
    scene["scene.py + env.py<br/>SO-101, table, 0-5 blocks,<br/>prebuilt towers, unreachable blocks"]
    rand["Domain randomisation<br/>config/randomization_v3.yaml<br/>camera pose, lens, lighting,<br/>servo lag, calibration error"]
    kin["Kinect ToF model<br/>sensor_model.py<br/>noise, holes, flying pixels,<br/>multipath, drift"]
    wr["Wrist camera<br/>wrist.py<br/>random FOV / mount / distortion"]
    da["Depth Anything V2 (frozen)<br/>da_obs.py<br/>wrist RGB → rel. depth,<br/>Kinect hole fill"]
    scene --> kin & wr
    rand --> scene
    wr --> da
    kin --> da
  end

  expert["Scripted expert<br/>expert.py<br/>(privileged: true block poses,<br/>Markov, sim only)"]
  dagger["DAgger trainer<br/>scripts/build_dagger.py<br/>expert labels every visited state,<br/>β-mixed rollouts, ring buffer"]
  student["Camera-only student<br/>temporal.py · TemporalStudent<br/>(no block positions)"]
  evals["Sim evals<br/>scripts/diag/eval_build*.py<br/>reports/build/*.json<br/>W&B: scripts/wandb_sync.py"]

  SIM -- "privileged state" --> expert
  SIM -- "camera obs + proprio" --> dagger
  expert -- "action labels" --> dagger
  dagger --> student
  student -- "drives rollouts (1-β)" --> SIM
  student --> evals

  subgraph REAL["Real rig (macOS)"]
    direction TB
    arm["SO-101 follower<br/>LeRobot 0.7 · STS3215 servos<br/>stacking/hw.py safety wrapper"]
    kinect["Kinect v2<br/>libfreenect2 + own pybind11 binding<br/>lerobot_camera_kinect2/"]
    wcam["Wrist cam 'USB HD Camera'<br/>scripts/wristcam_server.py"]
    selfcal["Self-calibration<br/>kinect_selfcal.py<br/>table plane + moving-arm ICP"]
    tower["Scripted tower (hand-coded)<br/>scripts/scripted_tower.py<br/>✔ 3 blocks"]
    kinect --> selfcal --> arm
    wcam --> tower --> arm
  end

  evals -. "when 1-block sim is reliable<br/>(not yet)" .-> REAL
```

### Inside the student

<p align="center">
  <img src="docs/media/student_sim_1block.gif" width="480" alt="Simulated SO-101: the camera-only student stacks one block, goes home and stops by itself"><br>
  <em>Sim, 2x speed: the learned student, which sees no block positions, stacks one block and decides on its own that it is done.</em>
</p>

The student gets **no block positions, no tower level and no task state**. It sees only:
- the Kinect depth crop;
- wrist-camera depth from Depth Anything;
- joint angles plus its previous action;
- what it knows about its own camera.

It has to see what is left to stack, and it decides by itself when to go home and stop.

```mermaid
flowchart TB
  k["Kinect depth crop<br/>[depth, valid mask], holes filled by DA"] --> ek["Kinect encoder<br/>ResNet-18-small, sim-pretrained"]
  w["Wrist RGB → Depth Anything V2<br/>normalised inverse depth"] --> ew["Wrist encoder<br/>ResNet-18-small"]
  p["Proprio: 6 joints, velocities,<br/>previous action"] --> tok
  c["Camera info vector"] --> tok
  ek --> tok["Token MLP<br/>one token e_t per 10 Hz step"]
  ew --> tok
  tok --> buf["TokenBuffer: last 31 tokens (3.1 s)<br/>same padding in training and on the robot"]
  buf --> tcn["Causal dilated temporal conv<br/>kernel 3, dilations 1-2-4-8 → h_t"]
  tcn --> act["Action head<br/>Δxyz, yaw, gripper"]
  tcn --> build["Build head (aux)<br/>p(done), level, blocks left, holding"]
  tcn --> aim["Aim head (aux)<br/>gripper-frame offset to the expert's goal"]
  ek --> geo["Geometry heads (aux)<br/>visible block / support geometry"]
  ew --> geo
  build --> stop{"StopRule<br/>p(done) > 0.5 and not holding<br/>for 5 steps"}
  stop -- yes --> home["Scripted go-home from proprio<br/>→ hold 3 s → episode ends"]
  act --> ctl["Cartesian controller<br/>stacking/control.py → IK → joint goals"]
```

The aux heads train on sim-only labels and are thrown away at deployment, except the build head, which feeds the stop decision. A **block-count curriculum** ([`scripts/diag/build_curriculum.py`](scripts/diag/build_curriculum.py)) and a **dedicated stop classifier** ([`scripts/stop_classifier.py`](scripts/stop_classifier.py)) are the current experiments against the plateau.

## Key results (sim)

From-home evaluation: the student drives and nothing is injected. "Complete" means every pickable block ended up in the tower **and** the student stopped correctly. There are 12–16 episodes per cell, so each number is about ±12 %.

| Checkpoint | 0 blocks | 1 block | 2 blocks | Stacked / episode |
|---|---|---|---|---|
| 1.0M steps | 75 % | 0 % | 0 % | 0.02 |
| 1.3M | 75 % | 8 % | 0 % | 0.13 |
| 1.747M (aim head; `best_home_1p74M.pt`) | 81 % | 6 % | 6 % | 0.29 |
| 1.94M, wider descent gate, stop rule | 94 % | 25 % | 0 % | — |
| Curriculum run (vast) at 2.077M | — | 25 % | — | — |
| Scripted expert, same scenes | 100 % | 96 % | 98 % | — |

The changes that moved these numbers, in order, were:
1. More gradient updates per step.
2. A done state with no joint-speed test.
3. Expert tolerances that a camera policy can actually meet.
4. A 3 s home hold before the stop.
5. The aim head.
6. A wider descent gate.

The main bottleneck is **millimetre placement from cameras**: the aim head's median error near a block is still about 10 mm. Full log: [`docs/BUILD_STUDENT.md`](docs/BUILD_STUDENT.md), [`reports/overnight_2026-12-03.md`](reports/overnight_2026-12-03.md).

## Setup

macOS on Apple silicon, with Homebrew and [uv](https://github.com/astral-sh/uv) installed. The script below:
- creates a Python 3.12 `.venv`;
- installs LeRobot 0.7, MuJoCo, placo and the other dependencies;
- builds libfreenect2 from source;
- builds the Kinect pybind11 binding;
- installs the arm calibration.

```bash
./setup.sh
```

The sim needs OpenGL for depth rendering, so run it outside any sandbox that blocks the GPU. Depth Anything V2 Small is downloaded from Hugging Face on first use. After that, set `HF_HUB_OFFLINE=1`.

Some optional tools read credentials from a git-ignored `.env`: `WANDB_API_KEY` for `scripts/wandb_sync.py`, and the vast.ai CLI login for `scripts/remote/`. Never commit it.

## Running

**Simulation, expert and student**

```bash
# sanity checks of the physics and scene
.venv/bin/python scripts/sim_validate.py

# scripted expert on build scenes, per block count
.venv/bin/python scripts/diag/eval_build.py --episodes 40 --out reports/build/expert.json

# train the camera-only build student with DAgger (Mac smoke test; real runs: see the script header)
.venv/bin/python scripts/build_dagger.py --name smoke_build --envs 4 --groups 1 --steps 2000 --buffer 4000

# GPU box (vast.ai): Depth Anything on the GPU, two env groups pipelined
python scripts/build_dagger.py --name build_s0 --envs 36 --groups 2 --da-trt --init runs/vast_s2v3/latest.pt

# evaluate a student from home, exactly as it would run on the robot (TokenBuffer, StopRule)
HF_HUB_OFFLINE=1 .venv/bin/python scripts/diag/eval_build_student.py --ckpt runs/<run>/latest.pt \
    --episodes 16 --out reports/build/<name>.json

# videos of student episodes, live W&B charts of every run in runs/
.venv/bin/python scripts/diag/student_success_videos.py --help
.venv/bin/python scripts/wandb_sync.py
```

Older pipelines are still here: PPO with an asymmetric critic in `scripts/train.py`, state-teacher DAgger in `scripts/dagger.py`, and encoder pretraining in `scripts/pretrain_encoders.py`. Each script's docstring has its usage.

**Real arm**

```bash
.venv/bin/python scripts/arm_ui.py            # web UI on :8642 (sliders, xyz IK, Kinect streams, record)
.venv/bin/python scripts/calib_gui.py         # camera setup on :8643 (live depth, workspace crop)
.venv/bin/python scripts/wristcam_server.py   # wrist cam on :8650; run it from Terminal.app (camera permission)

# hand-coded wrist-camera tower (self-calibrates the Kinect at start)
.venv/bin/python scripts/scripted_tower.py --scan-only
.venv/bin/python scripts/scripted_tower.py --levels 3
LEVELS=4 scripts/run_scripted_tower.sh        # retries from level 0 on a failed tower

# staged evaluation of learned (ActorCritic) policies: lowspeed → pick_replace → one_on_base → …
.venv/bin/python scripts/hw_eval.py lowspeed
```

All real-arm motion goes through `stacking/hw.py`, which checks:
- box limits;
- an obstacle map;
- self-collision;
- contact and lag;
- servo load and temperature.

Ctrl-C holds the pose. The 12 V switch is the hard stop.

## Hardware

- **Arm:** Seeed SO-ARM101 Pro (SO-101), STS3215 servos, driven through [LeRobot](https://github.com/huggingface/lerobot) 0.7.0. The follower **needs the 12 V supply**: on 5 V its servos answer on the bus but never move.
- **Kinect v2:** runs through libfreenect2 (CPU depth pipeline, about 30 fps on Apple silicon) with our own pybind11 binding. It is packaged as a LeRobot camera plugin in [`lerobot_camera_kinect2/`](lerobot_camera_kinect2/). It needs a real USB 3 port. Its depth is mirrored relative to the policy crop, and `hw.py` undoes this.
- **Wrist camera:** an HBV-W20217 board that shows up as "USB HD Camera". Pick it by name, not index, because indices shift when an iPhone camera appears. Intrinsics and the hand-eye mount correction live in `calibration/wristcam/`.
- **Self-calibration:** the Kinect gets bumped, so [`stacking/kinect_selfcal.py`](stacking/kinect_selfcal.py) solves the camera pose on every run:
  1. RANSAC fit of the table plane, which gives tilt and height;
  2. FFT match of the moving-arm silhouette against the CAD model, which gives heading and xy;
  3. constrained ICP with an arm depth-bias term.

  `MoveWatch` re-checks for camera moves on every look.

More detail: [`docs/HARDWARE_CONTRACT.md`](docs/HARDWARE_CONTRACT.md) covers frames, units, actions and safety, and [`docs/SIM2REAL_REPORT.md`](docs/SIM2REAL_REPORT.md) has what we learned about the Kinect, the servos and reach.

## Repo layout

| Path | What |
|---|---|
| `stacking/` | Core library. The sim is `scene.py`, `env.py`, `vecenv*.py`, `sensor_model.py`, `wrist.py` and `da_obs.py`. The expert is `expert.py` and `scripted.py`. The policies are `temporal.py` (build student) and `ppo.py` (ActorCritic). `control.py` is the controller. Hardware code is `hw.py`, `kinect_selfcal.py`, `wrist_live.py` and `wrist_locate.py`. `gpu/` holds batched GPU warps. |
| `scripts/` | Entry points: training (`build_dagger.py`, `dagger.py`, `train.py`, `pretrain_encoders.py`, `stop_classifier.py`), evaluation (`evaluate.py`, `hw_eval.py`, `hw_report.py`), the real rig (`arm_ui.py`, `calib_gui.py`, `scripted_tower.py`, `wristcam_server.py`, `kinect_*.py`, `recorder.py`) and monitoring (`wandb_sync.py`, `status.py`). |
| `scripts/diag/` | Evals (`eval_build*.py`, `build_curriculum.py`, `hover_diag.py`), calibration helpers (`calib_rig.py`, `wristcam_*`, `wrist_handeye_*`), and one-off servo and debug experiments. |
| `scripts/remote/` | vast.ai launch scripts. They expect a logged-in `vastai` CLI and upload code only, never `.env`, `data/` or `runs/`. |
| `config/` | Versioned task and randomisation configs (`task_v*.yaml`, `randomization_v*.yaml`), rig extrinsics, workspace crop, servo sysid and hardware offsets. |
| `calibration/` | LeRobot arm calibration (follower and leader), plus wrist-camera intrinsics and mount correction. |
| `teachers/` | Small frozen teacher checkpoints used to initialise students. |
| `urdf/so101/` | SO-101 URDF and meshes. |
| `lerobot_camera_kinect2/` | Kinect v2 LeRobot camera plugin and its libfreenect2 binding. |
| `docs/` | Design notes and plans (`BUILD_STUDENT.md`, `HARDWARE_CONTRACT.md`, `SIM2REAL_REPORT.md`, `TASK_V3_PLAN.md`, …). |
| `reports/` | Eval JSONs (`reports/build/`), figures, calibration overlays, real-vs-sim comparisons. Videos stay out of git. |
| `runs/`, `data/` | **Not in git.** Checkpoints, training logs, recorded datasets and Kinect sessions. |

### Cleanup ideas (not done yet, on purpose)

These were left alone because training was running from this folder:
- Group the hardware entry points into `scripts/hw/` and the sim evals into `scripts/eval/`. Both are still imported by path from other scripts and from live runs.
- Move the old servo-debug scripts from `scripts/diag/` (`diag_*.py`, `debug_move*.py`, `dump_regs.py`) into `scripts/diag/servo_debug/`.
- Delete the local `*.bak_*` backups. They are already git-ignored.

## License

Not chosen yet. Until a license is added, all rights are reserved. The SO-101 URDF and meshes come from the [SO-ARM100 project](https://github.com/TheRobotStudio/SO-ARM100) under its own license.
