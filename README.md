# simulation-is-all-you-need

**A 3D-printed hobby arm builds a 3-block wooden tower out of a messy table.** It finds every block with **one cheap RGB wrist camera**. There is no depth sensor on the wrist, no markers, and no calibrated overhead camera doing the work. The only other sensor is a decade-old Kinect v2 that gets bumped between runs, and the arm re-calibrates against it every time it starts.

<p align="center">
  <img src="docs/media/tower_3blocks_hero.gif" width="560" alt="Real SO-101 building a 3-block tower: Kinect and wrist camera on top, their depth views below; surveys fast-forwarded and tagged, pick, place and squeeze at 8x"><br>
  <em>Real arm, nothing staged: one complete run, time-compressed. Top: Kinect v2 colour | wrist camera. Bottom: raw Kinect depth (black = no data; the run saved it only during self-calibration, so its last frame is held) | wrist depth from Depth Anything V2, computed afterwards for viewing only, since the builder itself is colour-only. <b>SURVEY</b> = the arm sweeps its wrist camera over the table, and the wrist pane shows what it found, painted green (6x). Picks and placements play at 8x; misses and retries at 40x. Higher-quality version: <a href="docs/media/tower_3blocks_hero.mp4">tower_3blocks_hero.mp4</a>.</em>
</p>

## What it does

- **3 levels from a cluttered table in one run: 10 grasp attempts in 258 s** (2026-12-03). A follow-up run placed a 4th block, but the wrist-camera cable caught it and pulled it off the tower, so 3 is the honest record. Cable routing comes before another try at 4.
- **It looks before it moves.** The wrist camera is the only sensor that finds blocks. The arm sweeps it over the table in a survey, picks the best flat block, refines the block pose with a second close look, grasps, carries it to the tower and lowers it onto the *measured* top block. Then it squeezes the top two layers flush.
- **It copes with its own mistakes.** Lost grips, empty closes, blocks standing on edge and tangles all happen, as the retries in the clip show. The arm re-surveys and tries again, topples blocks that stand on edge, and sweeps tangles flat.

## Why it's harder than it looks

| Part | What it gives you |
|---|---|
| **Arm:** SO-101, STS3215 hobby servos | About 1 cm overshoot on long moves, backlash, and a gripper that stalls at block width |
| **Wrist camera:** a no-name USB board ("USB HD Camera") | RGB only, auto-exposure, a fisheye-ish lens. The 3D-printed mount is off by about 1 cm until a hand-eye correction fixes it. |
| **Kinect v2:** a 2013 ToF camera | Its depth is mirrored and biased. The camera-to-robot transform was off by up to 6 cm before self-calibration, and daylight from the window wipes out table depth. It gets bumped without notice. |
| **Blocks:** plain pine, 7.5 × 2.3 cm | No markers and no distinct colours; just wood on a white table, often touching or overlapping |

Stacking needs millimetres. All of the above delivers centimetres. The gap is closed by *looking more*: surveying from several poses, refining from close up with the camera turned 90°, placing on the measured top block, and letting the gripper's mechanics do the final alignment. That costs time, which is why the surveys are fast-forwarded in the clip, but it works on the real arm with hobby-grade parts.

## How it works

Code: [`scripts/scripted_tower.py`](scripts/scripted_tower.py) runs the build, and [`stacking/wrist_locate.py`](stacking/wrist_locate.py) does the block finding. All motion goes through the [`stacking/hw.py`](stacking/hw.py) safety wrapper.

```mermaid
flowchart LR
  cal["Kinect self-calibration<br/>table plane + moving-arm silhouettes<br/>(re-solved if the camera moved)"] --> survey
  survey["Wrist-camera survey<br/>arm sweeps 5 poses; wood-colour<br/>segmentation, CAD jaw mask,<br/>split touching blocks"] --> pick["Pick the best flat block<br/>refine with the camera turned 90°,<br/>top-down grasp across the block"]
  pick --> touch{"Touch test:<br/>block on its edge?"}
  touch -- "yes" --> topple["Topple / flatten sweep"] --> survey
  touch -- "no" --> carry["Lift and carry to the tower"]
  carry --> place["Lower onto the MEASURED top block,<br/>yaw aligned, release"]
  place --> squeeze["Squeeze: open jaws span the top two<br/>layers, close, open → flush"]
  squeeze --> check["Re-measure the tower height"]
  check -- "next level" --> survey
  check -- "tower failed" --> undo["Take the remains apart, restart<br/>(run_scripted_tower.sh)"]
```

1. **Self-calibration** ([`stacking/kinect_selfcal.py`](stacking/kinect_selfcal.py)). A RANSAC fit of the table plane next to the robot gives the Kinect's tilt and height. Matching the moving arm's silhouette against the CAD model gives heading and xy. A constrained ICP with an arm depth-bias term finishes the solve. Typical result: 5 mm table error. `MoveWatch` re-checks on every look; if nothing moved, start-up reuses the last solve (18 s instead of 50 s).
2. **Survey.** The wrist camera's pose comes from the measured joints, the CAD model and a 36-view hand-eye mount correction. The blocks themselves are found by:
   - an adaptive wood-colour threshold that follows auto-exposure;
   - a mask of the arm's own jaws, projected from CAD;
   - Canny and k-means splits of touching blocks;
   - a size filter that rejects anything not shaped like one flat block.

   Every detection is ray-cast onto the table plane, so the arm gets block poses in robot coordinates.
3. **Refine and grasp.** The arm hovers over the chosen block and looks again with the gripper turned 90°, so the block sits clear of the jaws. Then it descends top-down. Contact more than 6 mm above the expected height means the block is on its edge, and the arm pushes it over.
4. **Place and squeeze.** The arm sets the block on the top block as measured, not on a nominal tower spot. Then the open jaws span the top two layers and close. This mechanical alignment, across the block width and in yaw, is what makes the tower come out flush.

Lessons:
- **Block positions come from the wrist camera, not the Kinect.** The Kinect-to-robot transform drifted every time the camera was bumped. The Kinect's job is now self-calibration and a sanity check.
- **Measure, then place.** Placing on the measured top block absorbs the arm's centimetre-level errors.
- **Let mechanics finish the job.** The squeeze step beats any visual alignment the camera could do; the visual tower check has about 1 cm of noise.

### Run it

```bash
.venv/bin/python scripts/wristcam_server.py   # wrist cam on :8650; run it from Terminal.app (camera permission)
.venv/bin/python scripts/scripted_tower.py --survey-only   # self-calibrate + one survey, no grasping
.venv/bin/python scripts/scripted_tower.py --levels 4      # build; every run saves run.mp4 + snapshots under data/hw_eval/scripted_tower/
.venv/bin/python scripts/scripted_tower.py --start-level 3 --tower-at 18.6,8.3,-8   # continue an existing tower
LEVELS=4 scripts/run_scripted_tower.sh        # retries from level 0 on a failed tower
.venv/bin/python scripts/media/make_tower_hero.py --profile gif   # rebuild the clip above from the two runs
```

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

## Rig tools and safety

```bash
.venv/bin/python scripts/arm_ui.py            # web UI on :8642 (sliders, xyz IK, Kinect streams, record)
.venv/bin/python scripts/calib_gui.py         # camera setup on :8643 (live depth, workspace crop)
```

All real-arm motion goes through `stacking/hw.py`, which checks:
- box limits;
- an obstacle map;
- self-collision;
- contact and lag;
- servo load and temperature.

Ctrl-C holds the pose. The 12 V switch is the hard stop.

## Work in progress: a learned camera-only policy

The survey builder above is hand-written. The long-term goal is a policy, trained in a MuJoCo simulation of this rig, that builds the tower from images alone, with no block positions, and decides by itself when nothing pickable is left. It is not on par with the survey builder yet.

```mermaid
flowchart LR
  subgraph SIM["MuJoCo sim of the rig (stacking/)"]
    direction TB
    scene["scene.py + env.py<br/>SO-101, table, 0-5 blocks,<br/>prebuilt towers, unreachable blocks"]
    rand["Domain randomisation<br/>config/randomization_v3.yaml"]
    kin["Kinect ToF model<br/>sensor_model.py"]
    wr["Wrist camera<br/>wrist.py"]
    da["Depth Anything V2 (frozen)<br/>da_obs.py"]
    scene --> kin & wr
    rand --> scene
    wr --> da
    kin --> da
  end
  expert["Sim expert<br/>expert.py (privileged)"]
  dagger["DAgger trainer<br/>scripts/build_dagger.py"]
  student["Learned student<br/>temporal.py (no block positions)"]
  SIM -- "privileged state" --> expert
  SIM -- "camera obs + proprio" --> dagger
  expert -- "action labels" --> dagger
  dagger --> student
  student -- "drives rollouts" --> SIM
```

Where it stands (2026-12-07):
- **Simulation.** A supervised wrist block-locator phase, then PPO with no teacher, lifted one-block success from 0.19 to about 0.69. By tower height the rates are 0.75 / 0.65 / 0.60 / 0.57 / 0.40 for heights 0–4, and the policy stops correctly on an empty table 88 % of the time. That work, including the MuJoCo Warp GPU port, is on branch `claude/warp-gpu-port-2089c2` and is not merged yet. See `docs/LOCATOR_PPO.md` there.
- **Real arm.** First lift 1/22. Two problems block it. Monocular Depth Anything depth from the wrist camera makes grasps close about 2 cm too high. The policy also stops early with a false "table empty" when loose blocks lie next to the tower.
- **Next.** A stereo wrist camera, to replace monocular depth, before any more training work.

<p align="center">
  <img src="docs/media/student_sim_1block.gif" width="640" alt="Simulated SO-101: the camera-only student stacks one block, goes home and stops by itself"><br>
  <em>Simulation, learned student (2x speed): it sees no block positions, stacks one block and decides on its own that it is done.</em>
</p>

### Camera-only learned student (simulation)

The student gets **no block positions, no tower level and no task state**. It sees only:
- the Kinect depth crop;
- wrist-camera depth from Depth Anything;
- joint angles plus its previous action;
- what it knows about its own camera.

It has to see what is left to stack, and it decides by itself when to go home and stop. It learns by DAgger: the sim expert labels every state the student visits.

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

The aux heads train on sim-only labels and are thrown away at deployment, except the build head, which feeds the stop decision.

#### Results (DAgger student, main branch)

From-home evaluation: the student drives and nothing is injected. "Complete" means every pickable block ended up in the tower **and** the student stopped correctly. There are 12–16 episodes per cell, so each number is about ±12 %.

| Checkpoint | 0 blocks | 1 block | 2 blocks | Stacked / episode |
|---|---|---|---|---|
| 1.0M steps | 75 % | 0 % | 0 % | 0.02 |
| 1.3M | 75 % | 8 % | 0 % | 0.13 |
| 1.747M (aim head; `best_home_1p74M.pt`) | 81 % | 6 % | 6 % | 0.29 |
| 1.94M, wider descent gate, stop rule | 94 % | 25 % | 0 % | — |
| Curriculum run (vast) at 2.077M | — | 25 % | — | — |
| Scripted expert, same scenes | 100 % | 96 % | 98 % | — |

The sim expert's full numbers: 90–100 % complete on 0–2-block scenes, 84 % on 3 blocks, 65 % on 4 blocks, and 96 % correct stops.

The changes that moved the student's numbers, in order, were:
1. More gradient updates per step.
2. A done state with no joint-speed test.
3. Expert tolerances that a camera policy can actually meet.
4. A 3 s home hold before the stop.
5. The aim head.
6. A wider descent gate.

The main bottleneck is **millimetre placement from cameras**: the aim head's median error near a block is still about 10 mm. Two experiments were tried against this plateau: a **block-count curriculum** ([`scripts/diag/build_curriculum.py`](scripts/diag/build_curriculum.py)) and a **dedicated stop classifier** ([`scripts/stop_classifier.py`](scripts/stop_classifier.py)). Full log: [`docs/BUILD_STUDENT.md`](docs/BUILD_STUDENT.md), [`reports/overnight_2026-12-03.md`](reports/overnight_2026-12-03.md).

#### Sim commands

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

## Experiment 2: Pure-depth arbitrary-object pick & box-place (`picking/`)

Next to the wooden-blocks stacking experiment (`stacking/`), [`picking/`](picking/) explores **generalist, pure-depth pick-and-place** using a zip-tied **Orbbec Gemini 305** stereo wrist camera — **zero RGB, zero Kinect, and zero calibration board**.

- **What it does:** Runs a 3-pan straight-down High-Scan with 1-shot pure-depth table self-leveling to find arbitrary unknown objects (ornaments, brittle gingerbread *pierniki*, toys) and an unknown storage box, hovers over a target, and hands off to an **H100-trained pure-depth RL policy** (`DepthGraspPolicy`, `1.19M` params) for 10 Hz visual servoing + gentle STS3215 `Torque_Limit` grasping before carrying and releasing into the detected box.
- **Sim (`1× H100`, `mujoco_warp` 512 worlds):** `89.1%` held-out intact lift (`79.4%` brittle *pierniki* intact, `5.9%` breakage); `12/12` randomized box detection and `0/10` brittle *pierniki* broken in end-to-end unseen sweeps.
- **Real arm:** First zero-shot autonomous pick-and-box-place verified on an unseen toy train into an unknown `20 × 17 cm`, `7.7 cm`-rim box.

<p align="center">
  <img src="docs/media/picking/real_run_strip.png" width="640" alt="Real SO-101 pure-depth RL rollout grasping an unseen toy train"><br>
  <em>Real SO-101 + zip-tied Orbbec Gemini 305: live 96×96 pure-depth relief frames during a zero-shot gentle pick (33.6 mm steady gap, Torque_Limit = 223/1000) and box placement. Full write-up & commands: <a href="docs/ORBBEC_DEPTH_PICKING.md">docs/ORBBEC_DEPTH_PICKING.md</a>.</em>
</p>

```bash
# Terminal 1 (macOS): loopback Orbbec pure-depth server on :8651
sudo .venv/bin/python scripts/orbbec_depth_server.py

# Terminal 2: staged real-arm bring-up & live autonomous pick-and-place
.venv/bin/python scripts/real_depth_pick.py --stage check
.venv/bin/python scripts/real_depth_pick.py --stage run --ckpt runs/depth_grasp_v2/best.pt --max-picks 3
```

## Repo layout

| Path | What |
|---|---|
| `stacking/` | Experiment 1 (wooden blocks stacking): MuJoCo sim (`scene.py`, `env.py`, `vecenv*.py`, `sensor_model.py`, `wrist.py`, `da_obs.py`), expert (`expert.py`, `scripted.py`), policies (`temporal.py`, `ppo.py`), controller (`control.py`), hardware (`hw.py`, `kinect_selfcal.py`, `wrist_live.py`, `wrist_locate.py`), and `gpu/`. |
| `picking/` | Experiment 2 (pure-depth arbitrary-object pick & box-place with Orbbec Gemini 305): ornaments & brittle *pierniki* physics (`ornaments.py`, `fragile.py`, `scene.py`), Orbbec depth & pure-depth heightmap/box perception (`orbbec.py`, `perception.py`, `controller.py`), and H100 `mujoco_warp` depth-only RL (`rl/template.py`, `rl/gpu_ik.py`, `rl/depth_policy.py`, `rl/grasp_env.py`). |
| `scripts/` | Entry points for both experiments: stacking (`build_dagger.py`, `scripted_tower.py`, `arm_ui.py`, `wristcam_server.py`, …) and pure-depth picking (`orbbec_depth_server.py`, `real_depth_pick.py`, `train_depth_grasp.py`, `eval_full_pipeline.py`, `all_capabilities_showcase.py`, `ornaments_demo.py`). |
| `scripts/diag/` | Evals (`eval_build*.py`, `build_curriculum.py`, `hover_diag.py`), calibration helpers (`calib_rig.py`, `wristcam_*`, `wrist_handeye_*`), and one-off servo and debug experiments. |
| `scripts/remote/` | vast.ai launch scripts. They expect a logged-in `vastai` CLI and upload code only, never `.env`, `data/` or `runs/`. |
| `config/` | Versioned task and randomisation configs (`task_v*.yaml`, `randomization_v*.yaml`), rig extrinsics, workspace crop, servo sysid and hardware offsets. |
| `calibration/` | LeRobot arm calibration (follower and leader), plus wrist-camera intrinsics and mount correction. |
| `teachers/` | Small frozen teacher checkpoints used to initialise students. |
| `urdf/so101/` | SO-101 URDF and meshes. |
| `lerobot_camera_kinect2/` | Kinect v2 LeRobot camera plugin and its libfreenect2 binding. |
| `docs/` | Design notes and plans (`ORBBEC_DEPTH_PICKING.md`, `BUILD_STUDENT.md`, `HARDWARE_CONTRACT.md`, `SIM2REAL_REPORT.md`, `TASK_V3_PLAN.md`, …). |
| `reports/` | Eval JSONs (`reports/build/`), figures, calibration overlays, real-vs-sim comparisons. Videos stay out of git. |
| `runs/`, `data/` | **Not in git.** Checkpoints, training logs, recorded datasets and Kinect sessions. |

### Cleanup ideas (not done yet, on purpose)

These were left alone because training was running from this folder:
- Group the hardware entry points into `scripts/hw/` and the sim evals into `scripts/eval/`. Both are still imported by path from other scripts and from live runs.
- Move the old servo-debug scripts from `scripts/diag/` (`diag_*.py`, `debug_move*.py`, `dump_regs.py`) into `scripts/diag/servo_debug/`.
- Delete the local `*.bak_*` backups. They are already git-ignored.

## License

Not chosen yet. Until a license is added, all rights are reserved. The SO-101 URDF and meshes come from the [SO-ARM100 project](https://github.com/TheRobotStudio/SO-ARM100) under its own license.
