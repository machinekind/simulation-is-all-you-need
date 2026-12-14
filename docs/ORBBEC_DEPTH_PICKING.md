# Experiment 2: Pure-Depth Arbitrary-Object Pick & Box-Place (`picking/`)

**Zero-RGB, zero-Kinect, zero-checkerboard pick-and-place on a real SO-101 with a zip-tied ("trytytka") Orbbec Gemini 305 wrist depth camera.**

The arm lifts high to scan the table with raw metric depth, finds both arbitrary unseen objects (Christmas ornaments, brittle gingerbread cookies / *pierniki*, procedural toys) and an unknown storage box, hovers over a target, hands off to an **H100-trained closed-loop pure-depth RL policy** (`1.19M` params) for 10 Hz visual servoing + gentle torque-limited grasping, and places intact items inside the detected box.

<p align="center">
  <img src="media/picking/real_run_strip.png" width="760" alt="Real SO-101 live 96x96 pure-depth rollout picking an unseen little train with gentle STS3215 torque limiting"><br>
  <em>Real SO-101 + zip-tied Orbbec Gemini 305 (zero-shot on an unseen little train): live 96×96 pure-depth relief frames every 0.3 s. The policy centers horizontally (t=00→15), drops to 1.2 cm, drops STS3215 RAM Torque_Limit to 223/1000, locks a steady 33.6 mm grasp (t=18→42), lifts intact, and drops it into the detected 20×17 cm box.</em>
</p>

## Architecture (Hybrid High-Scan + Pure-Depth RL)

```mermaid
flowchart LR
  hs["1. 3-Pan High-Scan (z ≈ 24 cm)<br/>1-shot pure-depth table self-leveling<br/>per-cell mean heightmap"] --> det["2. Pure-Depth Perception<br/>box cavity (hollow loop + parallel walls)<br/>+ target hover centroids"]
  det --> hov["3. Smooth Hover (z = 8.8 cm)<br/>focal-matched 55° crop → 96×96"]
  hov --> rl["4. Learned Depth RL Policy (10 Hz)<br/>3-ch pure depth + 24-D proprio<br/>6-D gripper-frame Δxyz, Δyaw, grip, Torque_Limit"]
  rl -- "intact lift (gap ≥ 10.5 mm)" --> place["5. Gentle Box Carry & Release<br/>dynamic rim clearance, constant low Torque_Limit"]
  rl -- "missed grasp" --> hs
```

### Why pure depth only?
- **Lighting & texture invariance:** No RGB features at all — works across shiny baubles, dark wood, white tables, and arbitrary textures without Depth Anything or color tuning.
- **3-channel input (`96×96`):** `[metric_depth / 0.45, (d_bg75 - d) / 0.05, valid_mask]`. The 5 cm local relief channel makes flat 10 mm *pierniki* pop cleanly against the table regardless of hover height.
- **Gripper-frame Cartesian actions (6-D at 10 Hz):** `[du, dv, dz, dyaw, grip_rad, STS3215_torque_limit]`, making the policy pan- and yaw-invariant.
- **Asymmetric training on 1× H100 (`mujoco_warp`):**
  - 512 parallel GPU environments (`render_rgb=False, render_depth=True`, CUDA-Graph 20-substep physics, `1,400–1,690 sps`).
  - Brittle *pierniki* modeled as two weld-joined halves with a calibrated `2.15 N` fracture threshold and negative fracture reward; universal gentle `0.082 N·m` teacher + PPO refinement.
  - Randomized festive ornaments, brittle *pierniki*, procedural multi-part unseen shapes, randomized rectangular & octagonal storage boxes, and zip-tie camera mount randomization (`±12 mm`, `±5°`, `±3°` FOV).

## Results

### Simulation (H100 `v2` checkpoint, `4.59M` steps / `53 min` on 1× H100)
- **Held-out single-object grasp + gentle lift (`128` unseen envs):** `89.1%` intact lift, `79.4%` brittle *pierniki* lifted intact, `5.9%` breakage (`2/34`), `2.24 s` mean grasp time.
- **Full end-to-end High-Scan → RL Grasp → Box-Place (`12` unseen festive scenes, uncalibrated zip-tie error up to `11.7 mm / 4.9°`, `1.0 s` post-release settle):**
  - Randomized box detected: **`12 / 12` (`100%`)**
  - Brittle *pierniki* broken: **`0 / 10` (`0.0%`)**
  - Objects placed intact in box: **`20 / 29` (`69.0%`)**, including 6 consecutive `100%` table clears.

<p align="center">
  <img src="media/picking/depth_hybrid_montage.png" width="760" alt="Simulation hybrid pure-depth pipeline on randomized objects and rectangular/octagonal boxes"><br>
  <em>Simulation evaluation across unseen shapes and randomized rectangular/octagonal boxes (pure depth inset top-right, High-Scan heightmap HUD bottom-right).</em>
</p>

### Real SO-101 + Zip-Tied Orbbec Gemini 305 (First Bring-Up)
- **Zero-shot autonomous pick & box-place** on an unseen toy train (`33.6 mm` steady grasp, `Torque_Limit = 223/1000`) placed cleanly into an unknown `20.0 × 16.8 cm`, `7.7 cm`-rim box detected purely from depth.
- **Real-world sim-to-real lessons incorporated into `scripts/real_depth_pick.py` & `picking/perception.py`:**
  - **Table self-leveling:** 1-shot RANSAC table fit at `pan = 0°` automatically corrects the `~7.5°` zip-tie mount tilt for High-Scan.
  - **Per-cell mean heightmap + parallel-wall box fusion:** Eliminates `+2 cm` active-stereo speckle bias and keeps the box centered even when front/back walls are clipped or shadowed.
  - **Jaw-aligned `55°` crop (`--crop-dx -28 --crop-dy 47`):** Shifts the `387×387` square crop inside the Orbbec's native `640×480` (`81.4° × 65.7°`) frame so the real fixed jaw snaps onto sim's exact pixel coordinates ([`jaw_crop_align.png`](media/picking/jaw_crop_align.png)).
  - **Fast gentle jaw closing + center-before-descend gating:** Gripper `Goal_Velocity = 1200` (while keeping `Torque_Limit = 220` gentle) and slowing `dz` while XY is still centering prevent gravity-assisted descent from outrunning horizontal servo lag.

<p align="center">
  <img src="media/picking/real_highscan_hud.png" width="370" alt="Real High-Scan pure-depth heightmap HUD">
  <img src="media/picking/jaw_crop_align.png" width="370" alt="Real jaw crop alignment vs sim TCP"><br>
  <em>Left: real High-Scan pure-depth HUD (dead-flat table, detected 20×17 cm box cavity, isolated target). Right: shifting the 55° crop inside 640×480 aligns the real fixed jaw inner face directly onto sim's cyan/green pad & TCP markers.</em>
</p>

## Run It

### Real SO-101 + Orbbec Gemini 305 (macOS)
```bash
# Terminal 1: stream pure metric depth over loopback HTTP :8651 (needs sudo on macOS for libusb UVC access)
sudo .venv/bin/python scripts/orbbec_depth_server.py

# Terminal 2: staged hardware-safe bring-up & live run (non-root)
.venv/bin/python scripts/real_depth_pick.py --stage check      # read-only arm + Orbbec check
.venv/bin/python scripts/real_depth_pick.py --stage highscan   # 3-pan pure-depth scan + HUD only
.venv/bin/python scripts/real_depth_pick.py --stage hover      # scan + hover + dry RL check
.venv/bin/python scripts/real_depth_pick.py --stage run --ckpt runs/depth_grasp_v2/best.pt --max-picks 3
```

### Simulation Training & Evaluation
```bash
# Train on 1x H100 (MuJoCo Warp, 512 parallel depth-only worlds)
python scripts/train_depth_grasp.py --backend warp --envs 512 --eval-envs 64 \
    --dagger-iters 45 --ppo-iters 220 --run-dir runs/depth_grasp_v2

# Local CPU smoke test
.venv/bin/python scripts/train_depth_grasp.py --backend cpu --envs 2 --eval-envs 2 \
    --dagger-iters 1 --ppo-iters 1 --rollout-steps 8 --mb-envs 2 --no-compile

# End-to-end unseen randomized sim evaluation
.venv/bin/python scripts/eval_full_pipeline.py --ckpt runs/depth_grasp_v2/best.pt --scenes 12
```

## Next Steps (`v3` Generalist Upgrade)
1. **Scanned 3D object datasets:** Add filtered **Google Scanned Objects (GSO)** + **YCB** meshes (CoACD collision + exact depth visual meshes) alongside procedural shapes and brittle *pierniki* so the depth encoder generalizes to arbitrary complex household geometries.
2. **Wider mount & dynamics randomization:** Train with `±10°` tilt, `±25 mm` mount translation, `±3.5 cm` hover offset, low-friction rolling ornaments, and STS3215 jaw/XY lag to eliminate any per-mount crop offset and handle rolling/swaying baubles cleanly.
