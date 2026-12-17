# Experiment 2: Pure-Depth Arbitrary-Object Clutter Pick & Box-Place (`picking/`)

**Zero-RGB, zero-Kinect-for-policy, zero-checkerboard multi-object tabletop cleanup on a real SO-101 with a zip-tied ("trytytka") Orbbec Gemini 305 wrist depth camera.**

The arm sweeps high above the table with raw metric depth, detects both an unknown storage box and up to **10 cluttered unseen tabletop objects** using local antipodal parallel-wall + CoM synthesis, hovers over the top candidate, hands off to a **closed-loop pure-depth RL policy** (`1.34M` params, 10 Hz) for visual servoing and grasping, carries with low-tilt box-wall clearance, and packs items into the lowest open pocket inside the box.

<p align="center">
  <img src="media/picking/real_run_strip.png" width="760" alt="Real SO-101 live 96x96 pure-depth rollout picking an unseen little train"><br>
  <em>Real SO-101 + zip-tied Orbbec Gemini 305 (zero-shot on an unseen little train): live 96×96 pure-depth relief frames every 0.3 s. The policy centers horizontally, descends, locks a steady grasp, lifts intact, and drops it into the detected 20×17 cm box.</em>
</p>

## Architecture (Hybrid High-Scan + Pure-Depth RL)

```mermaid
flowchart LR
  hs["1. Fast 3-Pan High-Scan (z ≈ 24 cm, ~4–5 s)<br/>nearest-first ±24° sweep + table self-leveling<br/>per-cell mean heightmap"] --> det["2. Antipodal Pure-Depth Perception<br/>box cavity + parallel-wall & CoM grasp scoring<br/>(8–38 mm rims, handles, tabs, bodies)"]
  det --> hov["3. Smooth Hover (z = 8.8 cm)<br/>focal-matched 55° crop → 96×96"]
  hov --> rl["4. Learned Depth RL Policy (10 Hz)<br/>3-ch pure depth + 24-D proprio<br/>6-D gripper-frame Δxyz, Δyaw, grip, Torque_Limit"]
  rl -- "stall-verified lift (5 ticks)" --> place["5. Low-Tilt High-Arc Carry & Box Packing<br/>20° max tilt, z ≈ 15.5 cm wall clearance,<br/>lowest-pocket drop"]
  rl -- "missed grasp" --> hs
```

### Key Sim-to-Real Engineering (`v3` Clutter & Slippery-PLA Calibration)
- **Zero-overlap scanned + procedural asset pool (`picking/rl/assets_v3.py`, `picking/rl/template_v3.py`):**
  - 31 curated household 3D scans from Google Scanned Objects (strictly zero-overlap with evaluation toys) with V-HACD convex collision hulls, volume-proportional hull masses, and low/flat scaling down to `9–15 mm`, plus 4 multi-part procedural non-convex slots (`hollow_frame`, `tabbed_plate`, `u_channel`, `l_bracket`, `t_bar`, `stepped_block`, `rolling_bar`, `compact_prism`, `flat_bar`, `flat_step_disc`).
  - Spawned in dense **4–10 item cluttered scenes** alongside randomized rectangular/octagonal storage boxes and wide zip-tie mount randomization (`±22 mm`, `±9°`, `±3.5°` FOV, `±3.5 cm` hover error).
- **Honest stiff-PLA contact physics (eliminating MuJoCo "Velcro" friction):**
  - MuJoCo combines geom friction via `max(g1, g2)`, so high pad friction silently masked slip. Both jaw pads and objects now use realistic PLA-on-plastic friction **`μ = 0.22–0.40`** (`torsional = 0.0012–0.0035`, `impratio = 3`), smooth laminate tabletop friction **`0.16–0.34`**, and **2-tier tapered jaw collision pads** matching the narrower tips of real SO-101 jaws.
- **Antipodal parallel-wall + CoM grasping (`picking/perception.py`, `picking/rl/assets_v3.py`):**
  - 5-slice profile check along the finger pad length measures bilateral face coverage, wedge taper `|dw/dv|`, and face skew, rejecting slippery tapered corners/wedges in favor of parallel opposing walls balanced near the local CoM.
- **Exact sim-to-real depth parity (`picking/rl/grasp_env.py`, `scripts/real_depth_pick.py`):**
  - Both sim and real compute the `d_bg75` local relief channel over **valid pixels only** (`[metric_depth / 0.45, (d_bg75 - d) / 0.05, valid_mask]`), and sim renders directional **active-stereo IR baseline occlusion shadows** (`16–32 mm` baseline, matching the real Gemini 305 jaw shadow) plus sparse white-table speckles.
- **Non-hackable bilateral-contact reward & matched real control (`picking/rl/grasp_env_v3.py`, `scripts/real_depth_pick.py`):**
  - Sim rewards require genuine **bilateral pad contact** over a 10-substep window + **5-tick (0.5 s)** sustained lift, one-time bilateral pinch bonus, and empty-closed stall penalty.
  - Real hardware shares identical rate limits (`[8,8,8,8,14]°/step`, `±15°` yaw lead, `11.5 mm` z-floor), startup **auto-tared empty-jaw baseline + physical servo-stall confirm**, low-tilt high-arc carry (`[-25°, -5°, +98°]`, `z ≈ 15.5 cm`, `20°` tilt), and optional Kinect v2 third-person RGB recording (strictly for human evaluation, zero policy input).

<p align="center">
  <img src="media/picking/gso_v3_pool_sheet.png" width="760" alt="Zero-overlap 31-asset GSO household pool with antipodal grasps"><br>
  <em>Zero-overlap 31-asset GSO household training/eval pool with antipodal parallel-wall grasp affordances (8–35 mm non-V-wedge range).</em>
</p>

<p align="center">
  <img src="media/picking/clutter10_before_after_v3.png" width="760" alt="Cluttered 8-10 item simulation evaluation under realistic slippery PLA physics"><br>
  <em>Cluttered 8–10 item unseen simulation evaluation under slippery PLA friction (μ = 0.22–0.40) and 24 mm active-stereo depth shadows.</em>
</p>

## Run It

### Real SO-101 + Orbbec Gemini 305 (macOS)
```bash
# Terminal 1: stream pure metric depth over loopback HTTP :8651 (needs sudo on macOS for libusb UVC access)
sudo .venv/bin/python scripts/orbbec_depth_server.py

# Terminal 2: staged hardware-safe bring-up & live multi-object cleanup (non-root)
.venv/bin/python scripts/real_depth_pick.py --stage check      # read-only arm + Orbbec check
.venv/bin/python scripts/real_depth_pick.py --stage highscan   # fast 3-pan pure-depth scan + HUD
.venv/bin/python scripts/real_depth_pick.py --stage hover      # scan + hover + dry RL check
.venv/bin/python scripts/real_depth_pick.py --stage run --ckpt runs/depth_grasp_v3/best.pt --max-picks 12
```
*(Add `--brittle` to cap gripper torque gently at `220/1000` for fragile gingerbread cookies / pierniki.)*

### Simulation Asset Build, Training & Evaluation
```bash
# 1. Build zero-overlap GSO v3 asset pool (requires data/gso_repo/models)
.venv/bin/python -m picking.rl.assets_v3 --build --sheet reports/gso_v3_pool_sheet.png

# 2. Train on GPU (MuJoCo Warp, 512 parallel depth-only cluttered worlds)
python scripts/train_depth_grasp.py --env v3 --backend warp --envs 512 --eval-envs 64 \
    --dagger-iters 40 --beta-min 0.55 --ppo-iters 260 --aux-ppo 0.0 --run-dir runs/depth_grasp_v3

# 3. Local Apple Silicon / multi-core CPU+MPS PPO fine-tune
.venv/bin/python scripts/train_depth_grasp.py --env v3 --backend cpu --device mps \
    --envs 64 --eval-envs 64 --workers 16 --rollout-steps 64 --mb-envs 32 \
    --dagger-iters 0 --ppo-iters 260 --aux-ppo 0.0 \
    --init-from runs/depth_grasp_v3/best.pt --run-dir runs/depth_grasp_v3_ft --no-compile --no-bf16

# 4. End-to-end 8–10 item cluttered sim evaluation
.venv/bin/python scripts/eval_clutter10_sim.py --ckpt runs/depth_grasp_v3/best.pt --episodes 3
```
