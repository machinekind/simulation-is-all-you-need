# MuJoCo Warp port: status

Goal: run the stacking env batched on an NVIDIA GPU (RTX 3090 or rented) with MuJoCo Warp 4.0.1,
keeping the validated CPU env (`stacking/env.py`) as the reference.

## Done (2026-11-25, verified on the Mac with Warp's CPU backend)
- `mujoco-warp==4.0.1` (+ `warp-lang 1.19.0`) installs; our compiled scene (mjSpec build, implicit-fast
  integrator, elliptic cone, impratio 10, mesh collisions) loads unchanged.
- **Physics parity**: replaying the scripted controller's per-substep controls, arm joints and blocks match
  the CPU sim exactly for 20 control steps and within 0.07 deg / 0.4 mm after 40 steps (grasp), i.e. float32 drift.
- **Depth parity**: the batched ray tracer reproduces our OpenGL depth exactly (max 0.2 mm, 0 % px > 5 mm)
  once `refit_bvh` is called before `render` and back-face culling is off (moving-jaw STL winding).
- Every randomized model field can be batched per world (`put_model(batch_sizes=...)`): geom size/rbound/
  aabb/friction/pos/quat/rgba, body mass/inertia/ipos, actuator gain/bias/forcerange, camera pos/quat/
  intrinsics. `geom_priority` is shared (constant anyway).
- `stacking/gpu/warp_batch.py`: batch with CPU-pool scene generation (reuses StackingEnv resets, so
  randomization semantics are identical), batched step, batched ROI depth. `scripts/gpu_parity.py` checks it.

## Open issue
- One of three randomized worlds differed on ~10 % of depth pixels. Per-world intrinsics are honoured by
  the renderer, so the suspect is per-episode moves of STATIC geoms (distractors, table tilt/height):
  `refit_bvh` likely refits only dynamic bodies. Fix: make distractors (and the table pose) mocap bodies,
  set per world via `d.mocap_pos/quat`, then re-run `scripts/gpu_parity.py`.

## Remaining milestones
1. Mocap distractors/table; parity 0 % on all worlds.
2. Batched controller: gripper-down DLS IK (torch, using `mjw.jac` on a kinematics copy), ramp + deadband
   per substep as a Warp kernel, gripper delay queue.
3. Batched rewards / placement state machine / collapse-disturbance logic in torch; per-step parity of
   rewards and observations against the CPU env on identical scenes.
4. Kinect corruption model + preprocessing in torch (same parameters as `sensor_model.py`/`preprocess.py`).
5. GPU rollout loop for `stacking/ppo.py` (no subprocess vec env); throughput benchmark on the 3090.
6. Drop the stack-level estimate from the actor's goal input (agreed; keep the estimator as a diagnostic).
7. Multi-view (user priority): K cameras per world on a shell around the workspace; action-consistency loss
   across views + robot-frame geometry prediction head (+ optional contrastive with hard negatives).
   Conventions that MUST match `HardwareRobot(viewpoint_agnostic=True)`: camera-pose part of `obs["cam"]`
   zeroed when hidden (train with random pose dropout); depth reference `z_ref` = median valid depth of
   the episode's first crop; crop = bounding square of the projected workspace corners, jittered.

## Sizing (measured)
- Depth policy: 0.93 M parameters (encoder 0.68 M), 3.7 MB fp32, ~43 MFLOP per observation.
- State diagnostic policy: 0.20 M parameters.
