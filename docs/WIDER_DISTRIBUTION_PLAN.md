# Plan: wider training distribution for stages 1-2 (draft for approval, 2026-11-29)

Real trials on 2026-11-29 showed three gaps: blocks land outside the trained area, the tables are busier than
the 2-block training scenes, and stage 1 picks blocks up by one end (`labels.jsonl` notes: "end-grasp again (block hanging
vertically)"), which breaks the handover to the stage-2 placer. The changes below fix all three in sim, keep the
wrist-camera degradation model on (`--wrist-camfx`), and stay inside the real-arm guards.

Nothing below is implemented yet. Nothing has been committed, and no cloud machine or real-arm run has been used.

## 0. What I measured before writing this

**IK reach** (gripper pointing down, tilt under 1°, both 180° grasp orientations, scratch script that
sweeps the same check as `sim_validate.py::check_reach` over a larger grid): at grasp height (z = 7 mm) every yaw
is reachable from x = 0.08 to 0.18 across the whole of |y| ≤ 0.24. The reach then narrows with radius and runs out at
about r = sqrt(x² + y²) ≈ 0.30 m. At y = 0 and x ≤ 0.08 the arm cannot reach, because the block sits against the base.

**Scripted grasp and lift in physics** (`ScriptedExpert` with the grasp phases on, sysid servos, binary grip, `rand=none`,
six block yaws from -60° to 90° at each point; the count is how many of the six yaws gave a successful lift):

| r \ bearing | 0° | 25° | 50° | 70° |
|---|---|---|---|---|
| 0.10 m | 2/6 | 2/6 | 5/6 | **0/6** |
| 0.12 m | 4/6 | 4/6 | 4/6 | **0/6** |
| 0.14 m | 3/6 | 4/6 | 4/6 | 3/6 |
| 0.24 m | 1/6 | 4/6 | 4/6 | 6/6 |
| 0.26 m | 4/6 | 4/6 | 6/6 | 2/6 |
| 0.28 m | 5/6 | 4/6 | 5/6 | **0/6** |
| *current region, 5 points* | 2/6 – 4/6 |  |  |  |

So the scripted expert grasps about 60 % of the time even inside today's region, which matches the 75 % table-start
rate in the stage-2 teacher notes. The extended area is about as graspable as the current one. The only dead zones
are near the base at the side (bearing about 70°, r ≤ 0.12) and the far corners (r ≥ 0.28 at the side). The box-plus-ring
region below leaves out all three.

## 1. Larger working area

`config/task_v1.yaml` is frozen by its own rule ("change only by bumping `version`"). So this goes into a new
**`config/task_v2.yaml`** and a new `--task task_v2` flag in train.py, dagger.py and hw_eval.py. Old
checkpoints keep task_v1 through their saved `config.json`.

```yaml
version: task_v2
workspace:
  pick_region:  {x: [0.07, 0.28], y: [-0.20, 0.20], r: [0.11, 0.28]}   # was x [0.12, 0.25], |y| <= 0.15, no r
  stack_region: (unchanged: centre [0.185, 0.0])
  bounds:                         # commanded TCP box
    x: [0.06, 0.30]               # was [0.11, 0.27]
    y: [-0.22, 0.22]              # was +-0.17
    z: [0.003, 0.10]              # unchanged
```

- `env._sample_free_poses` (`stacking/env.py:703`) also rejects samples with `hypot(x, y)` outside `r`.
- The non-reverse in-hand start (`env.py:871`, hard-coded x 0.15-0.22, |y| ≤ 0.1) is drawn from the same pick region instead.
- **Kinect crop:** `camera_nominal.yaml::roi.workspace_box_m` sets the crop in sim (wide-view mode, `env.py:576`) and on
  hardware (`camera.py:85`). It has to grow to x [0.06, 0.30], y ±0.22. The cost is resolution: the crop side grows
  about 30 %, so one 96 px policy pixel goes from about 3.5 mm to about 4.6 mm. This is acceptable because the
  final alignment comes from the wrist camera. To keep old checkpoints valid, the box moves into the task file
  (`workspace.crop_box_m`), and `HardwareRobot` reads it from the checkpoint's task, not from `camera_nominal.yaml`.
- **Real-arm guards stay as they are.** `config/hw_workspace.yaml` (y [-0.08, 0.14], from the wall scrape) is
  intersected with the task bounds in `hw.py:202-213`, so the real controller still clips at -8 cm. A bigger sim box
  cannot loosen it. One consequence: **real trials must place blocks only where x ≤ 0.28 and -0.07 ≤ y ≤ 0.13**
  until the obstacle map replaces the interim wall limit. I'll add a pre-trial warning to hw_eval: when the
  Kinect-localised block lies outside the rig box, it prints "outside rig box". I won't put the asymmetric rig box
  into training, because then policies would only work on this desk.
- The base keep-out does not need extra code. Near-base poses are covered by the arm/base contact groups
  (`scene.py:210`), and the r ≥ 0.11 limit removes the ones that can't be grasped.
- Check: rerun `scripts/sim_validate.py` with the grid in `check_reach` driven by the task file, not hard-coded at
  `sim_validate.py:77`. Pass when 95 % or more of the new region is reachable at z = 12 mm.

## 2. More blocks (loose blocks in stages 1-2)

Today stages 1-3 always have `n_total = 2` (the base plus one free block, `env.py:767`). The other four blocks are
parked off the table.

- New randomisation key in `randomization_v1.yaml` → `rand_v2`: `scene.loose_blocks: {dist: categorical, values: [0, 1, 2, 3, 4], probs: [0.2, 0.2, 0.2, 0.2, 0.2]}`.
  Evaluation mode draws from the same distribution. hw_eval logs the real number of blocks.
- Loose blocks are real candidates. They go into `free_idx`, so the policy may pick **any** free block (stage 1:
  lift any one; stage 2: place any one on the base). The goal target stays `n_total` (tower height). That keeps the
  goal vector and success unchanged: stage 2 succeeds when one block sits aligned on the base. It also matches the
  real task, where any block will do.
- New `self.n_active = n_total + n_loose` replaces `n_total` wherever the code means "blocks on the table":
  `_priv` active mask (`env.py:1294`), wrist label candidates (`env.py:522`), and `_n_prebuilt` (`env.py:1160`, which
  becomes `len(prebuilt)`).
- **Right support:** loose blocks are placed with the same 4.5 cm footprint keep-out from the tower
  (`stack_keepout_m`). A block set down on a loose block earns nothing, because placements count only on
  `_support_top()`. That already teaches "the support is the block in the stack region, not any block". With probability
  0.3, one loose block is put 4.5-7 cm from the base as a nearby lure.
- Priv observation size (`12 * nb + 12`) and the actor inputs stay the same, so the existing checkpoints load.
- Expert (`expert.py`): it already picks the nearest candidate. Carry height is 2-3 cm over the support top
  (13 mm), which clears loose blocks lying flat (top at 13 mm). No change.

## 3. Centred, flat grasps in stage 1

This uses the stage-2 placer's own training distribution as the target: in-hand offset ±12 mm along the long axis,
yaw ±8°, flat (`randomization_v1.yaml::in_hand_offset_m`).

For a held block, compute `s` = block centre minus `grasp_site`, projected on the block's long axis (in-hand offset),
and `tilt` from `_block_state`. The grasp quality is

```
q = clip(1 - (|s| - 0.008) / 0.012, 0, 1) * clip(1 - (tilt - 5°) / 15°, 0, 1)
```

So q = 1 when the block is within 8 mm of centre and tilted under 5°. q = 0 at 20 mm off centre or 20° of tilt.

- **Shaping** (stays a potential, so it can't be farmed). In stage 1 (`env.py:1001-1006`), `phi_held = q * (1 + lift_frac)`,
  where today it is `1 + lift_frac`. In stage 2 (`env.py:1032`), `+1.0 * is_held` becomes `+1.0 * is_held * q`. Regrasping
  from an end grasp to a centred one now pays.
- **Success gate** (stage 1, `env.py:1109-1124`). The 5-step lift counter counts only while `|s| ≤ 10 mm` and
  `tilt ≤ 8°`. An end grasp can no longer collect the +10 success reward.
- **Termination.** A block held more than 2 cm up with tilt above 30° (hanging vertically) ends the episode with -2,
  the same size as a drop. This also stops wasting samples on hopeless rollouts.
- The lift milestone (+1, `env.py:1082`) is also gated on q > 0.5.
- **Placer side of the handover.** Widen `in_hand_offset_m` to ±18 mm and add `in_hand_tilt_deg: uniform [0, 10]`,
  a rotation about the pad axis in `_start_in_hand`. A slightly imperfect real grasp is then still in distribution for
  stage 2.
- Each term gets its own entry in `stats.reward` (`grasp_quality`, `hang_term`), so the logs show it working.

## 4. Training plan and cost

`--wrist-camfx` stays on for every depth student.

| # | Run | Where | Cost (from past runs) |
|---|---|---|---|
| A | Stage-2 state teacher: `dagger.py --init runs/init/teacher_s2_dagger6.pt --task task_v2 --calib-dz 0.004`, about 60 iterations | local CPU | dagger6 took 60 iterations / 0.48M labels. With up to 6 blocks per scene, physics is about 1.3× slower: **about 1-2 h** |
| B | Stage-1 state teacher (none exists yet): same DAgger, stage 1, expert with grasp phases. The expert grasps at the block centre by design, so its labels are centred grasps. The expert's held-block lift goal for stage 1 is 5 cm, above the 4 cm success height (today it carries at 2-3 cm) | local CPU | **about 1 h** |
| C | Stage-1 depth student: fine-tune `vast_da10` (8M) with `--teacher` B, `--pg-coef` 0.3 so the new reward terms also act | vast GPU | 2-3M steps. With camfx on, `vast_s2camfx` ran at 72-74 sps with 36 envs, so **about 8-11 h** |
| D | Stage-2 depth student: fine-tune `vast_s2camfx` best with `--teacher` A (pure distillation as now) | vast GPU | 2-3M steps, **about 8-11 h** |

The GPU total is about 16-22 h. `vast_train.sh` filters offers at $0.35/h or less, so that is at most **about $6-8**.
C and D don't fit together on one 24 GB GPU (memory note: two r18s+wrist runs don't fit), so they need two boxes
in parallel or one after the other. camfx makes training about 3× slower than `vast_s2student` (220 sps). Before
renting, I'd profile `WristCameraModel` on one env (`scripts/diag/profile_step.py`). If its CPU blur/JPEG is the
bottleneck, a cheaper version could roughly halve the GPU bill.

A and B gate C and D. Before anything is rented, each teacher has to reach at least its current sim success on task_v1 with
the new region and loose blocks: stage 2 table starts ≥ 70 % aligned, stage 1 lift ≥ 85 % with centred grasps
at least 90 % of the time.

## 5. Sim-to-real checks (offline, then on the arm with your OK)

1. **`scripts/diag/real_close_check.py <new stage-2 ckpt>`.** The new student must still close and descend on the
   recorded good-light frames (3/3) and should not get worse in lamp light. This catches regressions from the larger crop and
   the busier scenes before any arm time.
2. **`scripts/diag/replay_trial.py <trial> --ckpt <new ckpt>`** on the 2026-11-29 chain trials in
   `data/hw_eval/pilot/chain/` (end grasp, then drop), using the input ablations already in the tool. On those real
   inputs, after the handover the new stage-2 should keep the gripper closed and not release within 11 steps.
   The stage-1 replay should show the approach moving toward the block centre instead of the end.
3. **New small check, same style:** `real_close_check.py` gets a `--stage1` case list taken from the real lift trials
   in `pick_replace/`. It asserts that the policy closes only when the recorded `diag_wrist_block_m` puts the block
   centre within 10 mm of the jaws.
4. **Real arm (only after you OK it).** `hw_eval.py chain` and `one_on_base` with 3-4 extra blocks on the desk,
   staying inside x ≤ 0.28, -0.07 ≤ y ≤ 0.13 (rig box). Outcome labels as now, plus a note on grasp position (centre
   or end). Check wall clearances first (wrist cam keep-out).

## 6. Order of work after approval

1. task_v2 / rand_v2 configs, `--task` plumbing, crop box carried in the checkpoint task, sim_validate reach over the new region.
2. Loose blocks plus the `n_active` refactor. Smoke test: stage 1 and 2 resets with 0-4 loose blocks, priv shape unchanged,
   `dagger6` still loads and runs.
3. Grasp-quality shaping, success gate, hang termination, in-hand tilt starts. Unit check: lift a block held 25 mm off centre in sim and
   confirm no success and q ≈ 0.
4. Local DAgger runs A and B, then report the numbers and ask before renting for C and D.

## Open questions for you

- OK to fork `task_v1` into `task_v2`, rather than editing the frozen file in place?
- Is the r ≤ 0.28 / |y| ≤ 0.20 sim region enough, given that the real rig is limited to y ≥ -0.08 until the obstacle map is calibrated?
- Budget for C+D, about $6-8 at ≤ $0.35/h, or should I profile camfx first to cut that?

---

## 7. Implementation status (2026-11-29, overnight, local CPU only)

Approved overnight ("both, go"). Constraints: no cloud rental, arm unplugged, `stacking/hw.py` and `scripts/hw_eval.py`
untouched (the collision session owns them). Nothing committed. Backups of the edited files: `*.bak_widen`.

**Done**
- `config/task_v2.yaml`: pick region x [0.07, 0.28], |y| ≤ 0.20, r [0.11, 0.28]; TCP box x [0.06, 0.30], |y| ≤ 0.22;
  `crop_box_m`; `in_hand_from_pick_region`; `reward:` grasp-quality block. `config/randomization_v2.yaml`: `loose_blocks`
  0-4, `lure_block_prob` 0.3 / `lure_gap_m` 4.5-7 cm, `in_hand_offset_m` ±18 mm, `in_hand_tilt_deg` 0-10°. task_v1 and
  randomization_v1 are unchanged, and the env behaves exactly as before on them. Checked: a 25 mm end grasp still counts
  as a v1 lift success, and dagger6 scores the same on v1.
- `stacking/env.py`:
  - ring check and lure sampling in `_sample_free_poses`, with a packing fallback;
  - `n_loose` / `n_active` / `n_pre`;
  - the crop box is read from the task;
  - the in-hand start region and tilt;
  - `_grasp_quality` used in stage-1/2 shaping, the lift milestone gate, the stage-1 success gate and the hang
    termination (−2, `stats.hangs`);
  - priv row order under rand_v2: nearest candidate, then the stack, then the other candidates, so the support keeps
    row 1.
- `stacking/expert.py`: stage-1 lift target 5.5 cm. Missed-grasp rule: closed, stalled, no grasp → open and back off.
  This gave +3 points; the remaining misses are listed under open items.
- `scripts/dagger.py` gets `--stage/--task/--rand-cfg`, and `scripts/train.py` gets `--task/--rand-cfg`. The
  config.json snapshot follows those flags.
- `scripts/sim_validate.py --task`: the reach grid follows the task region. **task_v2: 100 % reachable at z = 12 mm for
  every block yaw (PASS).**
- New `scripts/diag/widen_norm.py`. dagger6 had a ~0 normaliser std for priv rows 2-5, which were never active, and that
  gave a DAgger loss of 9089 at iteration 1. The script re-estimates those 34 dims and zeroes their first-layer weights.
  Output: `runs/init/teacher_s2_dagger6_v2norm.pt`.
- New `scripts/diag/eval_teacher_v2.py`: deterministic teacher evaluation with grasp offset and tilt at the 3 cm lift.

**Teachers (DAgger, local CPU, about 50 min total)**

| table starts, task_v2 + rand_v2, 100 episodes | success | grasped | lifted block within 10 mm of centre | hang | 4 loose blocks |
|---|---|---|---|---|---|
| expert (scripted), stage 1 / stage 2 | 0.65 / 0.65 | — | — | 0 | 0.67 (stage 2) |
| dagger6 (old), stage 2 | 0.12 | 0.29 | 1.00 | 0 | 0.00 |
| **`runs/teacher_s2_v2c/latest.pt`**, stage 2 | **0.49** | 0.59 | 1.00 | 0 | 0.11 |
| same, with in-hand starts | 0.52 | 0.63 | 0.93 | 0 | 0.21 |
| same, on task_v1 (regression check) | 0.55 (dagger6: 0.53) | 0.63 | 1.00 | 0 | — |
| dagger6, stage 1 | 0.00 | 0.17 | — | 0 | — |
| **`runs/teacher_s1_v2b/latest.pt`**, stage 1 | **0.51** | 0.51 | **1.00** (median 0.8 mm, tilt 3.4°) | 0 | 0.47 |

JSON files are in `reports/widen/`. Neither teacher reaches the gate I set in §4 (stage 2 ≥ 0.70, stage 1 ≥ 0.85). In
both, the limit is grasping, and the expert itself misses ~30-35 % of table grasps on v1 as well as v2. Every block the
stage-1 teacher lifts is centred and flat, which is the property the handover needs.

**Open items, in order**
1. **Scripted-expert grasp misses (~30 % on v1 too).** The jaws close 2-6 mm above the block centre, one pad lands on
   the block edge, and the expert cycles closing and reopening. Gripper tilt (1-8°) and TCP / jaw-centre offset (0)
   are ruled out. The teachers can't beat this ceiling, so it needs fixing before more DAgger.
2. **Stage 2 with 4 loose blocks (11 %, expert 67 %):** run more DAgger with `n_loose` weighted toward 3-4.
3. **Hardware crop box:** `HardwareRobot` (camera.py:85 via hw.py) still crops with camera_nominal. A task_v2 depth
   student needs hw to use the checkpoint task's `crop_box_m`. It also needs the pre-trial "block outside rig box"
   warning in hw_eval. Both files belong to the collision session.
4. **Depth students C/D (cloud)** have not started. The teachers above aren't at the gate yet, and the vast credit is
   reserved.
