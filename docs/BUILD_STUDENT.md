# Build student: stack every pickable block from camera input, then stop by itself (2026-12-02/03)

Goal (user, 2026-12-02): a learned policy that stacks blocks into a tower from camera input only (Kinect depth crop,
wrist camera via Depth Anything, joint / action history), keeps going while pickable blocks remain, and goes home and
holds when none are left. No block positions or task state at run time; only the sim expert sees privileged state.

## What was built (sim, nothing committed; backups `*.bak_build`, `expert.py.bak_tight`, `expert.py.bak_iso`)
- **Env stage 6** (`stacking/env.py`): build scenes from `config/randomization_v3.yaml` `build:` -- tower 0-4
  prebuilt, 0-5 pickable blocks (piles 25 %), 0-3 never-pickable (beyond reach, outside the rig TCP area, standing on
  edge, overhanging the table edge). Pickable = graspable (flat, in reach + area, uncovered, jaw strips free).
  **Done state** (`config/task_v3.yaml` `build:`): TCP within 2.5 cm of home (0.16, 0.10, 0.07), jaws open, nothing
  held, for 30 steps (3 s) -> episode ends, +10 if nothing pickable is left (or tower 6), -5 otherwise. The student's
  goal vector is constant (no level / count). Sim-only aux labels: `build_label`, `aim_label`. Other stages unchanged.
- **Expert** (`stacking/expert.py`, Markov): picks the nearest graspable block, stacks it, goes home and holds when
  none is left; stays above the tower while near it; stage-6-only tolerances a camera policy can meet (first block on
  the empty spot within 8 mm; grasp centring weighs the error along the block's length 1/2.5).
- **Student** (`stacking/temporal.py`): per-step token (Kinect + wrist encoders from `runs/vast_s2v3`, proprio incl.
  previous action, camera info) -> causal dilated temporal conv over 31 steps (3.1 s) -> action. Aux heads: geometry,
  build state, aim (gripper-frame offset to the expert's goal). `TokenBuffer` runs it step by step (sim and robot).
- **Trainer** `scripts/build_dagger.py` (DAgger on the expert's labels, per-env ring buffer, windows padded exactly as
  at run time -- checked to 3e-6). Evals: `scripts/diag/eval_build.py` (expert), `scripts/diag/eval_build_student.py`.

## Expert (reports/build/expert_final_*.json, expert_aniso.json)
From an empty spot, 50 episodes per count: complete 100 / 96 / 98 / 84 / 65 % for 0 / 1 / 2 / 3 / 4 blocks, correct
stop 96 %, no premature stops, every placement aligned. Random prebuilt towers: 87 % complete, 93 % correct stops.
With the final (looser) tolerances: 92 % complete on 1-3 blocks.

## Student (Mac only, runs/mac_build_s0, ~38 steps/s; vast credit $0.23, no top-up)
From-home evaluation, 12 episodes per count (student drives, no noise):

| steps | 0 blocks | 1 block | 2 blocks | 3 blocks | stacked / episode |
|---|---|---|---|---|---|
| 0.59M | 42 % | 0 % | 0 % | 0 % | 0.00 |
| 1.0M | 75 % | 0 % | 0 % | 0 % | 0.02 |
| 1.3M | 75 % | 8 % | 0 % | 0 % | 0.13 |
| 1.6M | 58 % | 0 % | 0 % | 0 % | 0.04 |
| 1.74M | 58 % | 17 % | 0 % | 0 % | 0.31 |
| 2.0M (rolled-back run, half lr) | 33 % | 17 % | 8 % | 0 % | 0.44 |

(complete = every pickable block stacked AND a correct stop; the expert is ~90-100 % on the same scenes.)

What each change fixed (in order): 3x more gradient updates per step (nothing learned at 4); done state without a
joint-speed test (a learned policy's jitter never met it); grasp-focused starts; expert tolerances that don't demand
2 mm from cameras (it hovered 3-10 mm off and never got "descend" labels -- the base block's spot is invisible on an
empty table); 3 s hold + 3x weight on "leave home" (premature stops); bigger buffer / lower lr (forgetting); aim head
+ length-tolerant grasp + 3x weight on "close" (stacking from home 0.04 -> 0.31 blocks per episode).

From 1.75M to 1.95M the run diverged (every loss rising, rolling complete 26 -> 16 %): rolled back to the 1.747M
checkpoint (`runs/mac_build_s0/best_home_1p74M.pt`, the best student so far) and continued at half the learning rate.

Head-to-head from home, same scenes (16 episodes per count, reports/build/cmp_*.json):

| checkpoint | 0 blocks | 1 block | 2 blocks | stacked / episode | aligned of placed |
|---|---|---|---|---|---|
| 1.747M (`best_home_1p74M.pt`) | 81 % | 6 % | 6 % | 0.29 | 57 % |
| 1.949M (after rollback, half lr) | 81 % | 0 % | 6 % | 0.19 | 67 % |

Same within noise: the Mac run has plateaued since ~1.75M. `best_home_1p74M.pt` stays the student of record.

## Plateau experiments (vast, 2026-12-03; each from best_home_1p74M.pt, ~400k steps, same from-home eval as above)
First measured: wrist camera 1.9 mm/px at the block (Kinect 4.6 mm/px), but the student's own aim head is off by a
median ~10 mm near a block -- the network does not use the precision the image has.

| variant | 0 blocks | 1 block | 2 blocks | complete (all 48) | stacked / episode |
|---|---|---|---|---|---|
| 1.747M start point | 81 % | 6 % | 6 % | 31 % | 0.29 |
| control (batch 16; Mac, 1.95M) | 81 % | 0 % | 6 % | 29 % | 0.19 |
| wrist 160 px (vb_wrist160) | 69 % | 0 % | 0 % | 23 % | 0.08 |
| batch 64 (vb_batch64) | 94 % | 13 % | 0 % | 35 % | 0.19 |

Neither more wrist pixels nor a 4x batch moves 1-2 block completion beyond noise (16 episodes per cell, +-12 %);
batch 64 fits the expert better (BC 0.04 vs 0.08) and stops best on empty tables. Every Mac restart from 1.747M
(lr, frozen encoders, batch 48) drifted down after 150-250k steps. Next test: a block-count curriculum (vb_cur:
mostly 1-block scenes, promoted by this eval) -- the training mix had only ~19 % 1-block episodes.

## Stop as classification (2026-12-03, user decision)
Default everywhere the student acts (`stacking/temporal.py` `StopRule`): the build head decides -- p(done) > 0.5 and
p(holding) < 0.5 for 5 steps -> a scripted go-home from proprio (deployable) takes over and the env's 3 s home hold
ends the episode; before that the env's done state is suppressed (per-step `done_gate`), so idling at home is not a
stop. Used by `eval_build_student.py`, the curriculum gate evals and `build_dagger.py` student-driven rollouts;
`--action-stop` restores the old behaviour. The action head's go-home imitation on done frames is down-weighted to
0.3 (`--stop-weight`). The real-arm runner for this student does not exist yet; it will use the same `StopRule`.

Check (reports/build/stop_rule_1p74M.json, best_home_1p74M.pt, 16 per count, same scenes):

| blocks | no rule: complete / premature / timeout | rule: complete / premature / timeout |
|---|---|---|
| 0 | 50 / 0 / 50 % | 62 / 0 / 38 % |
| 1 | 19 / 12 / 62 % | 19 / 25 / 50 % |
| 2 | 0 / 38 / 62 % | 0 / 62 / 38 % |
| 3 | 0 / 19 / 81 % | 0 / 12 / 88 % |

The build head is too weak for it: done precision 0.36 / recall 0.16 over 30k from-home frames (empty scenes:
precision 1.0, recall 0.20; 2-3 block scenes: every "done" frame is a false positive). Next: a dedicated stop
classifier (frozen student features + temporal state -> MLP, balanced sim-labelled frames, threshold for >= 0.95
precision).

## Hover diagnosis (reports/build/hover_diag.json)
At hover the student sits 32 mm above the block, ~7 mm / 4.4 deg off, gripper output saturated "open"; the expert
says "approach" 93 % of the time; closing there grasps 6.5 %; the Kinect sees 81 % of the block; aim-head error 25 mm.
Verdict: the expert's descent gate was beyond the student's perception. Build descent gate widened to the open jaws'
tolerance (xy 5-12 mm, yaw 4-9 deg; close < 7 mm / 6 deg); the expert still completes 90 %. mac_cur1 restarted with it
at 1.834M (fallback runs/mac_cur1/before_gate2.pt); early rolling numbers 60 % complete, 1-block 64 % (43 episodes).

## Block-count curriculum (vast vb_cur, 2026-12-03)
From best_home_1p74M.pt, scene mix 20 % empty / 70 % one block / 10 % two; from 1.871M with the wider descent gate and
action-head stopping. Gate evals from home (16 per count, scripts/diag/build_curriculum.py): 1-block complete 6 %
(1.855M) -> 12.5 % (1.974M) -> 25 % (2.077M) -> 12.5 % (2.179M): never near the 50 % promotion bar, give-up fired at
2.179M. A 1-block-heavy mix did not fix single-block stacking from home. Spend: ~$0.6 (vast credit left $2.39).

Fixed eval at 1.94M (mac_cur1, wider gate) on the same scenes: action stop 88 / 12 / 12 % (0 / 1 / 2 blocks), build-head
rule 94 / 25 / 0 % -- vs 1.747M 81 / 6 / 6 %. The rule still doubles 2-block premature stops (69 % vs 31 %).

## Where it stands / next steps
- The student now stacks from home and places mostly aligned blocks, but rarely finishes a scene: with blocks left it
  times out or stops early; on an empty table it sometimes wanders instead of holding. Not ready for the real arm.
- The bottleneck all night was millimetre placement from cameras. More training clearly helps (each fix moved the
  numbers), but at ~38 steps/s the Mac gives ~1M steps per 7 h. A GPU run (~3-4x faster) for 1-2 days is the obvious
  next bet now that the setup is debugged; the user declined that until progress was visible.
- Real-arm trial: not proposed yet. It needs (a) a student that completes 1-block scenes from home reliably in sim and
  (b) a small hardware runner for `TemporalStudent` + `TokenBuffer` (hw_eval loads ActorCritic only). Wall guards stay
  off (rig-wall-keepout).
