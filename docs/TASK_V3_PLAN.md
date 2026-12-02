# Plan: task_v3 — cluttered tables and towers up to 6 (2026-11-30)

Builds on task_v2 / randomization_v2 (docs/WIDER_DISTRIBUTION_PLAN.md). v1 and v2 stay unchanged and loadable.

## What we need to support (user, 2026-11-30)
- Up to **10 blocks in view**, lying **anywhere reachable**, including **messy piles** (blocks resting on other blocks).
- Towers: stage 2 puts the held block on whatever is at the stack spot, **0-5 blocks already stacked** (a 6-high tower).
  10 high is not reachable: with the gripper pointing down the TCP tops out at z ≈ 10 cm (checked 2026-11-30), a
  6-block tower is 7.8 cm. Agreed cap: 6.
- Reward: keep the tower standing; do not touch or move tower blocks except when setting the new block down.
- Grasping: avoid touching or moving the other blocks.

## Decisions
| item | v3 choice | notes |
|---|---|---|
| blocks in the scene model | 12 (10 visible + held + spare) | `task_v3.block.count`; sim cost grows with contacts |
| pick region | v2 ring r 0.11-0.28 m, abs(y) <= 0.20 m, minus the stack keep-out | "anywhere" = anywhere the arm reaches gripper-down |
| loose blocks | 0-9 besides the tower | weighted toward 3-9 |
| piles | per episode 0-3 piles of 2-4 blocks, random yaw/tilt, dropped and settled in physics | a block may rest on 1-2 others, tilted |
| stage-2 start | 0-5 pre-stacked (weighted 0-2 more often), block in hand (as after the handover) | floor episodes = 0 |
| stage-1 target | any graspable block: top of a pile or free; never a tower block | expert picks the easiest |

## Rewards / termination (both stages)
- Tower block moved > 5 mm: penalty (exists: -1 disturbance, -10 collapse); add: any contact with a tower block by the
  arm / held block outside the final set-down: -0.2 per step (exists for squeezing only, extend to all arm geoms).
- Non-target loose block moved > 5 mm during a grasp: new -0.5 per event (stage 1 and 2), counted in stats.
- Collapse (a tower block falls / tips): -10 and terminate (exists).
- Success (stage 1): centred flat lift (v2 gate) with no tower disturbance. Success (stage 2): aligned placement and
  the tower intact after settle.

## Order of work
1. **Expert grasp misses (~30 %)** — the ceiling of every teacher so far. Fix first (jaws close 2-6 mm above centre /
   one pad on the edge). Gate: expert >= 90 % table grasps on v2.
2. Pile generator + tower starts (env, `randomization_v3`), visual check renders, sim speed check with 12 blocks.
3. Rewards above; stats `other_moved`, `tower_touch`.
4. Expert for piles: choose a graspable block (top, jaw clearance free of neighbours), approach from above; place at
   any level.
5. Teachers by DAgger (local): stage 1 and stage 2 on v3. Gate: stage 1 >= 80 %, stage 2 >= 80 % noise-free.
6. Students on vast (after the top-up): stage 1 and stage 2 depth students, init from the current students.
7. hw: task_v3 crop box in `HardwareRobot`, `chain --place-level N`, `--end-home` (done), tower runs on the arm.

Meanwhile `runs/mac_s2floor` (v1, floor + one base) keeps training on the Mac for a near-term arm test.

## Status (2026-11-30, evening)
Done (sim, local; backups `*.bak_padclear`, `*.bak_v3`, `*.bak_floor`):
- **Expert grasp fixed** (stacking/expert.py): the fixed jaw had zero clearance at a centred descent, the pads were
  pressed into the table, and the descent ramp oscillated. Expert stage-1 table grasps: v3 99 %, v2 95 %, v1 85 %
  (was 65 %). Diagnostic: scripts/diag/expert_grasp_miss.py.
- `config/task_v3.yaml` (12 blocks, z bound -1 cm) and `config/randomization_v3.yaml` (0-9 loose, piles 0-3 x 1-3
  extra blocks, towers 0-5 in stages 1-2). env: `_drop_piles`, `_v3_scene_ok` (re-sample if the settle knocked the
  tower or a block ended near it), stage 2 always starts in hand, one placement per episode, `n_pre` option works.
- Stage-2 expert on tall towers: rises before moving across, carry height capped at the 10 cm reach, backs away
  sideways at the ceiling; in-hand starts hold the block as the fixed stage-1 grasp does (pads 2 mm above its bottom).
  Expert success by blocks under the held one: 0: 25/25, 2: 25/25, 4: 24/25, 5: 20/25. Stage-1 expert with clutter:
  83 % (nearest block, not yet pile-aware).
Next: pile-aware target choice (uncovered, jaw clearance) shared by the expert and the priv row order; rewards for
moved loose blocks and any tower contact; priv input 84 -> 156 dims (12 blocks): pad old teachers' first layer;
teachers by DAgger; students on vast after the top-up.

## Requirements check (2026-11-30, before any v3 training; Mac training stopped at 293k steps)
| requirement | implementation | expert check (80 episodes per stage) |
|---|---|---|
| 1..10+ blocks in view, any count | tower 0-5 + loose 0-9 (12 blocks in the model); 1-12 in view | all counts present |
| messy, blocks on blocks | piles 0-3 (dropped, tilted, settled); spacing per episode touching / 5 mm / 2 cm | stage 1 with piles 96 % |
| blocks anywhere | reach ring + ~7 % of loose blocks in view beyond reach (never targets) | - |
| towers up to 6 (10 out of reach) | stage 2 places on 0-5 | 0-4: 98 %, 5: 7/9 |
| floor is the base for block 1 | level 0 = empty stack spot | 19/20 |
| keep the tower, no touching except set-down | -0.3/step pad or held block on the tower; collapse -10 + end | stage 1 touches 2 %, stage 2 12 % |
| grasp without moving others | target = nearest uncovered reachable block with jaw room; -0.5 per pushed block | 0.51 / 0.41 pushed per episode |
| alignment rewarded a bit | xy precision bonus (existing) + up to +2 for yaw | - |
Expert success: stage 1 98 %, stage 2 95 %. Widened teachers ready: runs/init/teacher_s{1_v2b,2_floor3}_v3.pt.
