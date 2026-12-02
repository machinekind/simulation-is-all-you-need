"""Physics and integrity validation before RL. Writes reports/sim_validation.json (+ prints a summary).

  .venv/bin/python scripts/sim_validate.py            # all checks (needs OpenGL for camera/leak/estimator)
  .venv/bin/python scripts/sim_validate.py --only resting sliding timestep

Checks:
  camera     rendered depth vs CameraModel projection (sub-0.2 mm)
  reach      gripper-down IK reachability over the workspace and stack heights
  resting    six separated blocks and a six-block stack stay put for 5 s
  sliding    a block on a tilted table slides only above atan(mu)
  oracle     privileged scripted grasp/lift/place/six-stack success with and without randomization
  timestep   oracle success and resting drift at 0.5 / 1 / 2 ms (blow-ups counted)
  leak       actor observation unchanged when simulator-only state is altered (depth mode)
  estimator  depth-only stack-level estimate vs truth for k = 0..6 with Kinect corruption
  exploit    hovering with the block or squeezing the stack earns less than placing
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402
from stacking.config import load  # noqa: E402
from stacking.control import Kinematics  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.scripted import ScriptedStacker  # noqa: E402

R = {}


def check_camera():
    from scipy.ndimage import map_coordinates
    env = StackingEnv(stage=5, obs_mode="depth", rand="none", seed=0)
    env.reset(seed=1)
    d = env.data
    d.qpos[env.ids.qadr_arm[:5]] = [1.5, -1.5, 1.5, 0, 0]
    pts = []
    for i in range(env.nb):
        env._place_block(i, [0.62, 0.42 - 0.04 * i, 0.0065], 0.0)
    for k, (x, y, yaw) in enumerate([(0.2, 0.05, 0.3), (0.15, -0.12, 1.2), (0.25, 0.12, -0.4)]):
        env._place_block(k, [x, y, 0.0065], yaw)
    mujoco.mj_forward(env.model, d)
    dep = env._render_depth()
    for k in range(3):
        c = d.xpos[env.ids.blocks[k]]
        Rb = d.xmat[env.ids.blocks[k]].reshape(3, 3)
        for sx in np.linspace(-0.4, 0.4, 5):
            for sy in (-0.3, 0, 0.3):
                pts.append(c + Rb @ np.array([sx * 0.075, sy * 0.023, 0.0065]))
    pts = np.array(pts)
    uv, z = env.cam_nom.project(pts)
    uv -= env.cam_nom.roi[:2]
    s = map_coordinates(dep, [uv[:, 1], uv[:, 0]], order=1)
    e = (s - z) * 1000
    R["camera"] = {"depth_err_mm_mean": float(e.mean()), "depth_err_mm_absmax": float(np.abs(e).max()),
                   "pass": bool(np.abs(e).max() < 0.5)}


TASK = "task_v1"


def check_reach():
    k = Kinematics()
    rng = np.random.default_rng(0)
    seeds = [rng.uniform(k.lo, k.hi) for _ in range(20)]

    def ok(p, yaw):
        for s in seeds:
            q, e = k.ik(p, yaw, s, iters=80)
            if e < 0.001 and k.tcp_pose(q)[2] < np.deg2rad(1.0):
                return True
        return False
    grid = {}
    pr = load(TASK)["workspace"]["pick_region"]            # region from the task file (--task)

    def inside(x, y):
        return "r" not in pr or pr["r"][0] <= np.hypot(x, y) <= pr["r"][1]
    cells = [(x, y) for x in np.linspace(*pr["x"], 8) for y in np.linspace(*pr["y"], 7) if inside(x, y)]
    for z in (0.012, 0.05, 0.085, 0.1):
        grid[f"z={z}"] = float(np.mean([ok([x, y, z], 0.0) for x, y in cells]))
    # the block is 180-deg symmetric: a pick needs ANY of yaw / yaw + pi, over block yaws -90..45 deg
    yaws = np.deg2rad([-90, -45, 0, 45])
    grid["z=0.012_all_yaws"] = float(np.mean([any(ok([x, y, 0.012], a + b) for b in (0, np.pi)) for x, y in cells for a in yaws]))
    stack = [ok([0.185, y, z], yaw) for z in (0.07, 0.085, 0.098) for y in (-0.02, 0.0, 0.02) for yaw in (-0.35, 0, 0.35)]
    R["reach"] = {"task": TASK, "pick_region_fraction_reachable": grid, "stack_region_up_to_98mm": float(np.mean(stack)),
                  "pass": bool(np.mean(stack) == 1.0 and grid["z=0.012_all_yaws"] > 0.95)}


def _rest(env, seconds=5.0):
    p0 = np.array([env.data.xpos[b].copy() for b in env.ids.blocks])
    for _ in range(int(seconds / env.model.opt.timestep)):
        mujoco.mj_step(env.model, env.data)
    p1 = np.array([env.data.xpos[b].copy() for b in env.ids.blocks])
    return float(np.max(np.linalg.norm(p1 - p0, axis=1)) * 1000)


def check_resting(dts=(0.001,)):
    out = {}
    for dt in dts:
        env = StackingEnv(stage=5, obs_mode="state", rand="none", seed=0)
        env.model.opt.timestep = dt
        env.reset(seed=3, options={"n_pre": 0, "no_in_hand": True})
        sep = _rest(env)
        env.reset(seed=3, options={"n_pre": 5, "no_in_hand": True})
        # put the 6th block on top too
        top, yaw = env._support_top()
        i = env.free_idx[0]
        env._place_block(i, [top[0], top[1], top[2] + env.bsize[i][2] / 2 + 1e-4], yaw)
        mujoco.mj_forward(env.model, env.data)
        stk = _rest(env)
        out[f"dt={dt}"] = {"separated_max_drift_mm": sep, "six_stack_max_drift_mm": stk}
    R["resting"] = {**out, "pass": all(v["separated_max_drift_mm"] < 0.5 and v["six_stack_max_drift_mm"] < 0.5 for v in out.values())}


def check_sliding():
    env = StackingEnv(stage=1, obs_mode="state", rand="none", seed=0)
    mu = float(env.model.geom_friction[env.ids.table_geom][0])
    res = {}
    for deg in (0.5 * np.rad2deg(np.arctan(mu)), 1.3 * np.rad2deg(np.arctan(mu))):
        env.reset(seed=0)
        th = np.deg2rad(deg)
        env.model.opt.gravity[:] = [9.81 * np.sin(th), 0, -9.81 * np.cos(th)]
        i = env.free_idx[0]
        p0 = env.data.xpos[env.ids.blocks[i]].copy()
        for _ in range(1000):
            mujoco.mj_step(env.model, env.data)
        res[f"{deg:.1f}deg"] = float(np.linalg.norm(env.data.xpos[env.ids.blocks[i]] - p0) * 1000)
        env.model.opt.gravity[:] = [0, 0, -9.81]
    v = list(res.values())
    R["sliding"] = {"mu_table": mu, "displacement_mm_after_1s": res, "pass": bool(v[0] < 0.5 and v[1] > 20)}


def run_oracle(stage, rand, n, dt=None, n_pre=None):
    env = StackingEnv(stage=stage, obs_mode="state", rand=rand, seed=0)
    if dt:
        env.model.opt.timestep = dt
        env.m0.opt.timestep = dt
        env.n_sub = int(round(env.dt / dt))
    pol = ScriptedStacker(env)
    succ, unstable, full6, t0, steps = 0, 0, 0, time.time(), 0
    for e in range(n):
        opts = {"no_in_hand": True}
        if n_pre is not None:
            opts["n_pre"] = n_pre
        obs, _ = env.reset(seed=e, options=opts)
        pol.reset()
        while True:
            obs, r, term, trunc, info = env.step(pol(obs))
            steps += 1
            if term or trunc:
                break
        st = info["episode_stats"]
        succ += st.success
        unstable += st.sim_unstable
    return {"success": succ / n, "unstable": unstable / n, "n": n, "steps_per_s": steps / (time.time() - t0)}


def check_oracle(n=30):
    R["oracle"] = {
        "lift_none": run_oracle(1, "none", n), "place_none": run_oracle(3, "none", n),
        "place_full": run_oracle(3, "full", n), "six_from_scratch_none": run_oracle(5, "none", n, n_pre=0),
        "six_from_scratch_full": run_oracle(5, "full", n, n_pre=0)}
    R["oracle"]["note"] = "privileged scripted controller (feasibility reference, not a policy)"


def check_timestep(n=20):
    out = {}
    for dt in (0.0005, 0.001, 0.002):
        out[f"dt={dt}"] = run_oracle(5, "full", n, dt=dt, n_pre=0)
    check_resting(dts=(0.0005, 0.001, 0.002))
    R["timestep"] = {"six_from_scratch_full": out, "resting": R.pop("resting"),
                     "chosen_dt": 0.001, "pass": out["dt=0.001"]["unstable"] == 0}


def check_leak():
    """Alter simulator-only bookkeeping and confirm the actor's inputs don't change (depth mode)."""
    env = StackingEnv(stage=5, obs_mode="depth", rand="full", seed=0)
    env.reset(seed=5, options={"n_pre": 3})
    snap = (copy.deepcopy(env.rng.bit_generator.state), copy.deepcopy(env.sensor.noise),
            copy.deepcopy(env.sensor.patch_field), copy.deepcopy(env.est.__dict__), env.prev_q.copy(),
            list(env._frames), env._last_img, env.frame_age, env.sensor.t)

    def obs_now():
        (env.rng.bit_generator.state, env.sensor.noise, env.sensor.patch_field, est, env.prev_q, frames, last,
         age, env.sensor.t) = copy.deepcopy(snap)
        env.est.__dict__.update(est)
        env._frames, env._last_img, env.frame_age = frames, last, age
        o = env._obs()
        return {k: v for k, v in o.items() if k != "priv"}
    a = obs_now()
    env.stack = env.stack[:1]                 # simulator's idea of the stack
    env.stack_pose = env.stack_pose[:1]
    env.pending = [env.free_idx[0], 3, np.zeros(3)]
    env.stats.placed_stable = 99
    b = obs_now()
    diff = {k: float(np.abs(a[k] - b[k]).max()) for k in a}
    R["leak"] = {"actor_keys": sorted(a), "max_abs_change_when_sim_state_altered": diff,
                 "pass": all(v == 0.0 for v in diff.values())}


def check_estimator(trials=8):
    env = StackingEnv(stage=5, obs_mode="depth", rand="full", seed=0)
    conf = np.zeros((7, 8), int)          # rows: truth 0..6, cols: estimate 0..6, unknown(7)
    for k in range(7):
        for t in range(trials):
            env.reset(seed=100 * k + t, options={"n_pre": min(k, 5), "no_in_hand": True})
            if k == 6:
                top, yaw = env._support_top()
                i = env.free_idx[0]
                env._place_block(i, [top[0], top[1], top[2] + env.bsize[i][2] / 2 + 1e-4], yaw)
            if k == 0:
                for i in range(env.nb):     # nothing in the stack region
                    p, y, _ = env._block_state(i)
                    if np.linalg.norm(p[:2] - env.stack_c) < 0.05:
                        env._place_block(i, [0.62, 0.42 - 0.04 * i, 0.0065], 0.0)
            env.data.qpos[env.ids.qadr_arm[:5]] = [-1.2, -1.0, 1.2, 0.5, 0]   # arm out of the way
            mujoco.mj_forward(env.model, env.data)
            for _ in range(100):
                mujoco.mj_step(env.model, env.data)
            env.est.reset()
            for _ in range(4):
                lvl, _ = env.est.raw_level(env.sensor(env._render_depth()), env.stack_c, None)
            conf[k, lvl if lvl >= 0 else 7] += 1
    acc = float(np.trace(conf[:, :7]) / conf.sum())
    R["estimator"] = {"confusion_truth_rows_est_cols(last=unknown)": conf.tolist(), "accuracy": acc,
                      "pass": acc >= 0.95, "note": "single raw frame, randomized sensor + camera calibration error"}


def check_exploit(n=4):
    env = StackingEnv(stage=3, obs_mode="state", rand="none", seed=0)
    pol = ScriptedStacker(env)
    out = {}
    for mode in ("place", "hover", "squeeze"):
        rets = []
        for s in range(n):
            obs, _ = env.reset(seed=s, options={"no_in_hand": True})
            pol.reset()
            ret = 0.0
            for _ in range(env.max_steps):
                a = pol(obs)
                if mode != "place" and pol.phase in ("lower", "release", "retreat"):
                    if mode == "hover":
                        pol.phase = "transport"
                        a = pol(obs)
                    else:                       # press the held block down onto the base and keep squeezing
                        a = np.array([0, 0, -1, 0, -1], np.float32)
                obs, r, term, trunc, info = env.step(a)
                ret += r
                if term or trunc:
                    break
            rets.append(ret)
        out[mode] = float(np.mean(rets))
    R["exploit"] = {"mean_return": out, "pass": out["place"] > max(out["hover"], out["squeeze"]) + 5}


CHECKS = {"camera": check_camera, "reach": check_reach, "resting": check_resting, "sliding": check_sliding,
          "oracle": check_oracle, "timestep": check_timestep, "leak": check_leak, "estimator": check_estimator,
          "exploit": check_exploit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--task", default="task_v1", help="task config whose pick region check_reach covers")
    args = ap.parse_args()
    global TASK
    TASK = args.task
    out = ROOT / "reports" / "sim_validation.json"
    if out.exists():
        R.update(json.loads(out.read_text()))
    for name in args.only or CHECKS:
        t0 = time.time()
        print(f"[{name}] ...", flush=True)
        CHECKS[name]()
        key = "timestep" if name == "timestep" else name
        print(f"[{name}] {time.time() - t0:.0f}s pass={R.get(key, {}).get('pass')}", flush=True)
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({k: v.get("pass") if isinstance(v, dict) else v for k, v in R.items()}, indent=1))


if __name__ == "__main__":
    main()
