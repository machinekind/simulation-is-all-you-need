"""Scripted Kinect calibration capture on a rig with known keep-out sides (commanded motion, operator-approved).

Plans gripper-down poses close to the base, checks EVERY interpolated configuration of the whole path with the CAD
arm model (incl. the wrist camera, stacking/obstacles.ArmModel) against hard keep-outs, then (with --run) moves
there slowly (<= 3 deg per 0.1 s, health checked every step), captures a 15-frame mean depth + joints per pose into
a calibration session (same format as scripts/kinect_calibrate.py record), and folds the arm to rest, torque off.

  .venv/bin/python scripts/diag/calib_safe_poses.py            # dry run: plan + checks only, no hardware
  .venv/bin/python scripts/diag/calib_safe_poses.py --run      # move + capture
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking.control import Kinematics  # noqa: E402
from stacking.obstacles import ArmModel  # noqa: E402

HOME_Q = np.array([-0.696, -0.284, 0.383, 1.49, -2.224])
REST_Q = np.array([-0.018, -0.423, 1.662, -0.429, -1.643])
GRIP = 0.40
Y_MIN = -0.12          # m: no arm point toward the wall side beyond this (the wall was at ~ -0.20 .. -0.26)
X_MIN = -0.12          # m: nothing far behind the base (window side)
STEP = np.deg2rad(3.0)


def plan(kin):
    q_ref = HOME_Q
    p_home, R_home = kin.fk(HOME_Q)
    y0 = kin.raw_yaw(R_home)
    cands = []
    for x in (0.13, 0.18, 0.23):
        for y in (-0.04, 0.03, 0.10):
            for z in ((0.07, 0.10) if x > 0.15 else (0.07,)):
                for dyaw in (-0.6, 0.0, 0.6):
                    cands.append((x, y, z, y0 + dyaw))
    out = []
    for x, y, z, yaw in cands:
        q, err = kin.ik([x, y, z], yaw, q_ref)
        if err < 0.003:
            out.append(((x, y, z, yaw), q))
    return out


def path(qa, qb):
    n = int(np.ceil(np.max(np.abs(qb - qa)) / STEP)) + 1
    return [qa + (qb - qa) * k / n for k in range(1, n + 1)]


def path_ok(arm, qs):
    worst = (9.9, 9.9, 9.9)
    for q in qs:
        X = arm.points(np.append(q, GRIP))
        worst = (min(worst[0], X[:, 1].min()), min(worst[1], X[:, 0].min()), min(worst[2], X[:, 2].min()))
    return worst[0] >= Y_MIN and worst[1] >= X_MIN, worst


def choose(kin, arm, n=15, seed=0):
    rng = np.random.default_rng(seed)
    cand = plan(kin)
    rng.shuffle(cand)
    chosen, cur = [], HOME_Q.copy()
    for spec, q in cand:
        if len(chosen) >= n:
            break
        ok, worst = path_ok(arm, path(cur, q))
        if ok:
            chosen.append((spec, q, worst))
            cur = q
    ok, worst = path_ok(arm, path(cur, REST_Q))
    return chosen, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--poses", type=int, default=15)
    args = ap.parse_args()
    kin, arm = Kinematics(), ArmModel()
    chosen, rest_ok = choose(kin, arm, args.poses)
    ok_home, w_home = path_ok(arm, path(REST_Q, HOME_Q))
    print(f"rest -> home path ok {ok_home} (min y {w_home[0] * 100:.1f} cm, min x {w_home[1] * 100:.1f}, min z {w_home[2] * 100:.1f})")
    for (x, y, z, yaw), q, w in chosen:
        print(f"  pose TCP ({x * 100:.0f}, {y * 100:.0f}, {z * 100:.0f}) cm yaw {np.rad2deg(yaw):6.1f} | path min y {w[0] * 100:6.1f} cm, "
              f"min x {w[1] * 100:6.1f}, lowest arm point z {w[2] * 100:5.1f} cm")
    print(f"{len(chosen)} poses; last -> rest path ok {rest_ok}")
    if not args.run:
        return
    if len(chosen) < 8 or not rest_ok or not ok_home:
        raise SystemExit("not enough safe poses / unsafe return path: not moving")
    from stacking.hw import HardwareRobot, HwLimits, SafetyStop
    from stacking.recording import SessionWriter
    from kinect_calibrate import capture_mean
    robot = HardwareRobot(limits=HwLimits(), require_calibration=False, viewpoint_agnostic=True, obstacle_map=False)
    w = SessionWriter("calibration", "extrinsics", {"kinect": robot.kinect.info,
                                                    "note": "scripted safe poses (calib_safe_poses.py), 15-frame mean"})

    def move(qt):
        q0 = robot.q6()
        for q in path(q0[:5], qt):
            robot.check_health()
            robot.send(q, GRIP)
            time.sleep(robot.dt)

    try:
        t0 = time.time()
        while robot.kinect.latest is None and time.time() - t0 < 15:
            time.sleep(0.2)
        move(HOME_Q)
        for i, ((x, y, z, yaw), q, _) in enumerate(chosen):
            move(q)
            time.sleep(1.0)
            q0 = robot.q6()
            depth = capture_mean(robot.kinect, 15)
            q1 = robot.q6()
            moved = float(np.rad2deg(np.max(np.abs(q1 - q0)[:5])))
            if moved < 0.5:
                w.add({"depth_mm": depth, "q6": q1, "wall_time": time.time()})
            print(f"pose {i + 1}/{len(chosen)} TCP ({x * 100:.0f},{y * 100:.0f},{z * 100:.0f}) cm: "
                  f"{'captured' if moved < 0.5 else 'moved %.1f deg, skipped' % moved}, {(depth > 0).mean():.0%} valid", flush=True)
        move(HOME_Q)
    except SafetyStop as e:
        print("SAFETY STOP:", e, flush=True)
        robot.stop(str(e))
        robot.stopped = False
    finally:
        print("saved", w.close(), flush=True)
        import importlib
        hw_eval = importlib.import_module("hw_eval")
        hw_eval.rest_and_release(robot)
        robot.close(limp=False)


if __name__ == "__main__":
    main()
