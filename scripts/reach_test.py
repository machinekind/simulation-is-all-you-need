"""Scripted reach test on the real arm: does the controller's integral goal correction (CartesianController.i_gain)
remove the servos' stop-short error without hunting? No policy, no cameras, nothing learned.

  .venv/bin/python scripts/reach_test.py              # 6 targets x (i_gain 0, 0.3), ~2 min of motion
  .venv/bin/python scripts/reach_test.py --sim        # the same procedure in the simulator (identified servos)

From the start pose (TCP 7.5 cm above the table) the gripper is sent to targets within +-3 cm, the way a policy
would command them (bounded Cartesian increments through the same controller and goal filter, at the real 10 Hz
rate), held 4 s, then brought back. Logged: TCP error from the encoders (forward kinematics) at 1 / 2 / 4 s and
the motion during the last second (hunting). Safety: TCP >= 4 cm (pads >= 3 cm), load / temperature checked every step, Ctrl-C
holds the pose; at the end the arm rests with torque off.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stacking import ROOT  # noqa: E402

OFFS = np.array([[0.03, 0.0, 0.0], [-0.03, 0.0, -0.02], [0.0, 0.03, -0.02], [0.0, -0.03, 0.0],
                 [0.02, 0.02, -0.03], [-0.02, -0.02, 0.02]])
GAINS = [0.0, 0.3]
HOLD_STEPS, BACK_STEPS = 40, 25
BASE_Z = 0.075                   # m; the controller's workspace allows z <= 10 cm
MIN_Z = 0.04


def run_target(step_fn, ctrl, fk, q_now, tgt, n):
    """Policy-like commands toward tgt for n steps; returns TCP error (m) per step and TCP track."""
    errs, track = [], []
    for _ in range(n):
        a = np.zeros(5, np.float32)
        a[:3] = np.clip((tgt - ctrl.p_cmd) / ctrl.max_dpos, -1, 1)
        a[4] = 1.0
        step_fn(a)
        p = fk(q_now()[:5])[0]
        errs.append(float(np.linalg.norm(p - tgt)))
        track.append(p)
    return np.array(errs), np.array(track)


def summary(errs, track):
    return {"err_1s_mm": errs[9] * 1000, "err_2s_mm": errs[19] * 1000, "err_4s_mm": errs[39] * 1000,
            "motion_last_1s_mm": float(np.linalg.norm(np.diff(track[-10:], axis=0), axis=1).sum() * 1000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    a = ap.parse_args()
    res = []
    if a.sim:
        from stacking.env import StackingEnv
        e = StackingEnv(stage=1, obs_mode="state", rand="none", seed=0, servo="sysid")
        e.reset(seed=0)
        ctrl = e.ctrl
        q_now = lambda: e.data.qpos[e.ids.qadr_arm].copy()
        step = lambda act: e.step(act)
        fk = e.kin.fk
        base = np.array([*ctrl.p_cmd[:2], BASE_Z])
        run_target(step, ctrl, fk, q_now, base, BACK_STEPS)
        for g in GAINS:
            ctrl.i_gain = g
            for k, o in enumerate(OFFS):
                errs, tr = run_target(step, ctrl, fk, q_now, base + o, HOLD_STEPS)
                res.append({"gain": g, "target": k, **summary(errs, tr)})
                run_target(step, ctrl, fk, q_now, base, BACK_STEPS)
        report(res, "sim")
        return
    from stacking.hw import HardwareRobot, SafetyStop
    from hw_eval import home, rest_and_release
    print("Safety: nothing under the arm; hand near the 12 V switch. Ctrl-C holds the pose.", flush=True)
    robot = HardwareRobot(require_calibration=False, viewpoint_agnostic=True, keep_rgb=False)
    robot.kinect.close()
    temp = robot.bus.sync_read("Present_Temperature", normalize=False)
    print("temperature", temp, flush=True)
    if max(temp.values()) > 45:
        raise SystemExit("servos too warm to start: let them cool")
    out = ROOT / "data/reach_test" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    try:
        input("Press Enter to start ")
        home(robot)
        robot.reset_controller()
        p0 = robot.kin.fk(robot.q6()[:5])[0]
        base = np.array([p0[0], p0[1], BASE_Z])
        for o in OFFS:                                      # validate every target before moving
            if (base + o)[2] < MIN_Z:
                raise SystemExit(f"target below {MIN_Z * 100:.0f} cm")

        def step(act):
            t0 = time.time()
            robot.check_health()
            q = robot.q6()
            robot.act(act, q, duration=max(0.0, robot.dt - (time.time() - t0) - 0.01))
            time.sleep(max(0.0, robot.dt - (time.time() - t0)))
        for g in GAINS:
            robot.ctrl.i_gain = g
            robot.ctrl.i_comp[:] = 0
            for k, o in enumerate(OFFS):
                errs, tr = run_target(step, robot.ctrl, robot.kin.fk, robot.q6, base + o, HOLD_STEPS)
                r = {"gain": g, "target": k, **summary(errs, tr)}
                res.append(r)
                print(f"  gain {g:.1f} target {k}: error 1 s {r['err_1s_mm']:4.1f}  2 s {r['err_2s_mm']:4.1f}  "
                      f"4 s {r['err_4s_mm']:4.1f} mm, motion last 1 s {r['motion_last_1s_mm']:.2f} mm", flush=True)
                run_target(step, robot.ctrl, robot.kin.fk, robot.q6, base, BACK_STEPS)
        robot.ctrl.i_gain = 0.0
    except (SafetyStop, KeyboardInterrupt) as e:
        print("[STOP]", repr(e), flush=True)
        robot.hold()
    finally:
        (out / "results.json").write_text(json.dumps(res, indent=1))
        print("temperature end", robot.bus.sync_read("Present_Temperature", normalize=False), flush=True)
        rest_and_release(robot)
        robot.close()
    report(res, "real")


def report(res, tag):
    for g in GAINS:
        r = [x for x in res if x["gain"] == g]
        if not r:
            continue
        m = lambda k: np.median([x[k] for x in r])
        print(f"[{tag}] gain {g:.1f}: median error 1 s {m('err_1s_mm'):.1f}, 2 s {m('err_2s_mm'):.1f}, "
              f"4 s {m('err_4s_mm'):.1f} mm (worst {max(x['err_4s_mm'] for x in r):.1f}); "
              f"motion in last 1 s {m('motion_last_1s_mm'):.2f} mm", flush=True)


if __name__ == "__main__":
    main()
