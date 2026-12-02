"""Servo identification on the real SO-101: scripted, small joint motions in free air, high-rate logging.
The recordings are replayed in MuJoCo by scripts/sysid_fit.py to fit the simulator's servo model (gain, damping,
friction, rotor inertia, deadband, the servo's own velocity / acceleration profile).

Not RL, nothing learned on the robot: a fixed list of goal sequences, validated before anything moves.

  .venv/bin/python scripts/sysid_servos.py                 # all arm joints + gripper, ~6 min of motion
  .venv/bin/python scripts/sysid_servos.py --joints 1 2    # a subset (0 pan, 1 lift, 2 elbow, 3 wrist flex, 4 roll)

Per joint, one joint moving at a time, around a RAISED pose (TCP 12 cm above the table, nothing below it):
  steps      goal steps of 1 / 3 / 8 deg, up and down, each held 1.2 s   -> lag, overshoot, settling, sag, backlash
  fine       0.2 / 0.4 / 0.7 deg steps                                    -> deadband, resolution
  walk_filt  6 s random walk of 10 Hz targets through the deployment goal filter (stacking/hw.py act) at 100 Hz
  walk_jump  6 s random walk, goal jumps every 0.1 s (no filter)          -> speed / acceleration limits
  walk_fast  walk_jump again with the servo profile registers off (Goal_Velocity 0, Acceleration 254)
The servo registers are otherwise exactly the deployment values (stacking/hw.py HwLimits), so the result applies
to every arm driven by this code. Safety: every goal is checked with forward kinematics first (TCP >= 6 cm above
the table, joint limits), temperature <= 55 C before each test, |load| <= 900 during, Ctrl-C holds the pose; at the
end the arm goes back to its folded rest pose with torque off. 12 V switch = hard stop.
Output: data/sysid/<timestamp>/{<joint>_<test>.npz, meta.json}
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
from stacking.hw import HardwareRobot, SafetyStop  # noqa: E402
from stacking.scene import JOINTS  # noqa: E402
from hw_eval import HOME_Q, home, rest_and_release  # noqa: E402

RATE = 100.0                     # goal / read loop (Hz)
MIN_TCP_Z = 0.06                 # m above the (shifted) table
TEMP_MAX = 55
LOAD_MAX = 900
RAISED_TCP = np.array([0.16, 0.10, 0.12])


def raised_pose(robot):
    tcp, R = robot.kin.fk(HOME_Q)
    yaw = robot.kin.raw_yaw(R)
    q, err = robot.kin.ik(RAISED_TCP, yaw, HOME_Q.copy(), iters=200)
    if err > 0.003:
        raise SystemExit(f"IK for the raised pose failed ({err * 1000:.1f} mm)")
    return q


class Logger:
    def __init__(self, robot):
        self.r = robot

    def run(self, goals5, grip, name, out):
        """goals5: (T, 5) joint goals in rad sent at RATE; logs time, sent goal, measured q6, load (every 5th)."""
        r, n = self.r, len(goals5)
        T = np.zeros(n); Q = np.zeros((n, 6)); L = np.full((n, 5), np.nan); TQ = np.zeros(n)
        t0 = time.perf_counter()
        for k in range(n):
            ts = t0 + k / RATE
            while time.perf_counter() < ts:
                pass
            T[k] = time.perf_counter() - t0
            r.send(goals5[k], grip)
            Q[k] = r.q6()
            TQ[k] = time.perf_counter() - t0
            if k % 5 == 0:
                ld = r.bus.sync_read("Present_Load", normalize=False, num_retry=1)
                L[k] = [int(ld[j]) for j in JOINTS[:5]]
                if np.nanmax(np.abs(L[k])) > LOAD_MAX:
                    raise SafetyStop(f"load {L[k]} during {name}")
        np.savez(out / f"{name}.npz", t_send=T, t_read=TQ, goal=goals5, q=Q, load=L, grip=grip)
        lag = np.rad2deg(np.abs(goals5 - Q[:, :5])).max(0)
        print(f"  {name:28s} {n / RATE:5.1f} s  max |goal-q| per joint {np.round(lag, 1)} deg", flush=True)


def filt(targets, dt_step, base):
    """The deployment goal filter of HardwareRobot.act (1st-order pre-filter + critically damped 2nd order)."""
    h = 1.0 / RATE
    wn = 3.5 / max(dt_step, 0.05)
    x, v, y = base.copy(), np.zeros_like(base), base.copy()
    out = []
    for tg in targets:
        for _ in range(int(round(dt_step * RATE))):
            y = y + (tg - y) * min(1.0, 1.5 * wn * h)
            v = v + (wn * wn * (y - x) - 2 * wn * v) * h
            x = x + v * h
            out.append(x.copy())
    return np.array(out)


def tests_for(j, base0, rng, lo, hi):
    """{name: (T, 5) goal sequence} for joint j around base0 (joint j re-centred >= 13 deg inside its limits;
    each test ramps from base0 to that centre and back over 1 s)."""
    base = base0.copy()
    base[j] = np.clip(base0[j], lo[j] + 0.23, hi[j] - 0.23)
    ramp_in = np.linspace(base0, base, int(RATE))
    ramp_out = np.linspace(base, base0, int(RATE))
    return {k: np.vstack([ramp_in, g, ramp_out]) for k, g in _tests(j, base, rng).items()}


def _tests(j, base, rng):
    def seq(offsets_deg, hold_s):
        g = []
        for o in offsets_deg:
            q = base.copy(); q[j] += np.deg2rad(o)
            g += [q] * int(hold_s * RATE)
        return np.array(g)
    steps = seq([0, 1, 0, -1, 0, 3, 0, -3, 0, 8, 0, -8, 0], 1.2)
    fine = seq([0, 0.2, 0, -0.2, 0, 0.4, 0, -0.4, 0, 0.7, 0, -0.7, 0], 0.8)
    w = np.cumsum(rng.uniform(-4, 4, 60))                       # deg, 10 Hz targets
    w = np.clip(w - np.linspace(0, w[-1], 60), -10, 10)           # back near base at the end
    tg = np.repeat(base[None], 60, 0); tg[:, j] += np.deg2rad(w)
    walk_filt = filt(tg, 0.1, base)
    walk_jump = np.repeat(tg, int(0.1 * RATE), 0)
    tail = np.repeat(base[None], int(1.0 * RATE), 0)
    return {"steps": steps, "fine": fine, "walk_filt": np.vstack([walk_filt, tail]),
            "walk_jump": np.vstack([walk_jump, tail]), "walk_fast": np.vstack([walk_jump, tail])}


def check_goals(robot, goals, min_z=MIN_TCP_Z):
    lo, hi = robot.kin.lo, robot.kin.hi
    if (goals < lo + 0.02).any() or (goals > hi - 0.02).any():
        raise SystemExit("a goal is outside the joint limits")
    z = min(robot.kin.fk(g)[0][2] for g in goals[::10])
    if z < min_z:
        raise SystemExit(f"a goal brings the TCP to {z * 100:.1f} cm (< {min_z * 100:.0f} cm)")


def set_profile(robot, fast):
    for jn in JOINTS:
        robot.bus.write("Acceleration", jn, 254 if fast else robot.lim.accel)
        robot.bus.write("Goal_Velocity", jn, 0 if fast else robot.lim.goal_velocity)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", type=int, nargs="*", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = ROOT / "data/sysid" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print("Safety: nothing on the table under the arm; hand near the 12 V switch. Ctrl-C holds the pose.", flush=True)
    robot = HardwareRobot(require_calibration=False, viewpoint_agnostic=True, keep_rgb=False)
    robot.kinect.close()                                          # cameras are not needed
    temp = robot.bus.sync_read("Present_Temperature", normalize=False)
    volt = robot.bus.sync_read("Present_Voltage", normalize=False)
    regs = {}
    for reg in ["P_Coefficient", "D_Coefficient", "I_Coefficient", "Max_Torque_Limit", "Torque_Limit",
                "CW_Dead_Zone", "CCW_Dead_Zone", "Protection_Current", "Acceleration", "Goal_Velocity"]:
        try:
            regs[reg] = {k: int(v) for k, v in robot.bus.sync_read(reg, normalize=False).items()}
        except Exception as e:  # noqa: BLE001
            regs[reg] = repr(e)[:100]
    print("temperature", temp, "voltage (0.1 V)", volt, flush=True)
    if max(temp.values()) > TEMP_MAX - 10:
        raise SystemExit(f"servos too warm to start ({max(temp.values())} C): let them cool")
    meta = {"rate_hz": RATE, "table_dz": robot.table_dz, "temperature_start": temp, "voltage": volt,
            "registers": regs, "limits": vars(robot.lim), "joints": JOINTS, "tests": []}
    log = Logger(robot)
    ok = False
    try:
        input("Press Enter to move to the start pose (then raised to 12 cm above the table) ")
        home(robot)
        q0 = robot.q6()
        base = raised_pose(robot)
        n = int(np.ceil(np.max(np.abs(base - q0[:5])) / np.deg2rad(2.0))) + 1
        check_goals(robot, np.linspace(q0[:5], base, n), min_z=0.05)
        for k in range(1, n + 1):
            robot.send(q0[:5] + (base - q0[:5]) * k / n, 0.4)
            time.sleep(0.1)
        time.sleep(1.5)
        meta["base_q"] = base.tolist()
        for j in a.joints:
            if j == 5:                                            # gripper: open / close in air
                for name, gs in (("gripper_steps", [0.4, -0.1, 0.4, 0.15, 0.4, 0.0, 0.4]),):
                    for kk, gv in enumerate(gs):
                        log.run(np.repeat(base[None], int(1.2 * RATE), 0), gv, f"{name}_{kk}", out)
                meta["tests"].append("gripper")
                continue
            tests = tests_for(j, base, rng, robot.kin.lo, robot.kin.hi)
            for name, goals in tests.items():
                check_goals(robot, goals)
            for name, goals in tests.items():
                t_ = robot.bus.sync_read("Present_Temperature", normalize=False)
                if max(t_.values()) > TEMP_MAX:
                    raise SafetyStop(f"too warm: {t_}")
                set_profile(robot, name == "walk_fast")
                try:
                    log.run(goals, 0.4, f"{JOINTS[j]}_{name}", out)
                finally:
                    set_profile(robot, False)
                meta["tests"].append(f"{JOINTS[j]}_{name}")
                time.sleep(0.5)
        ok = True
    except (SafetyStop, KeyboardInterrupt) as e:
        print("[STOP]", repr(e), flush=True)
        robot.hold()
    finally:
        meta["temperature_end"] = robot.bus.sync_read("Present_Temperature", normalize=False)
        meta["complete"] = ok
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        rest_and_release(robot)
        robot.close()
        print("saved", out, flush=True)


if __name__ == "__main__":
    main()
