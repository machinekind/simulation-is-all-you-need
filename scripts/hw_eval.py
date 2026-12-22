"""Real-robot inference and calibration runner for SO-101 Jenga block stacking.

Stages:
  touchoff     slow table-height touch-off -> writes config/hw_offsets.yaml
  lowspeed     scripted Cartesian waypoints + gripper cycles (no blocks; safety check)
  pick_replace pick and lift a block with the grasp policy, then lower and release
  chain        grasp policy picks a block, then place policy (or --scripted-place) stacks it
  setup_base   grasp policy picks any block and places it at the stack center
  one_on_base  single-policy stacking run (2 blocks)
  three        single-policy stacking run (3 blocks)
  six          single-policy stacking run (6 blocks)

Examples:
  .venv/bin/python scripts/hw_eval.py touchoff
  .venv/bin/python scripts/hw_eval.py lowspeed --no-calibration-ok
  .venv/bin/python scripts/hw_eval.py chain --place-level 1
  scripts/run_tower.sh

Safety: Ctrl-C holds the current pose. The 12 V power switch is the hardware emergency stop.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import CONFIG, ROOT  # noqa: E402
from stacking.config import load as load_cfg  # noqa: E402
from stacking.hw import SERIAL, HardwareRobot, HwLimits, SafetyStop  # noqa: E402
from stacking.policy import load_jenga_policy  # noqa: E402
from stacking.recording import SessionWriter  # noqa: E402

DEFAULT_GRASP_CKPT = ROOT / "weights/jenga/grasp.pt"
DEFAULT_PLACE_CKPT = ROOT / "weights/jenga/place.pt"

LABELS = [
    "aligned_success", "stable_misaligned", "collapse", "drop",
    "timeout", "aborted_operator", "hardware_fault", "intervention",
]
N_TOTAL = {"one_on_base": 2, "three": 3, "six": 6, "pick_replace": 2}
HOME_Q = np.array([-0.696, -0.284, 0.383, 1.49, -2.224])
HOME_GRIP = 0.40
REST_Q = np.array([-0.018, -0.423, 1.662, -0.429, -1.643])
CONTACT_TCP_Z_REF = 0.0094


def home(robot: HardwareRobot, max_step_deg: float = 3.0):
    """Move smoothly to the start pose: lift clear of the table first, then interpolate joints."""
    robot.reset_controller()
    at_rest = np.rad2deg(np.abs(robot.q6()[:5] - REST_Q)).max() < 8.0
    for _ in range(0 if at_rest else 60):
        q = robot.q6()
        tcp, _ = robot.kin.fk(q[:5])
        if tcp[2] >= 0.07:
            break
        a = np.zeros(5, np.float32)
        a[2] = 0.5
        a[4] = 1.0
        robot.check_health()
        robot.act(a, q)
        time.sleep(robot.dt)
    q0 = robot.q6()
    n = int(np.ceil(np.max(np.abs(HOME_Q - q0[:5])) / np.deg2rad(max_step_deg))) + 1
    for k in range(1, n + 1):
        robot.check_health()
        robot.send(q0[:5] + (HOME_Q - q0[:5]) * k / n, HOME_GRIP)
        time.sleep(robot.dt)
    time.sleep(1.0)
    q = robot.q6()
    tcp, _ = robot.kin.fk(q[:5])
    print(
        f"home: TCP {np.round(tcp * 100, 1)} cm, joint error {np.rad2deg(np.abs(q[:5] - HOME_Q)).max():.1f} deg, "
        f"gripper {q[5]:.2f} rad",
        flush=True,
    )


def rest_and_release(robot: HardwareRobot, max_step_deg: float = 3.0) -> bool:
    """Smoothly fold to the resting pose on the table and disable servo torque."""
    try:
        q0 = robot.q6()
        n = int(np.ceil(np.max(np.abs(REST_Q - q0[:5])) / np.deg2rad(max_step_deg))) + 1
        for k in range(1, n + 1):
            robot.check_health(expect_contact=True)
            robot.send(q0[:5] + (REST_Q - q0[:5]) * k / n, q0[5])
            time.sleep(robot.dt)
        time.sleep(0.8)
        robot.bus.disable_torque()
        robot.released = True
        print("arm at rest on the table, torque OFF", flush=True)
        return True
    except SafetyStop as e:
        print(f"[REST] not moving the arm ({e}): holding -- support it and switch the 12 V off", flush=True)
        return False


def touchoff(robot: HardwareRobot, xy=None, step_m: float = 0.002, max_depth: float = -0.06):
    """Slow table touch-off below the start pose -> writes config/hw_offsets.yaml."""
    import yaml
    q = robot.q6()
    p0, R0 = robot.kin.fk(q[:5])
    yaw = robot.kin.raw_yaw(R0)
    xy = p0[:2] if xy is None else np.asarray(xy)
    base = robot.bus.sync_read("Present_Load", normalize=False)
    b = {j: abs(int(base[j])) for j in ("shoulder_lift", "elbow_flex")}
    z, seed, contact, lags = p0[2], q[:5], None, []
    while z > max_depth:
        z -= step_m
        qg, _ = robot.kin.ik([xy[0], xy[1], z], yaw, seed)
        robot.send(qg, 0.40)
        time.sleep(0.25)
        qm = robot.q6()
        pm, _ = robot.kin.fk(qm[:5])
        ld = robot.bus.sync_read("Present_Load", normalize=False)
        jump = max(abs(int(ld[j])) - b[j] for j in b)
        lag = pm[2] - z
        print(
            f"  cmd z {z * 100:6.2f} cm | measured {pm[2] * 100:6.2f} cm | lag {lag * 1000:4.1f} mm | load +{jump}",
            flush=True,
        )
        lags.append((lag, float(pm[2])))
        if lag > 0.004 or jump > 120:
            k = len(lags) - 1
            while k > 0 and lags[k - 1][0] > 0.0005:
                k -= 1
            contact = lags[k][1]
            break
        seed = qg
    for k in range(20):
        qg, _ = robot.kin.ik([xy[0], xy[1], (contact if contact is not None else z) + 0.002 * (k + 1)], yaw, seed)
        robot.send(qg, 0.40)
        seed = qg
        time.sleep(0.1)
    if contact is None:
        print("no contact detected down to", max_depth * 100, "cm -- nothing written")
        return None
    dz = CONTACT_TCP_Z_REF - (contact - robot.table_dz)
    (CONFIG / "hw_offsets.yaml").write_text(yaml.safe_dump({
        "table_dz_m": round(float(dz), 4),
        "contact_tcp_z_raw_m": round(float(contact - robot.table_dz), 4),
        "ref_contact_tcp_z_m": CONTACT_TCP_Z_REF,
        "xy_m": [round(float(v), 3) for v in xy],
        "measured": time.strftime("%Y-%m-%d %H:%M"),
        "how": "scripts/hw_eval.py touchoff",
    }))
    print(
        f"contact at raw TCP z {(contact - robot.table_dz) * 100:.2f} cm -> "
        f"table_dz {dz * 100:+.2f} cm written to config/hw_offsets.yaml"
    )
    return dz


def lift_check(robot: HardwareRobot) -> dict:
    """Proprioceptive lift detector: closed jaws stalled on a block with TCP raised >= 5 cm."""
    q = robot.q6()
    tcp, _ = robot.kin.fk(q[:5])
    closing = robot.ctrl.grip_frac < 0.5
    target = float(robot.ctrl.grip_rad())
    prev = getattr(robot, "_lift_prev_grip", None)
    robot._lift_prev_grip = float(q[5])
    settled = prev is not None and abs(q[5] - prev) < 0.01
    return {
        "tcp_z_cm": float(tcp[2] * 100),
        "grip_rad": float(q[5]),
        "grip_cmd_frac": float(robot.ctrl.grip_frac),
        "grip_target_rad": target,
        "jaws_on_object": bool(closing and settled and q[5] > target + 0.06 and q[5] > 0.0),
        "high_enough": bool(tcp[2] > 0.05),
    }


def lowspeed(robot: HardwareRobot, log: SessionWriter) -> dict:
    """Scripted Cartesian waypoints + gripper cycles to verify tracking and safety limits."""
    robot.reset_controller()
    wps = [(0.18, 0.0, 0.08), (0.22, 0.08, 0.06), (0.15, -0.08, 0.06), (0.185, 0.0, 0.09), (0.20, 0.0, 0.03)]
    errs = []
    for wp in wps:
        for k in range(60):
            q = robot.q6()
            tcp, _ = robot.kin.fk(q[:5])
            a = np.zeros(5, np.float32)
            a[:3] = np.clip((np.array(wp) - tcp) / robot.ctrl.max_dpos * 0.5, -0.5, 0.5)
            a[4] = 1.0 if (k // 20) % 2 == 0 else -1.0
            robot.check_health()
            qg, g = robot.act(a, q)
            errs.append(float(np.linalg.norm(robot.ctrl.p_cmd - tcp)))
            log.add({"q6": q, "action": a, "q_goal": np.append(qg, g), "t": time.time()})
            time.sleep(robot.dt)
    return {
        "tracking_err_mm_median": float(np.median(errs) * 1000),
        "tracking_err_mm_p95": float(np.percentile(errs, 95) * 1000),
    }


def _save_kinect_full(log: SessionWriter, raw, step: int):
    import cv2
    col = raw["frame"].get("color")
    if col is not None:
        d = log.dir / "rgb"
        d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / f"kinect_{step:04d}.jpg"), cv2.cvtColor(col, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def _trial_rec(obs, raw, a, qg, g, t_loop, t_sent, phase: int) -> dict:
    import cv2
    rec = {
        "depth_roi_m": raw["depth_roi_m"].astype(np.float32),
        "q6": raw["q6"],
        "action": np.asarray(a, np.float32),
        "q_goal": np.append(qg, g),
        "level": raw["level"],
        "frame_seq": raw["frame"]["depth_sequence"],
        "frame_wall_time": raw["frame"]["wall_time"],
        "t_obs": t_loop,
        "t_sent": t_sent,
        "obs_to_action_s": t_sent - raw["frame"]["wall_time"],
        "phase": phase,
        "tcp": raw["tcp"],
    }
    if "wrist" in obs:
        rec.update({
            "wrist_obs": obs["wrist"],
            "proprio": obs["proprio"],
            "goal": obs["goal"],
            "wrist_rgb_small": raw["wrist"]["rgb_small"],
            "wrist_age_s": raw["wrist"]["age_s"],
        })
    if raw["frame"].get("rgb_small") is not None:
        rec["kinect_rgb_small"] = cv2.resize(raw["frame"]["rgb_small"], (320, 180), interpolation=cv2.INTER_AREA)
    return rec


def policy_trial(
    robot: HardwareRobot,
    act,
    stage: str,
    log: SessionWriter,
    stack_c,
    stack_yaw: float,
    max_steps: int,
    slow: float = 1.0,
    ik_stop_m: float = 0.01,
):
    robot.reset_controller()
    n_total = N_TOTAL[stage]
    lift_only = stage == "pick_replace"
    events = []
    held = 0
    step = 0
    for step in range(max_steps):
        t_loop = time.time()
        obs, raw = robot.observe(stack_c, stack_yaw, n_total, lift_only)
        robot.check_health(expect_contact=False)
        a = act(obs)
        ramp = max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01)
        qg, g = robot.act(a, raw["q6"], duration=ramp)
        t_sent = time.time()
        if robot.ctrl.ik_err > ik_stop_m:
            raise SafetyStop(f"IK error {robot.ctrl.ik_err * 1000:.0f} mm: target unreachable")
        log.add(_trial_rec(obs, raw, a, qg, g, t_loop, t_sent, 0))
        _save_kinect_full(log, raw, step)
        if step % 5 == 0:
            print(
                f"{step:3d} TCP {np.round(raw['tcp'] * 100, 1)} cm grip {raw['q6'][5]:.2f} action {np.round(a, 2)}",
                flush=True,
            )
        lc = lift_check(robot)
        held = held + 1 if (lc["jaws_on_object"] and lc["high_enough"]) else 0
        if held >= 5:
            print(f"LIFT DETECTED (proprio) at step {step}: {lc}", flush=True)
            events.append({"lift_detected_step": step, **lc})
            break
        time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
    else:
        print("no lift detected within the step budget:", lift_check(robot), flush=True)
    if lift_only:
        for k in range(40):
            t_loop = time.time()
            obs, raw = robot.observe(stack_c, stack_yaw, n_total, lift_only)
            tcp = raw["tcp"]
            a = np.zeros(5, np.float32)
            a[2] = np.clip((0.012 - tcp[2]) / robot.ctrl.max_dpos * 0.5, -0.5, 0.5)
            a[4] = -1.0 if k < 30 else 1.0
            qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01))
            log.add(_trial_rec(obs, raw, a, qg, g, t_loop, time.time(), 1))
            _save_kinect_full(log, raw, step + 1 + k)
            time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
    return events


def scripted_place(robot: HardwareRobot, log: SessionWriter, xy, step0: int, z_carry: float = 0.07, slow: float = 1.0, phase: int = 3) -> int:
    """Carry the held block to `xy`, lower until contact, open, and lift clear."""
    def go(target, grip_open: bool, n_max: int, tol: float = 0.004, stop_on_contact: bool = False):
        nonlocal step0
        tcp = np.zeros(3)
        for _ in range(n_max):
            t_loop = time.time()
            q = robot.q6()
            tcp, _ = robot.kin.fk(q[:5])
            a = np.zeros(5, np.float32)
            d = (np.asarray(target) - robot.ctrl.p_cmd) / robot.ctrl.max_dpos
            a[:3] = np.clip(d, -0.6, 0.6)
            a[4] = 1.0 if grip_open else -1.0
            if stop_on_contact and robot.ctrl.p_cmd[2] < tcp[2] - 0.012:
                return "contact", tcp
            if np.linalg.norm(np.asarray(target) - tcp) < tol:
                return "reached", tcp
            obs, raw = robot.observe(np.array(xy), 0.0, 2, False)
            qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01))
            log.add(_trial_rec(obs, raw, a, qg, g, t_loop, time.time(), phase))
            _save_kinect_full(log, raw, step0)
            step0 += 1
            time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
        return "timeout", tcp

    robot.reset_controller()
    robot.ctrl.grip_binary = False
    robot.ctrl.grip_frac = 0.0
    q = robot.q6()
    tcp, _ = robot.kin.fk(q[:5])
    go([tcp[0], tcp[1], max(tcp[2], z_carry)], False, 40)
    r2 = go([xy[0], xy[1], z_carry], False, 80)
    r3, at = go([xy[0], xy[1], 0.004], False, 80, stop_on_contact=True)
    print(f"scripted place at {np.round(np.array(xy) * 100, 1)} cm: carry {r2[0]}, lower {r3} at TCP {np.round(at * 100, 1)} cm", flush=True)
    q = robot.q6()
    tcp, _ = robot.kin.fk(q[:5])
    go(tcp, True, 10)
    go([tcp[0], tcp[1], 0.08], True, 50)
    return step0


def chain_trial(
    robot: HardwareRobot,
    act_grasp,
    act_place,
    log: SessionWriter,
    stack_c,
    stack_yaw: float,
    grasp_steps: int = 120,
    place_steps: int = 200,
    slow: float = 1.0,
    ik_stop_m: float = 0.01,
    place_level: int = 1,
    scripted: bool = False,
):
    """Grasp and lift with the grasp policy, then place onto the tower with the place policy (or scripted)."""
    events = []

    def guard():
        if robot.ctrl.ik_err > ik_stop_m:
            raise SafetyStop(f"IK error {robot.ctrl.ik_err * 1000:.0f} mm: target unreachable")

    def configure(act):
        robot.ctrl.i_gain = getattr(act, "ctrl_i", 0.0)
        robot.ctrl.grip_binary = getattr(act, "grip", "absolute") == "binary"

    configure(act_grasp)
    robot.reset_controller()
    held, lifted = 0, False
    lift_xy = np.array([9.9, 9.9])
    step = 0
    for step in range(grasp_steps):
        t_loop = time.time()
        obs, raw = robot.observe(stack_c, stack_yaw, N_TOTAL["pick_replace"], True)
        robot.check_health(expect_contact=False)
        a = act_grasp(obs)
        qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01))
        guard()
        log.add(_trial_rec(obs, raw, a, qg, g, t_loop, time.time(), 0))
        _save_kinect_full(log, raw, step)
        if step % 5 == 0:
            print(f"A{step:3d} TCP {np.round(raw['tcp'] * 100, 1)} cm grip {raw['q6'][5]:.2f} action {np.round(a, 2)}", flush=True)
        lc = lift_check(robot)
        if raw["q6"][5] > 0.0 and robot.ctrl.grip_frac < 0.5 and raw["tcp"][2] < 0.03:
            lift_xy = np.asarray(raw["tcp"][:2]).copy()
        held = held + 1 if (lc["jaws_on_object"] and lc["high_enough"]) else 0
        if held >= 5:
            print(f"LIFT DETECTED at step {step}: {lc} -> handing over to place", flush=True)
            events.append({"lift_detected_step": step, **lc})
            lifted = True
            break
        time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
    if not lifted:
        print("no lift within the grasp budget: place phase skipped", flush=True)
        return events
    if place_level > 0 and np.hypot(*(lift_xy - stack_c)) < 0.035:
        print(
            f"picked the BASE block (lifted at {np.round(lift_xy * 100, 1)} cm, stack spot {np.round(stack_c * 100, 1)}): "
            "putting it back, no place attempt",
            flush=True,
        )
        events.append({"picked_base": True})
        scripted_place(robot, log, stack_c, step + 1, slow=slow)
        return events
    if scripted:
        scripted_place(robot, log, stack_c, step + 1, slow=slow)
        events.append({"scripted_place": True, "place_level": place_level})
        return events

    configure(act_place)
    robot.reset_controller()
    robot.ctrl.grip_frac = 0.0
    k0 = step + 1
    opened = 0
    for k in range(place_steps):
        t_loop = time.time()
        obs, raw = robot.observe(stack_c, stack_yaw, N_TOTAL["one_on_base"], False)
        obs["goal"] = obs["goal"].copy()
        obs["goal"][4] = place_level / 6.0
        robot.check_health(expect_contact=True)
        a = act_place(obs)
        qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01))
        guard()
        log.add(_trial_rec(obs, raw, a, qg, g, t_loop, time.time(), 2))
        _save_kinect_full(log, raw, k0 + k)
        if k % 5 == 0:
            print(f"B{k:3d} TCP {np.round(raw['tcp'] * 100, 1)} cm grip {raw['q6'][5]:.2f} action {np.round(a, 2)}", flush=True)
        opened = opened + 1 if raw["q6"][5] > 0.3 else 0
        if opened == 1:
            events.append({"release_step": k, "tcp": [float(v) for v in raw["tcp"]]})
            print(f"RELEASE at place step {k}, TCP {np.round(raw['tcp'] * 100, 1)} cm", flush=True)
        if opened >= 15:
            break
        time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
    return events


def main():
    ap = argparse.ArgumentParser(description="SO-101 Jenga block-stacking hardware runner")
    ap.add_argument(
        "stage",
        choices=["touchoff", "lowspeed", "pick_replace", "one_on_base", "three", "six", "chain", "setup_base"],
    )
    ap.add_argument("--port", default=SERIAL, help="SO-101 USB serial device path")
    ap.add_argument("--ckpt", default=str(DEFAULT_GRASP_CKPT), help="grasp policy weights (.pt)")
    ap.add_argument("--place-ckpt", default=str(DEFAULT_PLACE_CKPT), help="place policy weights (.pt) for chain stage")
    ap.add_argument("--steps", type=int, default=None, help="override step budget")
    ap.add_argument("--ik-stop-mm", type=float, default=10.0, help="safety stop threshold for IK residual (mm)")
    ap.add_argument("--slow", type=float, default=1.0, help="wall-time stretch per policy step")
    ap.add_argument("--no-home", action="store_true", help="skip homing before each trial")
    ap.add_argument("--kinect-blank", action="store_true", help="zero out the Kinect depth input")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--stack-yaw-deg", type=float, default=0.0)
    ap.add_argument("--no-calibration-ok", action="store_true", help="lowspeed only: allow nominal camera")
    ap.add_argument("--place-level", type=int, default=1, help="chain: blocks already on the stack spot (0 = table)")
    ap.add_argument("--scripted-place", action="store_true", help="chain: use scripted put-down instead of place policy")
    ap.add_argument("--end-home", action="store_true", help="park raised at home pose (torque on) instead of resting on table")
    ap.add_argument("--grip-velocity", type=int, default=None, help="override gripper Goal_Velocity register")
    ap.add_argument("--no-unmirror", action="store_true", help="keep Kinect crop mirrored as delivered by libfreenect2")
    ap.add_argument("--wall-guard", action="store_true", help="enable Kinect obstacle map and hw_workspace.yaml keep-out")
    ap.add_argument("--viewpoint-agnostic", action="store_true", help="use workspace_crop.yaml without full extrinsics")
    args = ap.parse_args()

    act = None
    act_place = None
    if args.stage not in ("lowspeed", "touchoff"):
        act = load_jenga_policy(args.ckpt)
        if args.stage == "chain" and not args.scripted_place:
            act_place = load_jenga_policy(args.place_ckpt)
            for k_ in ("da_px", "da_wrist_px", "wrist_rgb_px", "wrist_size", "n_hist"):
                if getattr(act_place, k_, None) != getattr(act, k_, None):
                    raise SystemExit(f"chain: grasp and place policies differ in {k_}")
        if args.kinect_blank:
            base_act = act

            def act(obs):  # noqa: F811
                return base_act({**obs, "depth": np.zeros_like(obs["depth"])})

            for attr in ("wrist_size", "da_px", "da_wrist_px", "wrist_rgb_px", "n_hist", "ctrl_i", "grip", "viewpoint_agnostic"):
                setattr(act, attr, getattr(base_act, attr))

    print("Safety: clear the workspace; keep a hand near the 12 V switch. Ctrl-C holds the pose.")
    if args.stage == "touchoff":
        robot = HardwareRobot(
            port=args.port,
            limits=HwLimits(),
            require_calibration=False,
            viewpoint_agnostic=True,
            use_offsets=False,
            use_kinect=False,
        )
        try:
            input("touch-off: make sure NOTHING is under the gripper at the start pose, press Enter ")
            home(robot)
            touchoff(robot)
        finally:
            rest_and_release(robot)
            robot.close(limp=False)
        return

    wide = bool(getattr(act, "viewpoint_agnostic", False)) if act is not None else False
    robot = HardwareRobot(
        port=args.port,
        limits=HwLimits(),
        require_calibration=not (args.stage == "lowspeed" and args.no_calibration_ok),
        viewpoint_agnostic=args.viewpoint_agnostic or wide,
        wrist_size=act.wrist_size if act is not None else 0,
        da_px=act.da_px if act is not None else 0,
        da_wrist_px=getattr(act, "da_wrist_px", None) if act is not None else None,
        wrist_rgb_px=getattr(act, "wrist_rgb_px", 128) if act is not None else 128,
        n_hist=getattr(act, "n_hist", 0) if act is not None else 0,
        obstacle_map=args.wall_guard,
        rig_keepout=args.wall_guard,
        unmirror=False if args.no_unmirror else None,
        use_kinect=(args.stage != "lowspeed"),
    )
    if args.grip_velocity is not None:
        robot.bus.write("Goal_Velocity", "gripper", int(args.grip_velocity))
    if act is not None:
        robot.ctrl.i_gain = getattr(act, "ctrl_i", 0.0)
        robot.ctrl.grip_binary = getattr(act, "grip", "absolute") == "binary"

    task = load_cfg("jenga_runtime")
    stack_c = np.array(task["workspace"]["stack_region"]["center"])
    root = ROOT / "data" / "hw_eval"
    results = []
    try:
        for trial in range(args.trials):
            input(f"[{args.stage} trial {trial + 1}/{args.trials}] set up the scene, press Enter to start ")
            log = SessionWriter(
                f"runs/{args.stage}",
                f"trial{trial:03d}",
                {"stage": args.stage, "ckpt": args.ckpt, "kinect": robot.kinect.info if robot.kinect else {}},
                root=root,
            )
            outcome, err = None, None
            t0 = time.time()
            try:
                if args.stage == "lowspeed":
                    print(lowspeed(robot, log))
                elif args.stage == "setup_base":
                    if not args.no_home:
                        home(robot)
                    robot.reset_controller()
                    held, ok, step = 0, False, 0
                    for step in range(120):
                        t_loop = time.time()
                        obs, raw = robot.observe(stack_c, 0.0, N_TOTAL["pick_replace"], True)
                        robot.check_health(expect_contact=False)
                        a = act(obs)
                        qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt - (time.time() - t_loop) - 0.01))
                        log.add(_trial_rec(obs, raw, a, qg, g, t_loop, time.time(), 0))
                        _save_kinect_full(log, raw, step)
                        lc = lift_check(robot)
                        held = held + 1 if (lc["jaws_on_object"] and lc["high_enough"]) else 0
                        if held >= 5:
                            ok = True
                            break
                        time.sleep(max(0.0, robot.dt - (time.time() - t_loop)))
                    print("setup: lift", "OK" if ok else "FAILED", flush=True)
                    if ok:
                        scripted_place(robot, log, stack_c, step + 1)
                elif args.stage == "chain":
                    if not args.no_home:
                        home(robot)
                    ev = chain_trial(
                        robot,
                        act,
                        act_place,
                        log,
                        stack_c,
                        np.deg2rad(args.stack_yaw_deg),
                        slow=args.slow,
                        ik_stop_m=args.ik_stop_mm / 1000,
                        place_level=args.place_level,
                        scripted=args.scripted_place,
                    )
                    print("chain events:", ev, flush=True)
                else:
                    max_steps = (
                        task["episode"]["max_steps_per_block"] * max(1, N_TOTAL[args.stage] - 1)
                        if args.stage != "pick_replace"
                        else 80
                    )
                    max_steps = args.steps or max_steps
                    if not args.no_home:
                        home(robot)
                    policy_trial(
                        robot,
                        act,
                        args.stage,
                        log,
                        stack_c,
                        np.deg2rad(args.stack_yaw_deg),
                        max_steps,
                        slow=args.slow,
                        ik_stop_m=args.ik_stop_mm / 1000,
                    )
            except SafetyStop as e:
                err = str(e)
                robot.stop(err)
                robot.stopped = False
            except KeyboardInterrupt:
                err = "operator stop"
                robot.stop(err)
                robot.stopped = False
            print("Outcome labels:", ", ".join(f"{i}={l}" for i, l in enumerate(LABELS)))
            while outcome is None:
                try:
                    outcome = LABELS[int(input("label (Enter for 0=aligned_success): ") or 0)]
                except (ValueError, IndexError):
                    pass
            raw_int = input("operator interventions (0 if none): ").strip()
            interventions = int(raw_int) if raw_int.isdigit() else 0
            notes = input("notes: ")
            rec = {
                "trial": trial,
                "stage": args.stage,
                "outcome": outcome,
                "safety_stop": err,
                "interventions": interventions,
                "duration_s": time.time() - t0,
                "notes": notes,
            }
            log.close(result=rec)
            results.append(rec)
    finally:
        robot.stopped = False
        ended_home = False
        if args.end_home and not getattr(robot, "released", False):
            try:
                home(robot)
                ended_home = True
                print("ended at the start pose, torque ON (--end-home)", flush=True)
            except SafetyStop as e:
                print(f"[end-home] refused ({e}); folding to rest instead", flush=True)
        if not ended_home:
            rest_and_release(robot)
        robot.close(limp=False)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
