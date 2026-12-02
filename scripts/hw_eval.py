"""Staged real-robot evaluation (never trains on hardware). Run each stage only after the previous one is clean.

  stage        what                                                    policy
  lowspeed     scripted waypoints + gripper cycles, no block            none (controller + safety check)
  pick_replace grasp + lift a block (lift policy), then a scripted       lift-task policy
               lower-and-release at the same spot
  one_on_base  one block onto a hand-placed base in the stack region     depth policy, n_total=2
  three        three separated blocks -> one tower                       depth policy, n_total=3
  six          six separated blocks -> one tower                         depth policy, n_total=6

  .venv/bin/python scripts/hw_eval.py lowspeed
  .venv/bin/python scripts/hw_eval.py one_on_base --ckpt runs/depth_full_s0/latest.pt            # pilot trials
  .venv/bin/python scripts/hw_eval.py one_on_base --ckpt ... --heldout                          # needs FROZEN.json

Every trial logs depth ROI, joints, actions, joint goals, timestamps, obs->action latency and safety events to
data/hw_eval/<pilot|heldout>/<stage>/<trial>/, plus downscaled RGB for the human reviewer (never the policy).
After each trial the operator labels the outcome from direct observation / the video, NOT from the policy's
perception: aligned_success | stable_misaligned | collapse | drop | timeout | aborted_operator |
hardware_fault | intervention. Use scripts/hw_report.py for counts and confidence intervals.
Safety: see stacking/hw.py. Ctrl-C at any time holds the pose. The 12 V switch is the hard stop.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402
from stacking.hw import HardwareRobot, HwLimits, SafetyStop  # noqa: E402
from stacking.recording import SessionWriter  # noqa: E402

LABELS = ["aligned_success", "stable_misaligned", "collapse", "drop", "timeout", "aborted_operator",
          "hardware_fault", "intervention"]
V3_GOAL = False   # set in main() when the checkpoint was trained on task_v3 (goal level / n_total from --place-level)
N_TOTAL = {"probe": 2, "one_on_base": 2, "three": 3, "six": 6, "pick_replace": 2}   # stage-1 training: 2 blocks
HOME_Q = np.array([-0.696, -0.284, 0.383, 1.49, -2.224])   # mean start pose of training episodes (TCP 16, 9.7, 6.8 cm)
HOME_GRIP = 0.40                                          # open


def home(robot: HardwareRobot, max_step_deg=3.0):
    """Scripted, proprio-only move to the training start pose: straight up to 7 cm first (clear of the blocks),
    then a joint-space interpolation at <= max_step_deg per 0.1 s. Load / temperature checked every step."""
    robot.reset_controller()
    at_rest = np.rad2deg(np.abs(robot.q6()[:5] - REST_Q)).max() < 8.0
    # From the folded rest pose skip the straight-up lift (user-approved 2026-11-30): it runs through robot.act(),
    # whose CAD self-collision check reads the folded pose as wrist-on-shoulder; the joint move below is the reverse
    # of rest_and_release()'s path. Policy steps keep the self-collision check.
    for k in range(0 if at_rest else 60):
        q = robot.q6()
        tcp, _ = robot.kin.fk(q[:5])
        if tcp[2] >= 0.07:
            break
        a = np.zeros(5, np.float32)
        a[2] = 0.5
        a[4] = 1.0                                     # open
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
    print(f"home: TCP {np.round(tcp * 100, 1)} cm, joint error {np.rad2deg(np.abs(q[:5] - HOME_Q)).max():.1f} deg, "
          f"gripper {q[5]:.2f} rad", flush=True)


REST_Q = np.array([-0.018, -0.423, 1.662, -0.429, -1.643])   # folded on the table (the arm's resting pose)


def rest_and_release(robot: HardwareRobot, max_step_deg=3.0):
    """End of a session: straight up 3 cm if low, slow joint move to the folded rest pose, then torque OFF -- the
    servos only work during trials (holding a pose for an hour overheated the elbow / wrist). If a servo is already
    too hot to move, keep holding and ask for the 12 V switch."""
    try:
        q0 = robot.q6()
        n = int(np.ceil(np.max(np.abs(REST_Q - q0[:5])) / np.deg2rad(max_step_deg))) + 1
        for k in range(1, n + 1):
            robot.check_health(expect_contact=True)          # temperature still checked; contact expected at the end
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


SIM_CONTACT_TCP_Z = 0.0094   # sim: open vertical gripper touches the table with the TCP at this height (m)


def touchoff(robot: HardwareRobot, xy=None, step_m=0.002, max_depth=-0.06):
    """Slow, proprio-only table touch-off below the start pose (nothing under the gripper!). Descends with direct
    IK (bypassing the workspace clip) 2 mm per step until the joints stop following or shoulder/elbow load jumps,
    then retracts 4 cm. Writes config/hw_offsets.yaml: table_dz_m = sim contact height - measured contact height."""
    import yaml
    from stacking import CONFIG
    q = robot.q6()
    p0, R0 = robot.kin.fk(q[:5])
    yaw = robot.kin.raw_yaw(R0)
    xy = p0[:2] if xy is None else np.asarray(xy)
    base = robot.bus.sync_read("Present_Load", normalize=False)
    b = {j: abs(int(base[j])) for j in ("shoulder_lift", "elbow_flex")}
    z, seed, contact, lags = p0[2], q[:5], None, []
    while z > max_depth:
        z -= step_m
        qg, err = robot.kin.ik([xy[0], xy[1], z], yaw, seed)
        robot.send(qg, 0.40)
        time.sleep(0.25)
        qm = robot.q6()
        pm, _ = robot.kin.fk(qm[:5])
        ld = robot.bus.sync_read("Present_Load", normalize=False)
        jump = max(abs(int(ld[j])) - b[j] for j in b)
        lag = pm[2] - z
        print(f"  cmd z {z * 100:6.2f} cm | measured {pm[2] * 100:6.2f} cm | lag {lag * 1000:4.1f} mm | load +{jump}", flush=True)
        lags.append((lag, float(pm[2])))
        if lag > 0.004 or jump > 120:
            # contact = ONSET of the lag (first of the rising run above 0.5 mm), not where it got large: past the
            # onset the servos are just pressing into the table (compliance), ~6 mm deeper on this arm
            k = len(lags) - 1
            while k > 0 and lags[k - 1][0] > 0.0005:
                k -= 1
            contact = lags[k][1]
            break
        seed = qg
    for k in range(20):                                   # retract straight up 4 cm
        qg, _ = robot.kin.ik([xy[0], xy[1], (contact if contact is not None else z) + 0.002 * (k + 1)], yaw, seed)
        robot.send(qg, 0.40); seed = qg; time.sleep(0.1)
    if contact is None:
        print("no contact detected down to", max_depth * 100, "cm -- nothing written")
        return None
    dz = SIM_CONTACT_TCP_Z - (contact - robot.table_dz)      # in the RAW (unshifted) frame
    (CONFIG / "hw_offsets.yaml").write_text(yaml.safe_dump({
        "table_dz_m": round(float(dz), 4), "contact_tcp_z_raw_m": round(float(contact - robot.table_dz), 4),
        "sim_contact_tcp_z_m": SIM_CONTACT_TCP_Z, "xy_m": [round(float(v), 3) for v in xy],
        "measured": time.strftime("%Y-%m-%d %H:%M"), "how": "scripts/hw_eval.py touchoff"}))
    print(f"contact at raw TCP z {(contact - robot.table_dz) * 100:.2f} cm; sim contact {SIM_CONTACT_TCP_Z * 100:.2f} cm "
          f"-> table_dz {dz * 100:+.2f} cm written to config/hw_offsets.yaml")
    return dz


def lift_check(robot: HardwareRobot):
    """Proprio-only success hint (the operator's label is the real outcome): jaws stopped on something and the
    TCP is high enough that a block in them is >= 4 cm above the table."""
    q = robot.q6()
    tcp, _ = robot.kin.fk(q[:5])
    closing = robot.ctrl.grip_frac < 0.5                 # gripper COMMANDED closed ...
    # ... but stopped clearly short of the COMMANDED jaw angle and no longer moving. (Comparing with a fixed 0.05 rad
    # fired on 2026-11-29: in "absolute" grip mode a mild close command targets ~+0.1 rad, so empty jaws that had
    # simply reached their target in mid-air counted as "on an object" and the put-down script took over.)
    target = float(robot.ctrl.grip_rad())
    prev = getattr(robot, "_lift_prev_grip", None)
    robot._lift_prev_grip = float(q[5])
    settled = prev is not None and abs(q[5] - prev) < 0.01
    return {"tcp_z_cm": float(tcp[2] * 100), "grip_rad": float(q[5]), "grip_cmd_frac": float(robot.ctrl.grip_frac),
            "grip_target_rad": target,
            "jaws_on_object": bool(closing and settled and q[5] > target + 0.06 and q[5] > 0.0),
            "high_enough": bool(tcp[2] > 0.05)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_frozen(ckpt):
    frozen = Path(ckpt).parent / "FROZEN.json"
    if not frozen.exists():
        raise SystemExit("held-out evaluation needs a frozen policy: run scripts/freeze.py first")
    fz = json.loads(frozen.read_text())
    if fz["ckpt_sha256"] != sha(ckpt):
        raise SystemExit("checkpoint changed since freezing")
    for f, h in fz["configs"].items():
        if sha(ROOT / f) != h:
            raise SystemExit(f"{f} changed since freezing")
    return fz


def load_policy(ckpt):
    import torch
    from stacking.env import StackingEnv
    from stacking.ppo import ActorCritic
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if ck["args"]["obs"] != "depth":
        raise SystemExit("only depth policies may run on hardware (state policies use simulator state)")
    ca = ck["args"]
    probe = StackingEnv(stage=5, obs_mode="depth", rand="none", viewpoint=ca.get("viewpoint", "fixed"),
                        n_views=ca.get("views", 1), wrist=ca.get("wrist", False), da=bool(ca.get("da", False)),
                        hist=int(ca.get("hist", 0) or 0))
    m = ActorCritic(probe.observation_space, 5, "depth", priv_fade=ca.get("priv_fade", False), enc=ca.get("enc", "cnn"),
                    aux=ca.get("aux", "v1"), pretrained=False)   # block state blanked (no "pf" in obs)
    m.load_state_dict(ck["model"])
    m.eval()
    wrist_size = probe.observation_space["wrist"].shape[-1] if "wrist" in probe.observation_space.spaces else 0

    def act(obs):
        with torch.no_grad():
            return m.dist({k: torch.as_tensor(v)[None] for k, v in obs.items()}).mean[0].numpy()

    def diag(obs):
        """What the encoders' geometry heads read from the images (diagnostic only; heads unused by the actor).
        kinect_block_rel_tcp_m: nearest block minus TCP, robot frame. wrist_block_m: nearest block in the gripper
        frame. Both are what pretraining / the aux losses supervised in simulation."""
        out = {}
        with torch.no_grad():
            o = {k: torch.as_tensor(v)[None] for k, v in obs.items()}
            if getattr(m, "aux", "v1") == "v2":
                nm = m.norms["priv"]
                z = m.encoder(o["depth"])
                p = m.geo(torch.cat([z, m.norms["cam"](o["cam"])], -1))[0]
                p = p * torch.sqrt(nm.var[m.geo_idx] + 1e-8) + nm.mean[m.geo_idx]
                out["kinect_block_rel_tcp_m"] = (p[:3] / 10).numpy()             # priv stores metres x10
                if m.has_wrist and "wrist" in o:
                    w = m.wrist_geo(m.wrist_encoder(o["wrist"]))[0].numpy()
                    out["wrist_block_m"] = w[:3] / 10
                    out["wrist_support_m"] = w[5:8] / 10 if len(w) >= 8 else None
            out["action"] = m.dist(o).mean[0].numpy()
        return out
    act.diag, act.wrist_size = diag, wrist_size
    act.n_hist = int(ca.get("hist", 0) or 0)
    act.ctrl_i = float(ca.get("ctrl_i", 0.0) or 0.0)   # controller integral gain the policy was trained with
    act.grip = ca.get("grip", "absolute") or "absolute"   # "binary": open/close switch with a fixed squeeze
    act.servo = ca.get("servo", "legacy")        # "sysid": trained on the identified servo speed -> run at --slow 1
    act.da_px = int(ca.get("da_px", 266)) if ca.get("da") else 0
    act.da_wrist_px = ca.get("da_wrist_px") or None
    act.wrist_rgb_px = int(probe.observation_space["wrist_rgb"].shape[-1]) if "wrist_rgb" in probe.observation_space.spaces else 128
    return act


def lowspeed(robot: HardwareRobot, log: SessionWriter):
    """Scripted Cartesian waypoints with gripper cycles; measures tracking error (fits controller randomization)."""
    robot.reset_controller()
    wps = [(0.18, 0.0, 0.08), (0.22, 0.08, 0.06), (0.15, -0.08, 0.06), (0.185, 0.0, 0.09), (0.20, 0.0, 0.03)]
    errs = []
    for wp in wps:
        for k in range(60):
            q = robot.q6()
            tcp, _ = robot.kin.fk(q[:5])
            a = np.zeros(5, np.float32)
            a[:3] = np.clip((np.array(wp) - tcp) / robot.ctrl.max_dpos * 0.5, -0.5, 0.5)   # half speed
            a[4] = 1.0 if (k // 20) % 2 == 0 else -1.0
            robot.check_health()
            qg, g = robot.act(a, q)
            errs.append(float(np.linalg.norm(robot.ctrl.p_cmd - tcp)))
            log.add({"q6": q, "action": a, "q_goal": np.append(qg, g), "t": time.time()})
            time.sleep(robot.dt)
    return {"tracking_err_mm_median": float(np.median(errs) * 1000), "tracking_err_mm_p95": float(np.percentile(errs, 95) * 1000)}


def probe(robot: HardwareRobot, act, log: SessionWriter, stack_c, steps=60, n_total=1, lift_only=True):
    """DRY RUN: torque on, holding the pose, NOTHING sent to the motors. Logs every policy input, the action the
    policy would take and what its geometry heads read, for comparison with the same scene in simulation."""
    robot.reset_controller()
    rows = []
    for step in range(steps):
        t0 = time.time()
        obs, raw = robot.observe(stack_c, 0.0, n_total, lift_only)
        d = act.diag(obs)
        tcp = raw["tcp"]
        line = f"{step:3d} action {np.round(d['action'], 2)}"
        if "kinect_block_rel_tcp_m" in d:
            kb = d["kinect_block_rel_tcp_m"]
            line += f" | Kinect head: block at TCP{'+' if True else ''}{np.round(kb * 100, 1)} cm -> robot {np.round((tcp + kb) * 100, 1)} cm"
        if "wrist_block_m" in d:
            line += f" | wrist head: block (gripper frame) {np.round(d['wrist_block_m'] * 100, 1)} cm"
        if step % 5 == 0:
            print(line, flush=True)
        rec = {k: v for k, v in obs.items()}
        rec.update({"tcp": tcp, "q6": raw["q6"], "t": t0, **{f"diag_{k}": v for k, v in d.items() if v is not None}})
        if "wrist" in raw:
            rec["wrist_rgb_small"] = raw["wrist"]["rgb_small"]
            rec["wrist_age_s"] = raw["wrist"]["age_s"]
        rec["depth_roi_m"] = raw["depth_roi_m"].astype(np.float32)
        for k_ in ("kinect_rgb", "depth_raw_obs"):
            if k_ in raw:
                rec[k_] = raw[k_]
        rows.append(rec)
        time.sleep(max(0.0, robot.dt - (time.time() - t0)))
    out = log.dir / "probe.npz"
    np.savez_compressed(out, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    print("saved", out)
    return rows


def _save_kinect_full(log: SessionWriter, raw, step: int):
    """Full-resolution Kinect colour (1920x1080 JPEG) for every step -- human review only, never a policy input."""
    import cv2
    col = raw["frame"].get("color")
    if col is not None:
        d = log.dir / "rgb"
        d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / f"kinect_{step:04d}.jpg"), cv2.cvtColor(col, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def _trial_rec(act, obs, raw, a, qg, g, t_loop, t_sent, phase):
    """One logged step (phase 0 = policy, 1 = scripted lower-and-release). Same keys every step so the per-trial
    video (reports/videos) covers the whole trial, release included."""
    import cv2
    rec = {"depth_roi_m": raw["depth_roi_m"].astype(np.float32), "q6": raw["q6"], "action": np.asarray(a, np.float32),
           "q_goal": np.append(qg, g), "level": raw["level"], "frame_seq": raw["frame"]["depth_sequence"],
           "frame_wall_time": raw["frame"]["wall_time"], "t_obs": t_loop, "t_sent": t_sent,
           "obs_to_action_s": t_sent - raw["frame"]["wall_time"], "phase": phase, "tcp": raw["tcp"]}
    if "wrist" in obs:
        d = act.diag(obs)
        rec.update({"wrist_obs": obs["wrist"], "proprio": obs["proprio"], "goal": obs["goal"],
                    "wrist_rgb_small": raw["wrist"]["rgb_small"], "wrist_age_s": raw["wrist"]["age_s"],
                    "diag_wrist_block_m": d["wrist_block_m"]})
    if raw["frame"].get("rgb_small") is not None:      # Kinect colour, for the human reviewer only
        rec["kinect_rgb_small"] = cv2.resize(raw["frame"]["rgb_small"], (320, 180), interpolation=cv2.INTER_AREA)
    return rec


def policy_trial(robot: HardwareRobot, act, stage, log: SessionWriter, stack_c, stack_yaw, max_steps, slow=1.0,
                 ik_stop_m=0.01):
    robot.reset_controller()
    n_total = N_TOTAL[stage]
    lift_only = stage == "pick_replace"
    events = []
    held = 0
    for step in range(max_steps):
        t_loop = time.time()
        obs, raw = robot.observe(stack_c, stack_yaw, n_total, lift_only)
        robot.check_health(expect_contact=False)
        a = act(obs)
        # smooth: ramp this step's goal over the rest of the step period instead of jump-then-sleep
        ramp = max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01)
        qg, g = robot.act(a, raw["q6"], duration=ramp)
        t_sent = time.time()
        # self-collision with the base / shoulder: CAD check inside robot.act() (HardwareRobot.check_self_collision)
        if robot.ctrl.ik_err > ik_stop_m:      # the controller clamps like sim; this only stops gross misses
            raise SafetyStop(f"IK error {robot.ctrl.ik_err * 1000:.0f} mm: target unreachable")
        log.add(_trial_rec(act, obs, raw, a, qg, g, t_loop, t_sent, 0))
        _save_kinect_full(log, raw, step)
        if step % 5 == 0:
            print(f"{step:3d} TCP {np.round(raw['tcp'] * 100, 1)} cm grip {raw['q6'][5]:.2f} action {np.round(a, 2)}",
                  flush=True)
        lc = lift_check(robot)
        held = held + 1 if (lc["jaws_on_object"] and lc["high_enough"]) else 0
        if held >= 5:  # noqa
            print(f"LIFT DETECTED (proprio) at step {step}: {lc}", flush=True)
            events.append({"lift_detected_step": step, **lc})
            break
        # slow > 1: same motion per step (servos settle between steps, quasi-static like sim), more wall time.
        # The proprio velocity term still uses the nominal dt, so the policy's inputs keep their training scale.
        time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
    else:
        print("no lift detected within the step budget:", lift_check(robot), flush=True)
    if lift_only:                                     # scripted, proprio-only: lower back down and release
        for k in range(40):
            t_loop = time.time()
            obs, raw = robot.observe(stack_c, stack_yaw, n_total, lift_only)     # for the log / video only
            tcp = raw["tcp"]
            a = np.zeros(5, np.float32)
            a[2] = np.clip((0.012 - tcp[2]) / robot.ctrl.max_dpos * 0.5, -0.5, 0.5)
            a[4] = -1.0 if k < 30 else 1.0
            qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01))
            log.add(_trial_rec(act, obs, raw, a, qg, g, t_loop, time.time(), 1))
            _save_kinect_full(log, raw, step + 1 + k)
            time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
    return events


def scripted_place(robot: HardwareRobot, act, log: SessionWriter, xy, step0, z_carry=0.07, slow=1.0, phase=3):
    """Scripted (proprio-only) carry of the HELD block to xy, lower until it touches down, open, rise. Used to set up
    the base block at the stack spot and to put a wrongly picked base back. Same safety path as the policy (box limits,
    obstacle/contact checks in robot.act); stops lowering when the joints stop following (block or jaw on a surface)."""
    def go(target, grip_open, n_max, tol=0.004, stop_on_contact=False):
        nonlocal step0
        for _ in range(n_max):
            t_loop = time.time()
            q = robot.q6()
            tcp, _ = robot.kin.fk(q[:5])
            a = np.zeros(5, np.float32)
            d = (np.asarray(target) - robot.ctrl.p_cmd) / robot.ctrl.max_dpos
            a[:3] = np.clip(d, -0.6, 0.6)
            a[4] = 1.0 if grip_open else -1.0
            if stop_on_contact and robot.ctrl.p_cmd[2] < tcp[2] - 0.012:   # commanded well below where it stopped
                return "contact", tcp
            if np.linalg.norm(np.asarray(target) - tcp) < tol:
                return "reached", tcp
            obs, raw = robot.observe(np.array(xy), 0.0, 2, False)
            qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01))
            log.add(_trial_rec(act, obs, raw, a, qg, g, t_loop, time.time(), phase))
            _save_kinect_full(log, raw, step0)
            step0 += 1
            time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
        return "timeout", tcp
    robot.reset_controller()
    robot.ctrl.grip_binary = False
    robot.ctrl.grip_frac = 0.0
    q = robot.q6(); tcp, _ = robot.kin.fk(q[:5])
    r1 = go([tcp[0], tcp[1], max(tcp[2], z_carry)], False, 40)
    r2 = go([xy[0], xy[1], z_carry], False, 80)
    r3, at = go([xy[0], xy[1], 0.004], False, 80, stop_on_contact=True)
    print(f"scripted place at {np.round(np.array(xy) * 100, 1)} cm: carry {r2[0]}, lower {r3} at TCP {np.round(at * 100, 1)} cm", flush=True)
    q = robot.q6(); tcp, _ = robot.kin.fk(q[:5])
    go(tcp, True, 10)                                   # open in place
    go([tcp[0], tcp[1], 0.08], True, 50)                # rise clear
    return step0


def chain_trial(robot: HardwareRobot, act_grasp, act_place, log: SessionWriter, stack_c, stack_yaw, grasp_steps=120,
                place_steps=200, slow=1.0, ik_stop_m=0.01, place_level=1, scripted=False):
    """Stage-1 policy grasps and lifts (until a confirmed lift), then the stage-2 policy takes over WITH the block in
    the gripper and must carry it over the base block and release it -- the placing skill tested on its own, as in
    the simulator's in-hand ('reverse') starts. Phases in the log: 0 = grasp policy, 2 = place policy."""
    events = []

    def guard(raw):                          # self-collision: CAD check inside robot.act()
        if robot.ctrl.ik_err > ik_stop_m:
            raise SafetyStop(f"IK error {robot.ctrl.ik_err * 1000:.0f} mm: target unreachable")

    def configure(act):
        robot.ctrl.i_gain = getattr(act, "ctrl_i", 0.0)
        robot.ctrl.grip_binary = getattr(act, "grip", "absolute") == "binary"

    # -- phase A: grasp + lift with the stage-1 policy
    configure(act_grasp)
    robot.reset_controller()
    held, lifted = 0, False
    lift_xy = np.array([9.9, 9.9])
    for step in range(grasp_steps):
        t_loop = time.time()
        obs, raw = robot.observe(stack_c, stack_yaw, N_TOTAL["pick_replace"], True)
        if V3_GOAL:                                  # task_v3 stage 1 also sees the tower level it will build on
            obs["goal"] = obs["goal"].copy()
            obs["goal"][4], obs["goal"][5] = place_level / 6.0, (place_level + 1) / 6.0
        robot.check_health(expect_contact=False)
        a = act_grasp(obs)
        qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01))
        guard(raw)
        log.add(_trial_rec(act_grasp, obs, raw, a, qg, g, t_loop, time.time(), 0))
        _save_kinect_full(log, raw, step)
        if step % 5 == 0:
            print(f"A{step:3d} TCP {np.round(raw['tcp'] * 100, 1)} cm grip {raw['q6'][5]:.2f} action {np.round(a, 2)}", flush=True)
        lc = lift_check(robot)
        if raw["q6"][5] > 0.0 and robot.ctrl.grip_frac < 0.5 and raw["tcp"][2] < 0.03:
            lift_xy = np.asarray(raw["tcp"][:2]).copy()        # where the jaws closed on the block
        held = held + 1 if (lc["jaws_on_object"] and lc["high_enough"]) else 0
        if held >= 5:
            print(f"LIFT DETECTED at step {step}: {lc} -> handing over to the place policy", flush=True)
            events.append({"lift_detected_step": step, **lc})
            lifted = True
            break
        time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
    if not lifted:
        print("no lift within the grasp budget: place phase skipped", flush=True)
        return events
    tcp_now = robot.kin.fk(robot.q6()[:5])[0]
    if place_level > 0 and np.hypot(*(lift_xy - stack_c)) < 0.035:
        print(f"picked the BASE block (lifted at {np.round(lift_xy * 100, 1)} cm, stack spot {np.round(stack_c * 100, 1)}): "
              "putting it back, no place attempt", flush=True)
        events.append({"picked_base": True})
        scripted_place(robot, act_grasp, log, stack_c, step + 1, slow=slow)
        return events
    if scripted:                                     # learned grasp + SCRIPTED put-down at the stack spot
        scripted_place(robot, act_grasp, log, stack_c, step + 1, slow=slow)
        events.append({"scripted_place": True, "place_level": place_level})
        return events
    # -- handover: same arm state; the place policy's controller settings; gripper stays closed on the block
    configure(act_place)
    robot.reset_controller()
    robot.ctrl.grip_frac = 0.0                       # closed (reset_controller assumes an open gripper)
    k0 = step + 1
    opened = 0
    for k in range(place_steps):
        t_loop = time.time()
        obs, raw = robot.observe(stack_c, stack_yaw, N_TOTAL["one_on_base"], False)
        obs["goal"] = obs["goal"].copy()
        obs["goal"][4] = place_level / 6.0           # blocks already on the stack spot (0 = empty: put it on the table)
        if V3_GOAL:                                  # task_v3 training goal: n_total = tower + the block in play
            obs["goal"][5] = (place_level + 1) / 6.0
        robot.check_health(expect_contact=True)
        a = act_place(obs)
        qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt * slow - (time.time() - t_loop) - 0.01))
        guard(raw)
        log.add(_trial_rec(act_place, obs, raw, a, qg, g, t_loop, time.time(), 2))
        _save_kinect_full(log, raw, k0 + k)
        if k % 5 == 0:
            print(f"B{k:3d} TCP {np.round(raw['tcp'] * 100, 1)} cm grip {raw['q6'][5]:.2f} action {np.round(a, 2)}", flush=True)
        opened = opened + 1 if raw["q6"][5] > 0.3 else 0
        if opened == 1:
            events.append({"release_step": k, "tcp": [float(v) for v in raw["tcp"]]})
            print(f"RELEASE at place step {k}, TCP {np.round(raw['tcp'] * 100, 1)} cm", flush=True)
        if opened >= 15:                             # released and backed off for 1.5 s: done
            break
        time.sleep(max(0.0, robot.dt * slow - (time.time() - t_loop)))
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["probe", "touchoff", "lowspeed", "pick_replace", "one_on_base", "three", "six", "chain", "setup_base"],
                    help="probe = dry run of the pick_replace policy: sensors + policy live, no motion")
    ap.add_argument("--steps", type=int, default=None, help="override the policy step budget")
    ap.add_argument("--ik-stop-mm", type=float, default=10.0,
                    help="safety stop when the IK residual exceeds this (operator-approved 30 mm for the 2026-11-27 series)")
    ap.add_argument("--slow", type=float, default=1.0, help="wall-time stretch of each policy step (3 = 3x slower)")
    ap.add_argument("--no-home", action="store_true", help="skip the move to the training start pose")
    ap.add_argument("--kinect-blank", action="store_true",
                    help="feed an all-zero Kinect image (the training convention for 'Kinect unavailable', 15%% of "
                         "episodes): for scenes the Kinect cannot measure, e.g. glossy tables")
    ap.add_argument("--ckpt")
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--stack-yaw-deg", type=float, default=0.0)
    ap.add_argument("--no-calibration-ok", action="store_true", help="lowspeed only: allow nominal camera")
    ap.add_argument("--place-ckpt", default=None,
                    help="chain stage: stage-2 policy that takes over once --ckpt (stage-1) has lifted the block")
    ap.add_argument("--place-level", type=int, default=1, help="chain: blocks already on the stack spot (0 = first block goes on the table; needs a floor-trained place policy)")
    ap.add_argument("--scripted-place", action="store_true", help="chain: scripted put-down at the stack spot instead of the place policy")
    ap.add_argument("--end-home", action="store_true", help="end the session raised at the start pose (torque on) instead of folded at rest -- the rest pose lies on the stack spot")
    ap.add_argument("--grip-velocity", type=int, default=None,
                    help="gripper Goal_Velocity register (default: HwLimits.goal_velocity = 300, ~0.46 rad/s, the "
                         "simulator's sysid value). The 2026-11-27/28 lift successes closed at ~1.2 rad/s.")
    ap.add_argument("--no-unmirror", action="store_true",
                    help="feed the Kinect crop as libfreenect2 delivers it (mirrored) -- the pre-2026-11-30 behaviour")
    ap.add_argument("--wall-guard", action="store_true",
                    help="wall guards ON: Kinect obstacle map (stacking/obstacles.py) + config/hw_workspace.yaml "
                         "keep-out. Off by default since 2026-12-02 (wall cleared)")
    ap.add_argument("--viewpoint-agnostic", action="store_true",
                    help="policy trained with wide camera randomization: needs only the quick-setup workspace crop")
    args = ap.parse_args()
    fz = None
    if args.stage not in ("lowspeed", "touchoff"):
        if not args.ckpt:
            raise SystemExit("--ckpt required")
        fz = check_frozen(args.ckpt) if args.heldout else None
        act = load_policy(args.ckpt)
        act_place = None
        if args.stage == "chain":
            if not args.place_ckpt:
                raise SystemExit("chain needs --place-ckpt (stage-2 policy)")
            act_place = load_policy(args.place_ckpt)
            for k_ in ("da_px", "da_wrist_px", "wrist_rgb_px", "wrist_size", "n_hist"):
                if getattr(act_place, k_, None) != getattr(act, k_, None):
                    raise SystemExit(f"chain: grasp and place policies differ in {k_}: "
                                     f"{getattr(act, k_, None)} vs {getattr(act_place, k_, None)}")
        if args.kinect_blank:
            base_act, base_diag = act, act.diag

            def blank(obs):
                return {**obs, "depth": np.zeros_like(obs["depth"])}

            def act(obs):                      # noqa: F811
                return base_act(blank(obs))
            act.diag = lambda obs: base_diag(blank(obs))
            act.wrist_size = base_act.wrist_size
            act.da_px = base_act.da_px
            act.da_wrist_px, act.wrist_rgb_px = base_act.da_wrist_px, base_act.wrist_rgb_px
            act.n_hist, act.servo, act.ctrl_i = base_act.n_hist, base_act.servo, base_act.ctrl_i
            act.grip = base_act.grip
    split = "heldout" if args.heldout else "pilot"
    root = ROOT / "data" / "hw_eval"
    print("Safety: clear the workspace; keep a hand near the 12 V switch. Ctrl-C holds the pose.")
    wide = False
    crop_box = None
    from stacking.config import load as load_cfg
    if args.stage not in ("lowspeed", "touchoff"):
        import torch
        ck_args = torch.load(args.ckpt, map_location="cpu", weights_only=False)["args"]
        wide = ck_args.get("viewpoint") == "wide"
        if ck_args.get("task"):                      # e.g. task_v3: the Kinect crop box the policy was trained with
            crop_box = load_cfg(ck_args["task"])["workspace"].get("crop_box_m")
        global V3_GOAL
        V3_GOAL = ck_args.get("task") == "task_v3"
    if args.stage == "touchoff":                       # proprio only: no cameras, raw (unshifted) frame
        robot = HardwareRobot(limits=HwLimits(), require_calibration=False, viewpoint_agnostic=True, use_offsets=False)
        try:
            input("touch-off: make sure NOTHING is under the gripper at the start pose, press Enter ")
            home(robot)
            touchoff(robot)
        finally:
            robot.close(limp=False)
        return
    robot = HardwareRobot(limits=HwLimits(), require_calibration=not (args.stage == "lowspeed" and args.no_calibration_ok),
                          viewpoint_agnostic=args.viewpoint_agnostic or wide,
                          wrist_size=act.wrist_size if args.stage != "lowspeed" else 0,
                          da_px=act.da_px if args.stage != "lowspeed" else 0,
                          da_wrist_px=getattr(act, "da_wrist_px", None), wrist_rgb_px=getattr(act, "wrist_rgb_px", 128),
                          n_hist=getattr(act, "n_hist", 0) if args.stage != "lowspeed" else 0,
                          obstacle_map=args.wall_guard, rig_keepout=args.wall_guard, crop_box=crop_box,
                          unmirror=False if args.no_unmirror else None)
    if args.grip_velocity is not None:
        robot.bus.write("Goal_Velocity", "gripper", int(args.grip_velocity))
        print(f"gripper Goal_Velocity -> {robot.bus.read('Goal_Velocity', 'gripper', normalize=False)}", flush=True)
    if args.stage != "lowspeed":
        robot.ctrl.i_gain = getattr(act, "ctrl_i", 0.0)
        robot.ctrl.grip_binary = getattr(act, "grip", "absolute") == "binary"
    if args.stage != "lowspeed" and getattr(act, "servo", "legacy") == "sysid" and args.slow != 1.0:
        print(f"note: policy trained with the identified servo model (real speed); --slow {args.slow} stretches time "
              "and changes the dynamics it expects", flush=True)
    from stacking.config import load
    task = load("task_v1")
    stack_c = np.array(task["workspace"]["stack_region"]["center"])
    results = []
    try:
        for trial in range(args.trials):
            input(f"[{args.stage} trial {trial + 1}/{args.trials}] set up the scene, press Enter to start ")
            log = SessionWriter(f"{split}/{args.stage}", f"trial{trial:03d}",
                                {"stage": args.stage, "ckpt": args.ckpt, "frozen": fz, "kinect": robot.kinect.info},
                                root=root)
            outcome, err = None, None
            t0 = time.time()
            try:
                if args.stage == "lowspeed":
                    res = lowspeed(robot, log)
                    print(res)
                elif args.stage == "setup_base":              # stage-1 grasps any block, script sets it on the stack spot
                    if not args.no_home:
                        home(robot)
                    robot.reset_controller()
                    held, ok = 0, False
                    for step in range(120):
                        t_loop = time.time()
                        obs, raw = robot.observe(stack_c, 0.0, N_TOTAL["pick_replace"], True)
                        robot.check_health(expect_contact=False)
                        a = act(obs)
                        qg, g = robot.act(a, raw["q6"], duration=max(0.0, robot.dt - (time.time() - t_loop) - 0.01))
                        log.add(_trial_rec(act, obs, raw, a, qg, g, t_loop, time.time(), 0))
                        _save_kinect_full(log, raw, step)
                        lc = lift_check(robot)
                        held = held + 1 if (lc["jaws_on_object"] and lc["high_enough"]) else 0
                        if held >= 5:
                            ok = True
                            break
                        time.sleep(max(0.0, robot.dt - (time.time() - t_loop)))
                    print("setup: lift", "OK" if ok else "FAILED", flush=True)
                    if ok:
                        scripted_place(robot, act, log, stack_c, step + 1)
                elif args.stage == "chain":
                    if not args.no_home:
                        home(robot)
                    ev = chain_trial(robot, act, act_place, log, stack_c, np.deg2rad(args.stack_yaw_deg),
                                     slow=args.slow, ik_stop_m=args.ik_stop_mm / 1000, place_level=args.place_level,
                                     scripted=args.scripted_place)
                    print("chain events:", ev, flush=True)
                elif args.stage == "probe":
                    if not args.no_home:
                        home(robot)
                    probe(robot, act, log, stack_c, steps=args.steps or 60, n_total=N_TOTAL["probe"])
                else:
                    max_steps = task["episode"]["max_steps_per_block"] * max(1, N_TOTAL[args.stage] - 1) \
                        if args.stage != "pick_replace" else 80
                    max_steps = args.steps or max_steps
                    if not args.no_home:
                        home(robot)
                    policy_trial(robot, act, args.stage, log, stack_c, np.deg2rad(args.stack_yaw_deg), max_steps,
                                 slow=args.slow, ik_stop_m=args.ik_stop_mm / 1000)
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
                    outcome = LABELS[int(input("label (from direct observation / video, not the policy): "))]
                except (ValueError, IndexError):
                    pass
            interventions = int(input("number of operator interventions (0 if none): ") or 0)
            notes = input("notes: ")
            rec = {"trial": trial, "stage": args.stage, "split": split, "outcome": outcome, "safety_stop": err,
                   "interventions": interventions, "duration_s": time.time() - t0, "notes": notes}
            log.close(result=rec)
            results.append(rec)
            with open(root / split / "labels.jsonl", "a") as f:
                f.write(json.dumps({**rec, "dir": str(log.dir)}) + "\n")
    finally:
        robot.stopped = False
        ended_home = False
        if args.end_home and not getattr(robot, "released", False):
            # tower runs: the folded rest pose lies on the stack spot and knocks the base block away, so park
            # raised at the training start pose instead (torque stays ON; rest pose if that move is refused)
            try:
                home(robot)
                ended_home = True
                print("ended at the start pose, torque ON (--end-home)", flush=True)
            except SafetyStop as e:
                print(f"[end-home] refused ({e}); folding to rest instead", flush=True)
        if not ended_home:
            rest_and_release(robot)
        robot.close(limp=False)                    # torque state left as set above
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
