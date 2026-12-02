"""Fit the simulator's servo model to the real-arm recordings of scripts/sysid_servos.py.

Every recorded goal stream is replayed in MuJoCo (the training scene, blocks parked) through stacking.servo
(firmware profile) and the position actuator; the parameters SHARED by all five arm servos (same STS3215, same
gearbox, same firmware) are fitted so the simulated joint trajectories match the measured ones. Gravity comes
from the URDF masses, so the per-joint differences (sag of shoulder / elbow) must come out of one parameter set.

  .venv/bin/python scripts/sysid_fit.py data/sysid/<run>            # fit, write config/servo_sysid.yaml + plots
  .venv/bin/python scripts/sysid_fit.py data/sysid/<run> --eval     # residuals of the current yaml and of the
                                                                    # old simulator model, no fitting
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import CONFIG, ROOT  # noqa: E402
from stacking.camera import CameraModel  # noqa: E402
from stacking.config import camera_config  # noqa: E402
from stacking.scene import ARM_JOINTS, JOINT_DAMPING, SERVO_KP, SERVO_KV, SERVO_TORQUE, ARMATURE, build  # noqa: E402
from stacking.servo import FRICTION_TC, ServoProfile, register_amax, register_vmax  # noqa: E402

TESTS = ["steps", "fine", "walk_filt", "walk_jump"]
# name, initial value, log-space (multiplicative) search
PARAMS = [("kp", 30.0), ("kv", 1.0), ("friction", 0.1), ("armature", 0.01),
          ("vmax", register_vmax(300)), ("amax", register_amax(30)), ("latency", 0.01), ("deadband", 0.002)]
_W = {}


def _init(run):
    m, ids = build(CameraModel.from_config(camera_config()), n_blocks=6, timestep=0.001)
    d = mujoco.MjData(m)
    jid = [m.joint(j).id for j in ARM_JOINTS]
    qadr = np.array([m.jnt_qposadr[i] for i in jid])
    dadr = np.array([m.jnt_dofadr[i] for i in jid])
    for k, b in enumerate(ids.blocks):                     # park the blocks far from the arm
        ja = m.body_jntadr[b]
        if ja >= 0:
            a0 = m.jnt_qposadr[ja]
            d.qpos[a0:a0 + 3] = [0.6 + 0.05 * k, 0.4, 0.0065]
    q0 = d.qpos.copy()
    recs = {}
    for j, jn in enumerate(ARM_JOINTS):
        for t in TESTS:
            p = Path(run) / f"{jn}_{t}.npz"
            if p.exists():
                z = np.load(p)
                recs[(j, t)] = {k: z[k] for k in ("t_send", "t_read", "goal", "q")}
    _W.update(m=m, d=d, qadr=qadr, dadr=dadr, q0=q0, recs=recs)


def simulate(params, j, test, old=False):
    """Replay one recording; returns (t, q_sim (T, 5), q_real (T, 5), goal (T, 5))."""
    m, d, qadr, dadr = _W["m"], _W["d"], _W["qadr"], _W["dadr"]
    r = _W["recs"][(j, test)]
    P = dict(params)
    mujoco.mj_resetData(m, d)
    d.qpos[:] = _W["q0"]
    for a in range(5):
        kp = SERVO_KP if old else P["kp"]
        kv = SERVO_KV if old else P["kv"]
        m.actuator_gainprm[a, 0] = kp
        m.actuator_biasprm[a, 1] = -kp
        m.actuator_biasprm[a, 2] = -kv
        m.actuator_forcerange[a] = [-SERVO_TORQUE, SERVO_TORQUE]
        m.dof_frictionloss[dadr[a]] = 0.0 if old else P["friction"]
        m.dof_armature[dadr[a]] = ARMATURE if old else P["armature"]
        m.dof_damping[dadr[a]] = JOINT_DAMPING if old else 0.0
        m.dof_solref[dadr[a]] = [0.02 if old else FRICTION_TC, 1.0]
    h = m.opt.timestep
    g0 = r["goal"][0]
    d.qpos[qadr] = r["q"][0, :5]
    d.ctrl[:5] = g0
    d.ctrl[5] = d.qpos[m.jnt_qposadr[m.joint("gripper").id]]
    if old:   # the training simulator before identification: per-0.1 s linear goal ramp, 12 deg/step cap, no profile
        prof = None
    else:
        prof = ServoProfile(5, P["vmax"], P["amax"], P["latency"])
        prof.reset(g0)
    db = 0.0 if old else P["deadband"]
    for _ in range(500):                                   # settle (gravity sag) on the first goal
        if prof is not None:
            s = prof.step(-1.0, h)
        else:
            s = g0
        e = s - d.qpos[qadr]
        d.ctrl[:5] = d.qpos[qadr] + np.sign(e) * np.maximum(np.abs(e) - db, 0.0)
        mujoco.mj_step(m, d)
    ts, tr, G = r["t_send"], r["t_read"], r["goal"]
    n = len(ts)
    out = np.zeros((n, 5))
    k_cmd, k_rd = 0, 0
    t = 0.0
    T_end = tr[-1] + h
    cur = g0.copy()
    while k_rd < n and t <= T_end:
        while k_cmd < n and ts[k_cmd] <= t:
            if prof is not None:
                prof.command(t, G[k_cmd])
            cur = G[k_cmd]
            k_cmd += 1
        s = prof.step(t, h) if prof is not None else cur
        e = s - d.qpos[qadr]
        d.ctrl[:5] = d.qpos[qadr] + np.sign(e) * np.maximum(np.abs(e) - db, 0.0)
        mujoco.mj_step(m, d)
        t += h
        while k_rd < n and tr[k_rd] <= t:
            out[k_rd] = d.qpos[qadr]
            k_rd += 1
    return tr, out, r["q"][:, :5], G


def _loss_joint(args):
    params, j = args
    errs = []
    for t in TESTS:
        if (j, t) not in _W["recs"]:
            continue
        _, qs, qr, _ = simulate(params, j, t)
        errs.append(np.mean((qs[:, j] - qr[:, j]) ** 2))
    return float(np.mean(errs))


def per_joint_rms(pool, params, old=False):
    res = pool.map(_rms_worker, [(params, j, old) for j in range(5)])
    return {ARM_JOINTS[j]: r for j, r in enumerate(res)}


def _rms_worker(args):
    params, j, old = args
    out = {}
    for t in TESTS + ["walk_fast"]:
        if (j, t) not in _W["recs"]:
            continue
        _, qs, qr, _ = simulate(params, j, t, old=old)
        out[t] = round(float(np.rad2deg(np.sqrt(np.mean((qs[:, j] - qr[:, j]) ** 2)))), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--maxfev", type=int, default=500)
    ap.add_argument("--warm", action="store_true", help="start from the current config/servo_sysid.yaml")
    a = ap.parse_args()
    run = Path(a.run)
    out_yaml = CONFIG / "servo_sysid.yaml"
    from scipy.optimize import minimize
    with Pool(5, initializer=_init, initargs=(str(run),)) as pool:
        x0 = dict(PARAMS)
        if (a.eval or a.warm) and out_yaml.exists():
            x0.update(yaml.safe_load(out_yaml.read_text())["params"])
        print("old simulator model, rms deg per test:", json.dumps(per_joint_rms(pool, x0, old=True)), flush=True)
        if a.eval:
            print("current yaml, rms deg per test:", json.dumps(per_joint_rms(pool, x0)), flush=True)
            return
        names = [p[0] for p in PARAMS]
        lx0 = np.log([x0[n] for n in names])
        hist = []
        t0 = time.time()

        def f(lx):
            p = dict(zip(names, np.exp(lx)))
            loss = float(np.mean(pool.map(_loss_joint, [(p, j) for j in range(5)])))
            hist.append(loss)
            if len(hist) % 20 == 0:
                print(f"  eval {len(hist)}  rms {np.rad2deg(np.sqrt(min(hist))):.3f} deg  ({time.time() - t0:.0f} s)",
                      flush=True)
            return loss
        res = minimize(f, lx0, method="Nelder-Mead",
                       options={"maxfev": a.maxfev, "xatol": 0.01, "fatol": 1e-9, "initial_simplex":
                                np.vstack([lx0] + [lx0 + (0.2 if a.warm else 0.5) * np.eye(len(lx0))[i]
                                           for i in range(len(lx0))])})
        best = {n: float(v) for n, v in zip(names, np.exp(res.x))}
        print("fitted:", json.dumps({k: round(v, 5) for k, v in best.items()}), flush=True)
        rms = per_joint_rms(pool, best)
        print("fitted model, rms deg per test:", json.dumps(rms), flush=True)
        doc = {"source": str(run.relative_to(ROOT)) if run.is_absolute() else str(run),
               "fitted": time.strftime("%Y-%m-%d %H:%M"),
               "friction_tc": FRICTION_TC,
               "note": "shared STS3215 parameters (all 5 arm joints); kv replaces joint damping; vmax/amax are the "
                       "firmware profile for the HwLimits registers (Goal_Velocity 300, Acceleration 30)",
               "params": best, "rms_deg": rms}
        out_yaml.write_text(yaml.safe_dump(doc, sort_keys=False))
        print("wrote", out_yaml, flush=True)
        plot(run, best)


def plot(run, params):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _init(str(run))
    fig, ax = plt.subplots(5, 2, figsize=(14, 15))
    for j in range(5):
        for c, t in enumerate(["steps", "walk_filt"]):
            if (j, t) not in _W["recs"]:
                continue
            tr, qs, qr, G = simulate(params, j, t)
            _, qo, _, _ = simulate(params, j, t, old=True)
            a = ax[j, c]
            a.plot(tr, np.rad2deg(G[:, j]), "k:", lw=1, label="goal sent")
            a.plot(tr, np.rad2deg(qr[:, j]), "C0", lw=1.5, label="real")
            a.plot(tr, np.rad2deg(qs[:, j]), "C1", lw=1, label="sim (identified)")
            a.plot(tr, np.rad2deg(qo[:, j]), "C2", lw=0.8, alpha=0.6, label="sim (before)")
            a.set_title(f"{ARM_JOINTS[j]} {t}")
            a.set_ylabel("deg")
            if j == 0 and c == 0:
                a.legend()
    fig.tight_layout()
    p = ROOT / "reports" / "sysid_fit.png"
    fig.savefig(p, dpi=80)
    print("plot", p, flush=True)


if __name__ == "__main__":
    main()
