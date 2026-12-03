"""Why does the build student hover next to a block without closing? (2026-12-03)

From-home 1- and 2-block episodes driven by the student (build-head StopRule as deployed). A hover stretch = not
holding, gripper commanded open, TCP within 15 mm (xy) of the expert's target block, for >= 20 steps (2 s). At hover
states (every 5th step of a stretch) it records:
  (a) the student's gripper output (binary: > 0 open, <= 0 close) and the expert's label / phase there;
  (b) the true gripper-frame offset / yaw error to the block vs the aim head's error;
  (c) counterfactual: a render-free deep copy of the env is forced to close (8 steps) and lift (15 steps) -- grasp
      success = the block ends up held with its bottom > 2 cm above the table;
  (d) Kinect line of sight: rays from the camera to the block's top centre and 4 top corners, share that hit the block.

  HF_HUB_OFFLINE=1 .venv/bin/python scripts/diag/hover_diag.py --episodes 12
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stacking import ROOT  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.temporal import StopRule, TemporalStudent, TokenBuffer  # noqa: E402
from build_dagger import ACT_KEYS  # noqa: E402

RENDER_ATTRS = ("_renderer", "_wrist_renderer", "_wrist_rgb_renderer")


def clone_state_env(env):
    """Deep copy without GL renderers, switched to a render-free observation path."""
    saved = {k: getattr(env, k, None) for k in RENDER_ATTRS}
    for k in RENDER_ATTRS:
        setattr(env, k, None)
    try:
        c = copy.deepcopy(env)
    finally:
        for k, v in saved.items():
            setattr(env, k, v)
    c.obs_mode, c.wrist, c.da, c.viewpoint = "state", False, False, "fixed"
    c.done_gate = False
    return c


def counterfactual_grasp(env, i):
    c = clone_state_env(env)
    for _ in range(8):
        c.step(np.array([0, 0, 0, 0, -1.0], np.float32))
    for _ in range(15):
        c.step(np.array([0, 0, 1.0, 0, -1.0], np.float32))
    touch, _, _ = c._contacts()
    p = c._block_state(i)[0]
    return float(c._held_block(touch) == i and p[2] - c.bsize[i][2] / 2 - c.table_dz > 0.02)


def kinect_visibility(env, i):
    m, d = env.model, env.data
    cam = d.cam_xpos[env.cam_ids[0]].copy()
    b = env.ids.blocks[i]
    p, R = d.xpos[b], d.xmat[b].reshape(3, 3)
    hx, hy, hz = env.bsize[i] / 2
    pts = [p + R @ np.array([sx * hx * 0.8, sy * hy * 0.8, hz]) for sx, sy in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))]
    gid = np.array([-1], np.int32)
    hit = 0
    for q in pts:
        v = q - cam
        mujoco.mj_ray(m, d, cam, v / np.linalg.norm(v), None, 1, -1, gid)
        hit += int(gid[0] == env.ids.block_geoms[i])
    return hit / len(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/mac_build_s0/best_home_1p74M.pt")
    ap.add_argument("--episodes", type=int, default=12, help="per block count")
    ap.add_argument("--counts", default="1,2")
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--out", default="reports/build/hover_diag.json")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ck = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    kw = dict(ck["env"], eval_mode=True)
    model = TemporalStudent({k: tuple(v) for k, v in ck["dims"].items()}, pretrained=False).to(dev).eval()
    model.load_state_dict(ck["model"])
    from stacking.da_obs import DAProcessor
    env = StackingEnv(**kw, seed=0)
    dap = DAProcessor(dev, px=196, S=env.S, wrist_S=ck["args"].get("wrist_size"))
    recs, eps = [], []
    for c in [int(x) for x in args.counts.split(",")]:
        for k in range(args.episodes):
            o, _ = env.reset(seed=args.seed + 100 * c + k, options={"n_pick": c, "n_pre": 0})
            env.done_gate = False
            buf, rule = TokenBuffer(model, 1, dev), StopRule(1)
            run, n_hover = 0, 0
            for t in range(args.max_steps):
                ob = dap({kk: v[None] for kk, v in o.items()})
                a = buf.act({kk: torch.as_tensor(ob[kk], device=dev).float() for kk in ACT_KEYS}).clamp(-1, 1).cpu().numpy()
                with torch.no_grad():
                    h = model.temporal(buf.buf)[:, -1]
                    aim = model.aim_head(torch.cat([h, buf.buf[:, -1]], -1))[0].cpu().numpy()
                a_raw = a[0].copy()
                a, gate = rule(a, buf.build_probe().cpu().numpy(), ob["proprio"])
                env.done_gate = gate[0]
                tcp = env.data.site_xpos[env.ids.tcp_site]
                touch, _, _ = env._contacts()
                held = env._held_block(touch)
                tgt = env.grasp_target(tcp, touch) if held is None else None
                near = tgt is not None and held is None and env.ctrl.grip_frac > 0.5 and not rule.fired[0] and \
                    np.linalg.norm(env._block_state(tgt)[0][:2] - tcp[:2]) < 0.015
                run = run + 1 if near else 0
                if run >= 20 and run % 5 == 0:
                    lab = o["aim_label"]
                    p, y, _ = env._block_state(tgt)
                    recs.append({"count": c, "grip_out": float(a_raw[4]), "exp_grip": float(o["expert"][4]),
                                 "exp_phase": env.expert.phase, "xy_err_mm": float(np.linalg.norm(p[:2] - tcp[:2]) * 1000),
                                 "lab_off_mm": (lab[:3] * 100).round(1).tolist(), "aim_err_mm": float(np.linalg.norm(aim[:2] - lab[:2]) * 100),
                                 "yaw_err_deg": float(np.degrees(0.5 * np.arctan2(lab[3], lab[4]))),
                                 "dz_mm": float((tcp[2] - p[2]) * 1000),
                                 "grasp_cf": counterfactual_grasp(env, tgt), "kinect_vis": kinect_visibility(env, tgt)})
                    n_hover += 1
                o, r, te, tr, info = env.step(a[0])
                if te or tr:
                    break
            eps.append({"count": c, "hover_samples": n_hover, "stacked": len(env.stack) - env.n_pre, "steps": t + 1})
            print(c, k, eps[-1], flush=True)
    R = recs
    f = lambda key, sel=lambda r: True: float(np.mean([r[key] for r in R if sel(r)])) if any(sel(r) for r in R) else None
    summ = {
        "hover_samples": len(R), "episodes_with_hover": sum(e["hover_samples"] > 0 for e in eps), "episodes": len(eps),
        "grip_out_median": float(np.median([r["grip_out"] for r in R])) if R else None,
        "grip_out_p10_p90": np.percentile([r["grip_out"] for r in R], [10, 90]).tolist() if R else None,
        "grip_out_within_0.3_of_threshold": f("grip_out", lambda r: True) and float(np.mean([abs(r["grip_out"]) < 0.3 for r in R])),
        "expert_says_close": float(np.mean([r["exp_grip"] < 0 for r in R])) if R else None,
        "expert_phase_counts": {ph: sum(r["exp_phase"] == ph for r in R) for ph in set(r["exp_phase"] for r in R)},
        "xy_err_mm_median": float(np.median([r["xy_err_mm"] for r in R])) if R else None,
        "dz_mm_median": float(np.median([r["dz_mm"] for r in R])) if R else None,
        "aim_err_mm_median": float(np.median([r["aim_err_mm"] for r in R])) if R else None,
        "yaw_err_deg_median_abs": float(np.median([abs(r["yaw_err_deg"]) for r in R])) if R else None,
        "grasp_if_closed_now": f("grasp_cf"),
        "grasp_if_closed_now_when_expert_says_open": f("grasp_cf", lambda r: r["exp_grip"] > 0),
        "kinect_visibility_mean": f("kinect_vis"), "kinect_fully_occluded": float(np.mean([r["kinect_vis"] == 0 for r in R])) if R else None,
    }
    print(json.dumps(summ, indent=1))
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"summary": summ, "episodes": eps, "samples": R}, indent=1))


if __name__ == "__main__":
    main()
