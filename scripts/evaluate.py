"""Evaluate a policy in simulation on fixed, held-out seeds.

  .venv/bin/python scripts/evaluate.py --ckpt runs/X/latest.pt --task two_block --cond full --split test
  .venv/bin/python scripts/evaluate.py --ckpt runs/X/latest.pt --task six_block --cond full --heldout-params
  .venv/bin/python scripts/evaluate.py --oracle --task six_block --cond full      # privileged reference

Seed ranges (never used by training, which draws 31-bit seeds from its own RNG stream):
  select  = 9_000_000+   (checkpoint selection)
  test    = 10_000_000+  (final numbers; touch only after the checkpoint is frozen)
Tasks (same physical definition as hardware, config/task_v1.yaml):
  two_block : base block in the stack region + one separated block (stage 3, no in-hand start)
  six_block : six separated blocks, build one tower (stage 5, n_pre = 0, no in-hand start)
--heldout-params extrapolates every randomized range by 10 % (parameter combinations not seen in training).
Writes reports/sim_eval/<name>.json and failure videos (sim RGB is for humans only; the policy saw depth).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.ppo import ActorCritic  # noqa: E402
from stacking.scripted import ScriptedStacker  # noqa: E402

TASKS = {"two_block": {"stage": 3, "n_pre": 1}, "six_block": {"stage": 5, "n_pre": 0}, "lift": {"stage": 1}}
SEEDS = {"select": 9_000_000, "test": 10_000_000}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def make_video(frames, path, fps=10):
    import cv2
    if not frames:
        return
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def render_frame(env, obs, rgb_renderer):
    import cv2
    import mujoco
    rgb_renderer.update_scene(env.data, camera="kinect")
    rgb = cv2.cvtColor(rgb_renderer.render(), cv2.COLOR_RGB2BGR)
    if "depth" in obs:
        d = obs["depth"]
        v = cv2.applyColorMap(np.clip((d[0] + 1.5) / 3 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        v[d[1] < 0.5] = 0
        v = cv2.resize(v, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        rgb = np.hstack([rgb, v])
    cv2.putText(rgb, f"t={env.steps * env.dt:.1f}s stack={len(env.stack)}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1)
    return rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--task", default="two_block", choices=list(TASKS))
    ap.add_argument("--cond", default="full", choices=["none", "scene_sensor", "full"])
    ap.add_argument("--split", default="select", choices=list(SEEDS))
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--heldout-params", action="store_true")
    ap.add_argument("--videos", type=int, default=4, help="failure videos to save")
    ap.add_argument("--name")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False) if args.ckpt else None
    obs_mode = ck["args"]["obs"] if ck else "state"
    channels = ck["args"].get("channels", "depth_mask") if ck else "depth_mask"
    t = TASKS[args.task]
    env = StackingEnv(stage=t["stage"], obs_mode=obs_mode, rand=args.cond, channels=channels, eval_mode=True,
                     wrist=bool(ck and ck["args"].get("wrist", False)))
    if ck:
        model = ActorCritic(env.observation_space, 5, obs_mode, priv_fade=ck["args"].get("priv_fade", False),
                            enc=ck["args"].get("enc", "cnn"), aux=ck["args"].get("aux", "v1"), pretrained=False)
        model.load_state_dict(ck["model"])
        model.eval()
    oracle = ScriptedStacker(env) if args.oracle else None
    name = args.name or f"{Path(args.ckpt).parent.name if ck else 'oracle'}_{args.task}_{args.cond}_{args.split}" \
                        f"{'_heldout' if args.heldout_params else ''}"
    out = ROOT / "reports" / "sim_eval"
    (out / "videos").mkdir(parents=True, exist_ok=True)
    rgb_r = None
    eps, lat, vids = [], [], 0
    for e in range(args.episodes):
        opts = {"stage": t["stage"], "no_in_hand": True, "rand_scale": 1.1 if args.heldout_params else 1.0}
        if "n_pre" in t:
            opts["n_pre"] = t["n_pre"]
        obs, _ = env.reset(seed=SEEDS[args.split] + e, options=opts)
        if oracle:
            oracle.reset()
        frames = []
        while True:
            t0 = time.perf_counter()
            if oracle:
                a = oracle(obs)
            else:
                with torch.no_grad():
                    ot = {k: torch.as_tensor(v)[None] for k, v in obs.items()}
                    a = model.dist(ot).mean[0].numpy()
            lat.append(time.perf_counter() - t0)
            obs, r, term, trunc, info = env.step(a)
            if args.videos and vids < args.videos:
                try:
                    import mujoco
                    if rgb_r is None:
                        from stacking.scene import renderer as scene_renderer
                        rgb_r = scene_renderer(env.model, 240, 240)
                    frames.append(render_frame(env, obs, rgb_r))
                except Exception:  # noqa: BLE001  (no GL: skip videos)
                    args.videos = 0
            if term or trunc:
                break
        st = info["episode_stats"]
        n_place = env.n_total - (t.get("n_pre", 0) if args.task != "lift" else 0)
        rec = {"seed": SEEDS[args.split] + e, "success": bool(st.success), "grasped": st.grasps > 0,
               "placed": st.placed_stable, "aligned": st.placed_aligned, "to_place": n_place,
               "max_level": st.max_level, "drops": st.drops, "collapse": st.collapse, "arm_collisions": st.arm_collisions,
               "timeout": st.timeout, "unstable": st.sim_unstable, "time_s": st.steps * env.dt,
               "err_xy_mm": [x * 1000 for x in st.place_err_xy], "err_yaw_deg": list(st.place_err_yaw)}
        eps.append(rec)
        if frames and not rec["success"]:
            make_video(frames, out / "videos" / f"{name}_seed{rec['seed']}.mp4")
            vids += 1
    n = len(eps)
    k_succ = sum(r["success"] for r in eps)
    errs = [x for r in eps for x in r["err_xy_mm"]]
    yerrs = [x for r in eps for x in r["err_yaw_deg"]]
    summ = {
        "name": name, "ckpt": args.ckpt, "task": args.task, "cond": args.cond, "split": args.split,
        "heldout_params": args.heldout_params, "episodes": n,
        "full_success": k_succ / n, "full_success_ci95": wilson(k_succ, n),
        "grasp_success": float(np.mean([r["grasped"] for r in eps])),
        "placement_success_stable": sum(r["placed"] for r in eps) / max(1, sum(r["to_place"] for r in eps)),
        "placement_success_aligned": sum(r["aligned"] for r in eps) / max(1, sum(r["to_place"] for r in eps)),
        "stable_but_misaligned": (sum(r["placed"] for r in eps) - sum(r["aligned"] for r in eps)) / max(1, sum(r["to_place"] for r in eps)),
        "max_stable_height_mean": float(np.mean([r["max_level"] for r in eps])),
        "max_stable_height_max": int(max(r["max_level"] for r in eps)),
        "place_err_xy_mm_median": float(np.median(errs)) if errs else None,
        "place_err_yaw_deg_median": float(np.median(yerrs)) if yerrs else None,
        "drops_per_ep": float(np.mean([r["drops"] for r in eps])),
        "collapse_rate": float(np.mean([r["collapse"] for r in eps])),
        "arm_collision_steps_per_ep": float(np.mean([r["arm_collisions"] for r in eps])),
        "timeout_rate": float(np.mean([r["timeout"] for r in eps])),
        "sim_unstable_rate": float(np.mean([r["unstable"] for r in eps])),
        "completion_time_s_mean_success": float(np.mean([r["time_s"] for r in eps if r["success"]])) if k_succ else None,
        "policy_latency_ms_p50": float(np.median(lat) * 1000), "policy_latency_ms_p99": float(np.percentile(lat, 99) * 1000),
        "episodes_detail": eps,
    }
    (out / f"{name}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "episodes_detail"}, indent=1))


if __name__ == "__main__":
    main()
