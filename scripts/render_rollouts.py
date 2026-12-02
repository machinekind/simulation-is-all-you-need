"""Render simulation rollouts to video for human review.

  .venv/bin/python scripts/render_rollouts.py --policy oracle --task six_block --cond full --seeds 3
  .venv/bin/python scripts/render_rollouts.py --policy runs/diag_state_v2_s0/latest.pt --task two_block --seeds 2

Left panel: RGB from a 3/4 viewpoint (for humans; never a policy input). Right panel: what a depth policy
receives (Kinect-corrupted, preprocessed 96x96 depth; black = invalid). Writes H.264 mp4 (+ optional GIF)
to reports/videos/. `oracle` is the privileged scripted reference (reads simulator state), not a policy.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.scripted import ScriptedStacker  # noqa: E402
from stacking.scene import renderer as scene_renderer  # noqa: E402

TASKS = {"lift": {"stage": 1}, "place": {"stage": 2}, "two_block": {"stage": 3, "n_pre": 1}, "six_block": {"stage": 5, "n_pre": 0}}
W, H = 480, 360


def depth_panel(img, size):
    v = cv2.applyColorMap(np.clip((img[0] + 1.2) / 2.4 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    v[img[1] < 0.5] = 0
    return cv2.resize(v, (size, size), interpolation=cv2.INTER_NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="oracle")
    ap.add_argument("--task", default="six_block", choices=list(TASKS))
    ap.add_argument("--cond", default="full")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=9_500_000)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=80)
    ap.add_argument("--tag", default="")
    ap.add_argument("--hint", type=float, default=None,
                    help="priv-fade policies: show the block-state hint with this noise level (training aid, not "
                         "deployable); default = blanked, as on hardware")
    ap.add_argument("--in-hand", type=float, default=None, help="start with the block in hand within this radius (m)")
    args = ap.parse_args()
    t = TASKS[args.task]
    ck = None
    if args.policy != "oracle":
        import torch
        ck = torch.load(args.policy, map_location="cpu", weights_only=False)
    ca = ck["args"] if ck else {}
    env = StackingEnv(stage=t["stage"], obs_mode="depth", rand=args.cond, seed=0,
                      viewpoint=ca.get("viewpoint", "fixed"), n_views=ca.get("views", 1), wrist=ca.get("wrist", False))
    if args.policy == "oracle":
        pol, label = ScriptedStacker(env), "scripted reference (reads sim state)"
    else:
        from stacking.ppo import ActorCritic
        mode = ca["obs"]
        m = ActorCritic(env.observation_space if mode == "depth" else
                        StackingEnv(stage=1, obs_mode="state").observation_space, 5, mode,
                        priv_fade=ca.get("priv_fade", False), enc=ca.get("enc", "cnn"), aux=ca.get("aux", "v1"), pretrained=False)
        m.load_state_dict(ck["model"])
        m.eval()
        label = f"{'DIAGNOSTIC state policy' if mode == 'state' else 'depth policy'} @ {ck['steps'] / 1e6:.2f}M steps"

        if args.hint is not None and m.priv_fade:
            label += f", block-state hint SHOWN (noise {args.hint:.2f})"

        def pol(obs):
            with torch.no_grad():
                o = {k: torch.as_tensor(v)[None] for k, v in obs.items()}
                if args.hint is not None and m.priv_fade:
                    o["pf"] = m.make_pf(o["priv"], args.hint, torch.ones(1, dtype=torch.bool))
                return m.dist(o).mean[0].numpy()
        pol.reset = lambda: None
    rr = scene_renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.19, 0.02, 0.03]
    cam.distance, cam.azimuth, cam.elevation = 0.5, 130, -27
    az, el = np.deg2rad(cam.azimuth), np.deg2rad(cam.elevation)
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    env.keep_clear_points = [np.array(cam.lookat) - cam.distance * fwd]   # random room walls stay behind this camera
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]          # hide collision pads (group 3)
    opt.sitegroup[:] = 0                           # hide TCP / grasp markers
    out = ROOT / "reports" / "videos"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{'oracle' if args.policy == 'oracle' else Path(args.policy).parent.name}_{args.task}_{args.cond}{args.tag}"
    if args.hint is not None:
        name += "_hint"
    if ck:
        name += f"_{ck['steps'] / 1e6:.2f}M"
    for e in range(args.seeds):
        opts = {"stage": t["stage"], "no_in_hand": args.in_hand is None}
        if args.in_hand is not None:
            opts.update(reverse_radius=args.in_hand, reverse_prob=1.0)
        if "n_pre" in t:
            opts["n_pre"] = t["n_pre"]
        if args.policy != "oracle" and "vp_scale" in ck:
            opts["vp_scale"] = ck["vp_scale"]           # viewpoint-curriculum runs: render at their current range
        obs, _ = env.reset(seed=args.seed0 + e, options=opts)
        pol.reset()
        frames, events = [], ""
        for step in range(int(args.max_seconds / env.dt)):
            a = pol(obs)
            obs, r, term, trunc, info = env.step(a)
            rr.update_scene(env.data, camera=cam, scene_option=opt)
            rgb = cv2.cvtColor(rr.render(), cv2.COLOR_RGB2BGR)
            dp = depth_panel(obs["depth"], H)
            st = env.stats
            txt = f"t={env.steps * env.dt:5.1f}s  tower={len(env.stack)}/{env.n_total}  placed={st.placed_aligned} aligned"
            for img, s, y in ((rgb, label, 18), (rgb, txt, 38), (dp, "policy input: Kinect-like depth", 18)):
                cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            panels = [rgb, dp]
            if "wrist" in obs:                         # gripper camera: normalised monocular-style inverse depth
                wv = cv2.applyColorMap(np.clip((obs["wrist"][0] + 1.5) / 4.5 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                wv = cv2.resize(wv, (H, H), interpolation=cv2.INTER_NEAREST)
                for s_, y_ in (("policy input: wrist depth", 18), ("(Kinect BLANKED this episode)" if getattr(env, "kinect_blank", False) else "", 38)):
                    cv2.putText(wv, s_, (8, y_), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                    cv2.putText(wv, s_, (8, y_), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                panels.append(wv)
            frames.append(np.hstack(panels))
            if term or trunc:
                events = "SUCCESS" if st.success else ("COLLAPSE" if st.collapse else ("TIMEOUT" if st.timeout else "END"))
                break
        for _ in range(15):                          # hold the last frame 1.5 s with the outcome
            f = frames[-1].copy()
            cv2.putText(f, events, (W // 2 - 60, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(f, events, (W // 2 - 60, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 255, 60) if events == "SUCCESS" else (60, 60, 255), 2)
            frames.append(f)
        path = out / f"{name}_seed{args.seed0 + e}.mp4"
        hh, ww = frames[0].shape[:2]
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ww}x{hh}",
                              "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)],
                             stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        if args.gif:
            from PIL import Image
            ims = [Image.fromarray(cv2.cvtColor(cv2.resize(f, (ww // 2, hh // 2)), cv2.COLOR_BGR2RGB)) for f in frames[::2]]
            ims[0].save(path.with_suffix(".gif"), save_all=True, append_images=ims[1:], duration=200, loop=0)
        print(f"{path}  ({len(frames) / 10:.0f}s, {events})")


if __name__ == "__main__":
    main()
