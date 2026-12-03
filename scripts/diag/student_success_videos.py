"""Render the build student's successful from-home episodes to mp4 (sim, deterministic actions, same as the eval).

  HF_HUB_OFFLINE=1 .venv/bin/python scripts/diag/student_success_videos.py --ckpt runs/mac_build_s0/best_home_1p74M.pt \
      --counts 1,2 --want 2 --max-tries 30

Runs single-env episodes per pickable-block count, records a side view + the student's wrist camera each step, and
keeps an episode only if it completed the build (stacked all blocks and stopped). Writes reports/videos/student_*.mp4.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stacking import ROOT  # noqa: E402
from stacking.temporal import TemporalStudent, TokenBuffer  # noqa: E402
from stacking.vecenv_shm import _episode  # noqa: E402
from build_dagger import ACT_KEYS, episode_record  # noqa: E402


def lab(img, s, y=20):
    for c, w in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, w, cv2.LINE_AA)
    return img


def write_mp4(frames, out, fps):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--counts", default="1,2")
    ap.add_argument("--want", type=int, default=2, help="successes to keep per count")
    ap.add_argument("--max-tries", type=int, default=30, help="episodes to try per count")
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--da-px", type=int, default=196)
    ap.add_argument("--fps", type=float, default=10)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    kw = dict(ck["env"])
    kw["eval_mode"] = True
    dims = {k: tuple(v) for k, v in ck["dims"].items()}
    model = TemporalStudent(dims, pretrained=False).to(dev).eval()
    model.load_state_dict(ck["model"])
    from stacking.da_obs import DAProcessor
    from stacking.env import StackingEnv
    env = StackingEnv(**kw, seed=args.seed)
    a_ = ck.get("args", {})
    dap = DAProcessor(dev, px=args.da_px, S=env.S, wrist_px=a_.get("da_wrist_px"), wrist_S=a_.get("wrist_size"))
    rend = mujoco.Renderer(env.model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.2, 0.03, 0.03]
    cam.distance, cam.azimuth, cam.elevation = 0.58, 120, -30
    outdir = ROOT / "reports/videos"
    outdir.mkdir(parents=True, exist_ok=True)
    tag = Path(args.ckpt).stem
    rng = np.random.default_rng(args.seed)
    for c in [int(x) for x in args.counts.split(",")]:
        kept = 0
        for t in range(args.max_tries):
            if kept >= args.want:
                break
            opts = {"n_pick": c, "n_pre": 0}
            obs, _ = env.reset(seed=int(rng.integers(2**31)), options=opts)
            buf = TokenBuffer(model, 1, dev)
            frames, done, k = [], False, 0
            while not done:
                wr = obs.get("wrist_rgb")
                o = dap({kk: np.asarray(v)[None] for kk, v in obs.items()})
                with torch.no_grad():
                    a = buf.act({kk: torch.as_tensor(o[kk], device=dev).float() for kk in ACT_KEYS}).clamp(-1, 1)
                obs, _, term, trunc, info = env.step(a[0].cpu().numpy().astype(np.float32))
                done = term or trunc
                rend.update_scene(env.data, cam)
                side = cv2.cvtColor(rend.render(), cv2.COLOR_RGB2BGR)
                if wr is not None:
                    wr = np.asarray(wr)
                    if wr.ndim == 3 and wr.shape[0] in (3, 4) and wr.shape[-1] not in (3, 4):
                        wr = wr.transpose(1, 2, 0)                       # CHW -> HWC
                    wr = np.ascontiguousarray(wr[..., :3])
                    if wr.dtype != np.uint8:
                        wr = np.clip(wr * (255 if wr.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
                    w = cv2.resize(cv2.cvtColor(wr, cv2.COLOR_RGB2BGR), (360, 360))
                    pad = np.zeros((480, 360, 3), np.uint8)
                    pad[60:420] = w
                    side = np.hstack([side, lab(pad, "student's wrist camera", 80)])
                frames.append(lab(side, f"student only (no block positions) | {c} block(s) to stack | step {k}"))
                k += 1
            rec = episode_record(_episode(env, info["episode_stats"]))
            print(f"count {c} try {t}: complete={rec['complete']:.0f} stacked={rec['stacked']} "
                  f"premature={rec['premature']:.0f} timeout={rec['timeout']:.0f} steps={rec['steps']}", flush=True)
            if rec["complete"]:
                for _ in range(int(args.fps * 2)):                       # hold the last frame 2 s
                    frames.append(lab(frames[-1].copy(), "BUILD COMPLETE - student stopped by itself", 470))
                out = outdir / f"student_{tag}_{c}blk_{kept}.mp4"
                write_mp4(frames, out, args.fps)
                print("saved", out, flush=True)
                kept += 1


if __name__ == "__main__":
    main()
