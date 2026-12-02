"""Search cheap hardware-side preprocessing of the REAL wrist RGB (before Depth Anything) that makes the policy act as
it does on simulated views: at the in-position steps of a trial, print the gripper output (close < 0) and the
z action for each variant. Rebuilds the wrist input from the recorded 320x180 frames (centre square -> 256 px).

  .venv/bin/python scripts/diag/wrist_fix_search.py <trial dir> --ckpt <ckpt> --steps 145 205
"""
import argparse
import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking.da_obs import DAProcessor  # noqa: E402
from hw_eval import load_policy  # noqa: E402
from replay_trial import load_trial  # noqa: E402


def square(rgb, px):
    h, w = rgb.shape[:2]
    return cv2.resize(rgb[:, (w - h) // 2:(w - h) // 2 + h], (px, px), interpolation=cv2.INTER_CUBIC)


def unsharp(x, amt=1.5, sig=2.0):
    b = cv2.GaussianBlur(x, (0, 0), sig)
    return cv2.addWeighted(x, 1 + amt, b, -amt, 0)


def gray_world(x):
    f = x.astype(np.float32)
    f = f / f.reshape(-1, 3).mean(0) * f.mean()
    return np.clip(f, 0, 255).astype(np.uint8)


def gamma(x, g):
    return np.clip(255 * (x / 255.0) ** g, 0, 255).astype(np.uint8)


def saturate(x, s):
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * s, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def stretch(x):
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


VARIANTS = {
    "raw": lambda x: x,
    "sharpen": lambda x: unsharp(x),
    "sharpen_strong": lambda x: unsharp(x, 3.0, 3.0),
    "gray_world": gray_world,
    "bright_g0.7": lambda x: gamma(x, 0.7),
    "dark_g1.5": lambda x: gamma(x, 1.5),
    "saturate2": lambda x: saturate(x, 2.0),
    "stretch": stretch,
    "gw+stretch+sharpen": lambda x: unsharp(stretch(gray_world(x))),
    "gw+sat2+stretch+sharpen": lambda x: unsharp(stretch(saturate(gray_world(x), 2.0))),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[145, 205])
    args = ap.parse_args()
    act = load_policy(args.ckpt)
    ca = torch.load(args.ckpt, map_location="cpu", weights_only=False)["args"]
    R = load_trial(args.trial)
    f = sorted(glob.glob(str(Path(args.trial) / "chunk_*.npz")))
    W = np.concatenate([np.load(x)["wrist_rgb_small"] for x in f])
    dap = DAProcessor(px=int(ca.get("da_px", 196)), S=96, wrist_px=ca.get("da_wrist_px"))
    px = int(act.wrist_rgb_px)
    for name, fn in VARIANTS.items():
        row = []
        for i in args.steps:
            rgb = fn(square(W[i], px))
            w = dap.single({"wrist_rgb": rgb.transpose(2, 0, 1).copy()})["wrist"]
            o = {"proprio": R["proprio"][i], "goal": R["goal"][i], "cam": np.zeros(17, np.float32),
                 "depth": np.zeros((2, 96, 96), np.float32), "wrist": w}
            a = act(o)
            row.append(f"step {i}: grip {a[4]:+5.2f} dz {a[2]:+5.2f} dy {a[1]:+5.2f}")
        print(f"{name:26s} | " + " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
