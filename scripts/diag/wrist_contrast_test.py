"""Does a contrast / brightness normalisation of the REAL wrist RGB (before Depth Anything) restore the policy's
simulated behaviour? Rebuilds the wrist input from the recorded 320x180 wrist frames (centre square -> 128 px, as
hw.observe does), applies variants, and prints the wrist head's block estimate + the action (Kinect blanked).

  .venv/bin/python scripts/diag/wrist_contrast_test.py <trial dir> --ckpt <ckpt>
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


def square128(rgb):
    h, w = rgb.shape[:2]
    sq = rgb[:, (w - h) // 2:(w - h) // 2 + h]
    return cv2.resize(sq, (128, 128), interpolation=cv2.INTER_AREA)


def variant(rgb, v):
    if v == "raw":
        return rgb
    if v == "clahe":
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if v == "stretch":                                 # per-channel 2-98 percentile stretch
        lo, hi = np.percentile(rgb, 2, (0, 1)), np.percentile(rgb, 98, (0, 1))
        return np.clip((rgb - lo) / np.maximum(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    if v == "gray_world_stretch":
        x = rgb.astype(np.float32)
        x = x / x.reshape(-1, 3).mean(0) * x.mean()
        lo, hi = np.percentile(x, 2), np.percentile(x, 98)
        return np.clip((x - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    raise ValueError(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[75, 150, 225])
    args = ap.parse_args()
    act = load_policy(args.ckpt)
    ca = torch.load(args.ckpt, map_location="cpu", weights_only=False)["args"]
    R = load_trial(args.trial)
    f = sorted(glob.glob(str(Path(args.trial) / "chunk_*.npz")))
    W = np.concatenate([np.load(x)["wrist_rgb_small"] for x in f])
    dap = DAProcessor(px=int(ca.get("da_px", 196)), S=96, wrist_px=ca.get("da_wrist_px"))
    for i in args.steps:
        base = {"proprio": R["proprio"][i], "goal": R["goal"][i], "cam": np.zeros(17, np.float32),
                "depth": np.zeros((2, 96, 96), np.float32)}
        o = {**base, "wrist": R["wrist_obs"][i]}
        print(f"step {i} {'recorded input':20s} action {np.round(act(o)[:3], 2)} | head {np.round(act.diag(o)['wrist_block_m'] * 100, 1)} cm")
        for v in ("raw", "clahe", "stretch", "gray_world_stretch"):
            rgb = variant(square128(W[i]), v)
            w = dap.single({"wrist_rgb": rgb.transpose(2, 0, 1).copy()})["wrist"]
            o = {**base, "wrist": w}
            print(f"step {i} {v:20s} action {np.round(act(o)[:3], 2)} | head {np.round(act.diag(o)['wrist_block_m'] * 100, 1)} cm")
    print("true block in gripper frame ~ (0.3, 0.0, -11.6) cm; simulated centred view gave action ~ (0.1, 0.0, -0.65)")


if __name__ == "__main__":
    main()
