"""Offline replay of a recorded hw_eval trial through the policy, with input ablations (no hardware).

Recorded per step: proprio, goal and the post-Depth-Anything wrist input exactly as the policy saw them, plus the raw
Kinect depth ROI. The Kinect policy input is rebuilt with the hardware DepthPreprocessor (viewpoint-agnostic crop,
reference depth = median of the first crop); the Depth-Anything hole fill is skipped (Kinect colour at the needed
resolution is not recorded), so holes stay masked. Prints the replayed action next to the recorded one, per variant.

  .venv/bin/python scripts/diag/replay_trial.py <trial dir> --ckpt runs/vast_s2student/hw_trial3.pt
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import CONFIG  # noqa: E402
from stacking.camera import CameraModel  # noqa: E402
from stacking.config import camera_config, load  # noqa: E402
from stacking.preprocess import DepthPreprocessor  # noqa: E402
from hw_eval import load_policy  # noqa: E402


def load_trial(d):
    f = sorted(glob.glob(str(Path(d) / "chunk_*.npz")))
    keys = ["depth_roi_m", "proprio", "goal", "wrist_obs", "action", "tcp", "diag_wrist_block_m"]
    return {k: np.concatenate([np.load(x)[k] for x in f]) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--every", type=int, default=25)
    args = ap.parse_args()
    act = load_policy(args.ckpt)
    R = load_trial(args.trial)
    cam = CameraModel.from_config(camera_config())
    cam.roi = tuple(int(v) for v in yaml.safe_load((CONFIG / "workspace_crop.yaml").read_text())["native_roi"])
    task = load("task_v1")
    pre = DepthPreprocessor(cam, 96, ref_point=(*task["workspace"]["stack_region"]["center"], 0.03))
    d0 = R["depth_roi_m"][0]
    pre.z_ref = float(np.median(d0[d0 > 0]))
    cam_vec = np.zeros(17, np.float32); cam_vec[16] = 0.05

    def obs(i, variant):
        o = {"proprio": R["proprio"][i], "goal": R["goal"][i], "depth": pre(R["depth_roi_m"][i]).astype(np.float32),
             "cam": cam_vec, "wrist": R["wrist_obs"][i]}
        if variant == "kinect_blank":
            o["depth"] = np.zeros_like(o["depth"])
        if variant.startswith("clip_prev"):                 # previous action as the simulator stores it (clipped)
            o["proprio"] = o["proprio"].copy(); o["proprio"][18:23] = np.clip(o["proprio"][18:23], -1, 1)
        if variant == "clip_prev_kinect_blank":
            o["depth"] = np.zeros_like(o["depth"])
        if variant.startswith("level1"):                    # goal: one block already on the stack (training stage 2)
            o["goal"] = o["goal"].copy(); o["goal"][4] = 1 / 6
        if variant == "level1_kinect_blank":
            o["depth"] = np.zeros_like(o["depth"])
        if variant == "wrist_frozen0":                     # wrist image from step 0 (high above, far view)
            o["wrist"] = R["wrist_obs"][0]
        return o

    variants = ["replay", "clip_prev", "clip_prev_kinect_blank"]
    print("step | tcp cm | recorded a[0:4] | " + " | ".join(variants))
    for i in range(0, len(R["action"]), args.every):
        rows = [np.round(act(obs(i, v))[:4], 2) for v in variants]
        print(i, np.round(R["tcp"][i] * 100, 1), np.round(R["action"][i][:4], 2), *rows)
    for v in variants:
        A = np.array([act(obs(i, v)) for i in range(40, len(R["action"]))])
        print(f"{v:14s} mean a[0:4] over steps 40+: {np.round(A[:, :4].mean(0), 2)}  grip {A[:, 4].mean():.2f}")
    Ar = R["action"][40:]
    print(f"{'recorded':14s} mean a[0:4] over steps 40+: {np.round(Ar[:, :4].mean(0), 2)}  grip {Ar[:, 4].mean():.2f}")


if __name__ == "__main__":
    main()
