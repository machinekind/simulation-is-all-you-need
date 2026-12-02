"""Offline go/no-go for a stage-2 student on REAL wrist frames: at moments the real gripper sat at the block
(recorded trials), does the policy close (grip < 0) and go down (dz < 0)? Kinect blanked to isolate the wrist path.

  .venv/bin/python scripts/diag/real_close_check.py <ckpt> [<ckpt> ...]
"""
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

ROOT = Path(__file__).resolve().parent.parent.parent
CASES = [("one_on_base/20261129_191214_trial000", [65, 145, 205]),     # good light, at the block, z 1.3-1.7 cm
         ("one_on_base/20261129_185528_trial000", [75, 150, 225])]     # lamp light, 2.7 cm above the block

_cache = {}


def wrist_inputs(dap, px, trial, steps):
    key = (trial, tuple(steps), px)
    if key not in _cache:
        d = ROOT / "data/hw_eval/pilot" / trial
        f = sorted(glob.glob(str(d / "chunk_*.npz")))
        W = np.concatenate([np.load(x)["wrist_rgb_small"] for x in f])
        out = []
        for i in steps:
            h, w = W[i].shape[:2]
            sq = cv2.resize(W[i][:, (w - h) // 2:(w - h) // 2 + h], (px, px), interpolation=cv2.INTER_CUBIC)
            out.append(dap.single({"wrist_rgb": sq.transpose(2, 0, 1).copy()})["wrist"])
        _cache[key] = (load_trial(str(d)), out)
    return _cache[key]


def main():
    dap = None
    for ck in sys.argv[1:]:
        act = load_policy(ck)
        if dap is None:
            ca = torch.load(ck, map_location="cpu", weights_only=False)["args"]
            dap = DAProcessor(px=int(ca.get("da_px", 196)), S=96, wrist_px=ca.get("da_wrist_px"))
        steps_ = torch.load(ck, map_location="cpu", weights_only=False).get("steps")
        res = []
        for trial, steps in CASES:
            R, ws = wrist_inputs(dap, int(act.wrist_rgb_px), trial, steps)
            for i, w in zip(steps, ws):
                o = {"proprio": R["proprio"][i], "goal": R["goal"][i], "cam": np.zeros(17, np.float32),
                     "depth": np.zeros((2, 96, 96), np.float32), "wrist": w}
                a = act(o)
                res.append((a[4], a[2]))
        r = np.array(res)
        good = r[:3]
        print(f"{Path(ck).parent.name}/{Path(ck).name} @ {steps_}: good-light grip {np.round(good[:, 0], 2)} dz {np.round(good[:, 1], 2)} "
              f"| lamp grip {np.round(r[3:, 0], 2)} | CLOSES(good light): {int((good[:, 0] < 0).sum())}/3", flush=True)


if __name__ == "__main__":
    main()
