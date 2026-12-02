"""Freeze a policy + configuration before held-out hardware evaluation.

  .venv/bin/python scripts/freeze.py runs/depth_full_s0/ckpt_XXXX.pt

Writes runs/<name>/FROZEN.json with the checkpoint's and every config file's SHA-256. scripts/hw_eval.py
--heldout refuses to run if anything changed afterwards.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402

FILES = ["config/task_v1.yaml", "config/randomization_v1.yaml", "config/camera_calibrated.yaml",
         "stacking/preprocess.py", "stacking/perception.py", "stacking/obs.py", "stacking/control.py", "stacking/hw.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ck = Path(sys.argv[1])
    files = list(FILES)
    if "--viewpoint-agnostic" in sys.argv:          # crop instead of a precise calibration
        files = [f for f in files if f != "config/camera_calibrated.yaml"] + ["config/workspace_crop.yaml"]
    FILES[:] = files
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"cannot freeze, missing: {missing}")
    out = {"ckpt": str(ck), "ckpt_sha256": sha(ck), "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "configs": {f: sha(ROOT / f) for f in FILES}}
    (ck.parent / "FROZEN.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
