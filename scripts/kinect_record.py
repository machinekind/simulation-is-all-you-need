"""Record Kinect v2 sessions for the sensor-suitability study (config/kinect_protocol.yaml).

  .venv/bin/python scripts/kinect_record.py --list
  .venv/bin/python scripts/kinect_record.py empty_table
  .venv/bin/python scripts/kinect_record.py single_blocks --rgb          # RGB kept for human review only
  .venv/bin/python scripts/kinect_record.py stationary --no-bilateral    # test driver filter settings

The arm is read-only here (joint angles for latency/occlusion analysis); torque is never changed.
Stop scripts/arm_ui.py first if it holds the serial port, or pass --no-arm.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking.config import load  # noqa: E402
from stacking.hw import ArmReader, KinectStream  # noqa: E402
from stacking.recording import SessionWriter  # noqa: E402


def main():
    proto = load("kinect_protocol")
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--rgb", action="store_true", help="also save downscaled RGB JPEGs (human review only)")
    ap.add_argument("--no-arm", action="store_true")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--no-bilateral", action="store_true")
    ap.add_argument("--no-edge-aware", action="store_true")
    ap.add_argument("--min-depth", type=float, default=0.5)
    ap.add_argument("--max-depth", type=float, default=4.5)
    ap.add_argument("--notes", default="")
    ap.add_argument("--mount", default="", help="free text: camera mount distance/angle for this session")
    args = ap.parse_args()
    if args.list or not args.session:
        for k, v in proto["sessions"].items():
            print(f"{k:18s} [{v['split']:11s}] {v['setup']}")
        return
    spec = proto["sessions"][args.session]
    secs = args.seconds or spec["seconds"]
    reps = args.repeats or spec.get("repeats", 1)
    keep_every = 30 // spec.get("fps_keep", 30)
    print(f"Setup: {spec['setup']}")
    input("Press Enter when the scene is ready...")
    cam = KinectStream(keep_rgb=args.rgb, min_depth=args.min_depth, max_depth=args.max_depth,
                       bilateral=not args.no_bilateral, edge_aware=not args.no_edge_aware)
    arm = None
    if spec.get("arm") and not args.no_arm:
        try:
            arm = ArmReader()
        except Exception as e:  # noqa: BLE001
            print(f"arm not readable ({e}); recording depth only")
    meta = {"kinect": cam.info, "protocol_spec": spec, "protocol_version": proto["version"], "notes": args.notes,
            "mount": args.mount, "arm_logged": arm is not None, "rgb_saved": args.rgb,
            "rgb_policy_use": "forbidden (human review only)"}
    w = SessionWriter(spec["split"], args.session, meta)
    print(f"Recording into {w.dir}")
    last_seq = -1
    try:
        for rep in range(reps):
            label = ""
            if reps > 1:
                label = input(f"[repeat {rep + 1}/{reps}] arrange the scene, type a label (pose / k), Enter: ")
            t_end, k = time.time() + secs, 0
            while time.time() < t_end:
                try:
                    f = cam.get(max_age_s=1.0)
                except Exception as e:  # noqa: BLE001
                    print("camera:", e)
                    time.sleep(0.05)
                    continue
                if f["depth_sequence"] == last_seq:
                    time.sleep(0.003)
                    continue
                last_seq = f["depth_sequence"]
                k += 1
                if k % keep_every:
                    continue
                q6, tq = np.full(6, np.nan), np.nan
                if arm is not None:
                    try:
                        q6, tq = arm.q6(), time.time()
                    except Exception as e:  # noqa: BLE001
                        print("arm read failed:", e)
                rec = {"depth_mm": f["depth_mm"].astype(np.float32), "ir": f["ir"].astype(np.float32),
                       "depth_timestamp": f["depth_timestamp"], "depth_sequence": f["depth_sequence"],
                       "host_time": f["host_time"], "wall_time": f["wall_time"], "q6": q6, "q6_time": tq,
                       "repeat": rep, "label": label}
                w.add(rec, f.get("rgb_small") if args.rgb else None)
            print(f"  repeat {rep + 1}: {w.n} frames so far")
    finally:
        out = w.close()
        cam.close()
        if arm:
            arm.close()
        print(f"saved {out}")


if __name__ == "__main__":
    main()
