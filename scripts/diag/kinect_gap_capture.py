"""Capture Kinect v2 frames (depth + RGB registered to depth) for the dropout ("black gap") analysis.
   .venv/bin/python scripts/diag/kinect_gap_capture.py OUT.npz [n=30]"""
import sys, time, numpy as np
from lerobot_camera_kinect2 import pykinect2
out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30
k = pykinect2.Kinect("cpu")
D, R = [], []
for i in range(n + 5):
    f = k.get()
    if i >= 5:
        D.append(f["depth"].astype(np.float32)); R.append(f["registered"])
k.close()
np.savez_compressed(out, depth_mm=np.stack(D), registered=np.stack(R), intr=repr(k.intrinsics))
print("saved", out, np.stack(D).shape)
