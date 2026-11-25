"""Grab Kinect v2 frames, report FPS and depth stats, save a preview PNG. Usage: grab.py [n_frames] [cpu|gl]"""
import sys, time
from pathlib import Path
import numpy as np, cv2

from lerobot_camera_kinect2 import pykinect2

n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
k = pykinect2.Kinect(sys.argv[2] if len(sys.argv) > 2 else "cpu")
print("serial", k.serial, k.intrinsics)
t0 = time.time()
for i in range(n):
    f = k.get()
dt = time.time() - t0
d = f["depth"]
valid = d[d > 0]
print(f"{n} frames in {dt:.1f}s = {n/dt:.1f} fps; color {f['color'].shape}, depth {d.shape}, "
      f"valid depth {valid.size/d.size:.0%}, median {np.median(valid):.0f} mm")
dv = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(d, 0, 2000), alpha=255/2000), cv2.COLORMAP_TURBO)
reg = cv2.cvtColor(f["registered"], cv2.COLOR_RGB2BGR)
col = cv2.resize(cv2.cvtColor(f["color"], cv2.COLOR_RGB2BGR), (754, 424))
out = Path(__file__).parent / "kinect_preview.png"
cv2.imwrite(str(out), np.hstack([col, reg, dv]))
print("saved", out)
k.close()
