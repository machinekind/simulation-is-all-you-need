"""Live wrist-camera focus meter: helps you refocus the lens by hand.

Reads frames from the wrist server (scripts/wristcam_server.py, http://127.0.0.1:8650/latest.jpg) and prints a
sharpness score (variance of the Laplacian, higher = sharper) for:
  - JAWS : bottom band of the image, where the gripper jaw tips are (fixed ~3-5 cm from the lens)
  - GRASP: centre-bottom box, where a block sits right before / during a grasp
Hold a block (or any printed text) between the jaw tips, then slowly turn the lens and watch GRASP climb.
The best value seen so far is kept; stop when the score peaks and starts dropping again.

    .venv/bin/python scripts/diag/focus_meter.py            # live meter
    .venv/bin/python scripts/diag/focus_meter.py --once     # one reading + saves reports/focus_snapshot.jpg
"""
import argparse
import time
import urllib.request

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8650/latest.jpg")
ap.add_argument("--once", action="store_true")
ap.add_argument("--hz", type=float, default=5.0)
a = ap.parse_args()


def grab():
    with urllib.request.urlopen(a.url, timeout=3) as r:
        buf = np.frombuffer(r.read(), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def sharp(g):
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def scores(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    jaws = g[int(h * 0.62):, :]
    grasp = g[int(h * 0.35):int(h * 0.85), int(w * 0.3):int(w * 0.7)]
    return sharp(jaws), sharp(grasp)


if a.once:
    img = grab()
    j, c = scores(img)
    cv2.imwrite("reports/focus_snapshot.jpg", img)
    print(f"JAWS {j:7.1f}   GRASP {c:7.1f}   (saved reports/focus_snapshot.jpg, {img.shape[1]}x{img.shape[0]})")
    raise SystemExit

best_j = best_c = 0.0
hist = []
print("Turn the lens slowly. Higher = sharper. Ctrl-C to stop.\n")
while True:
    try:
        img = grab()
    except Exception as e:  # server hiccup
        print(f"\rno frame ({e})" + " " * 40, end="", flush=True)
        time.sleep(0.5)
        continue
    j, c = scores(img)
    hist = (hist + [c])[-5:]
    cs = float(np.median(hist))
    best_j, best_c = max(best_j, j), max(best_c, cs)
    bar = "#" * int(min(40, 40 * cs / max(best_c, 1e-6)))
    print(f"\rGRASP {cs:7.1f} (best {best_c:7.1f}) |{bar:<40}|  JAWS {j:7.1f} (best {best_j:7.1f})   ",
          end="", flush=True)
    time.sleep(1.0 / a.hz)
