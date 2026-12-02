"""Wrist camera server WITHOUT a browser: OpenCV reads the USB camera directly and serves the newest frame at
http://127.0.0.1:8650/latest.jpg (header X-Frame-Time), the same API the robot code reads (stacking/wrist_live.py).

Run it from macOS Terminal.app (not from the Claude app) -- the first time, macOS asks whether Terminal may use the
camera; allow it:
    cd ~/Repos/soarm101 && .venv/bin/python scripts/wristcam_server.py
Options: --name (default 'USB HD Camera', looked up via ffmpeg), --index N (force an index), --port.
Stop scripts/diag/wristcam_web.py first (same port).
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--index", type=int, default=None)
ap.add_argument("--name", default="USB HD Camera",
                help="pick the camera by its macOS name (indices shift when an iPhone / Continuity camera appears)")
ap.add_argument("--port", type=int, default=8650)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
a = ap.parse_args()


def open_cam(i):
    cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    ok, f = cap.read()
    if not ok or f is None:
        cap.release()
        return None
    return cap, f.shape


def index_by_name(name):
    """AVFoundation device index of the camera called `name` (ffmpeg lists devices in OpenCV's order)."""
    import re
    import subprocess
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                             capture_output=True, text=True, timeout=20).stderr
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = out.split("audio devices")[0]
    for m in re.finditer(r"\[(\d+)\] (.+)", out):
        if m.group(2).strip() == name:
            return int(m.group(1))
    return None


cap = None
if a.index is None and a.name:
    a.index = index_by_name(a.name)
    if a.index is None:
        raise SystemExit(f"camera '{a.name}' not found (is the wrist camera plugged in? ffmpeg installed?); "
                         "pass --index N to force one")
    print(f"camera '{a.name}' is index {a.index}")
if a.index is not None:
    r = open_cam(a.index)
    cap = r[0] if r else None
else:                                   # the built-in MacBook camera is 1920x1080 / 1280x720 too: prefer the USB one,
    found = []                          # which macOS usually lists after the built-in camera
    for i in range(4):
        r = open_cam(i)
        if r:
            found.append((i, r[1])); r[0].release()
    print("cameras:", found)
    if found:
        i = found[-1][0] if len(found) > 1 else found[0][0]
        cap = open_cam(i)[0]
        print(f"using camera index {i} (pass --index to choose another)")
if cap is None:
    raise SystemExit("no camera opened: allow Camera access for Terminal in System Settings > Privacy & Security")

LATEST = {"jpg": None, "t": 0.0}


def grab():
    while True:
        ok, f = cap.read()
        if ok:
            f = cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) if f.shape[1] > 640 else f
            LATEST["jpg"] = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            LATEST["t"] = time.time()
        else:
            time.sleep(0.01)


threading.Thread(target=grab, daemon=True).start()


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if LATEST["jpg"] is None:
            self.send_response(503); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("X-Frame-Time", str(LATEST["t"]))
        self.end_headers()
        self.wfile.write(LATEST["jpg"])

    def log_message(self, *args):
        pass


print(f"serving http://127.0.0.1:{a.port}/latest.jpg", flush=True)
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
