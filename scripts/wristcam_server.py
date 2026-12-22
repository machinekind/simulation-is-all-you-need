"""USB wrist camera HTTP server: serves the newest JPEG frame at http://127.0.0.1:8650/latest.jpg.

Usage:
  macOS: .venv/bin/python scripts/wristcam_server.py --name "USB HD Camera"
  Linux: .venv/bin/python scripts/wristcam_server.py --backend opencv --index 0

On macOS, run from a terminal with Camera permission enabled (System Settings > Privacy & Security > Camera).
To list macOS camera names: `ffmpeg -f avfoundation -list_devices true -i ""`.
"""
from __future__ import annotations

import argparse
import platform
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

IS_MAC = platform.system() == "Darwin"

ap = argparse.ArgumentParser(description="USB wrist camera HTTP MJPEG server")
ap.add_argument("--index", type=int, default=None, help="camera device index (opencv backend; default 0 on Linux)")
ap.add_argument("--name", default="USB HD Camera", help="macOS AVFoundation camera name")
ap.add_argument("--backend", choices=("ffmpeg", "opencv"), default=("ffmpeg" if IS_MAC else "opencv"))
ap.add_argument("--port", type=int, default=8650)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()

LATEST = {"jpg": None, "t": 0.0}
NO_CAM = (
    "no camera opened. On macOS, grant Camera permission to your terminal app and check device names with "
    '`ffmpeg -f avfoundation -list_devices true -i ""`. On Linux, pass `--backend opencv --index 0`.'
)


def ffmpeg_cmd(size):
    c = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-framerate", str(a.fps)]
    if size:
        c += ["-video_size", f"{size[0]}x{size[1]}"]
    return c + ["-i", f"{a.name}:none", "-vf", "scale=640:-2", "-f", "mjpeg", "-q:v", "3", "pipe:1"]


def run_ffmpeg(size):
    p = subprocess.Popen(ffmpeg_cmd(size), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    first = {"shape": None, "black": 0}

    def pump():
        buf = b""
        while True:
            chunk = p.stdout.read(65536)
            if not chunk:
                return
            buf += chunk
            while True:
                s = buf.find(b"\xff\xd8")
                e = buf.find(b"\xff\xd9", s + 2) if s >= 0 else -1
                if s < 0 or e < 0:
                    if s > 0:
                        buf = buf[s:]
                    break
                jpg, buf = buf[s:e + 2], buf[e + 2:]
                if first["shape"] is None:
                    f = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if f is None or f.max() <= 8:
                        first["black"] += 1
                        continue
                    first["shape"] = f.shape
                LATEST["jpg"], LATEST["t"] = jpg, time.time()

    threading.Thread(target=pump, daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < 8:
        if first["shape"] is not None:
            return p, first["shape"]
        if p.poll() is not None:
            break
        time.sleep(0.1)
    p.kill()
    err = p.stderr.read().decode(errors="replace").strip().splitlines()[-3:] if p.stderr else []
    why = "; ".join(err) or (f"{first['black']} black frames" if first["black"] else "no frames in 8 s")
    return None, why


def start_ffmpeg():
    for size in [(a.width, a.height), (640, 480), None]:
        try:
            p, info = run_ffmpeg(size)
        except FileNotFoundError:
            raise SystemExit("ffmpeg not found on PATH; install ffmpeg or pass `--backend opencv --index 0`")
        if p is not None:
            print(f"ffmpeg: '{a.name}' streaming ({info[1]}x{info[0]})", flush=True)
            return p
        print(f"  ffmpeg @ {size or 'default'}: {info}", flush=True)
    raise SystemExit(NO_CAM)


def open_cam(i, tries=2):
    api = cv2.CAP_AVFOUNDATION if IS_MAC else cv2.CAP_V4L2
    for wh in [(a.width, a.height), (640, 480), (1920, 1080), None]:
        for t in range(tries):
            cap = cv2.VideoCapture(i, api)
            if not cap.isOpened():
                cap = cv2.VideoCapture(i)
            if not cap.isOpened():
                print(f"  index {i}: open failed (attempt {t + 1}/{tries})")
                time.sleep(1.5)
                continue
            if wh:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, wh[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, wh[1])
            got = False
            for _ in range(50):
                ok, f = cap.read()
                if ok and f is not None:
                    got = True
                    if f.max() > 8:
                        print(f"  index {i}: frames {f.shape[1]}x{f.shape[0]}, mean brightness {f.mean():.0f}")
                        return cap
                time.sleep(0.1)
            print(f"  index {i} @ {wh or 'default'}: " + ("frames are all black" if got else "no frames"))
            cap.release()
            if got:
                break
    return None


def index_by_name(name):
    import re
    if not IS_MAC:
        return 0
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=20,
        ).stderr
    except (OSError, subprocess.TimeoutExpired):
        return None
    for m in re.finditer(r"\[(\d+)\] (.+)", out.split("audio devices")[0]):
        if m.group(2).strip() == name:
            return int(m.group(1))
    return None


def start_opencv():
    if a.index is None:
        a.index = index_by_name(a.name)
        if a.index is None:
            raise SystemExit(f"camera '{a.name}' not found; pass --index N")
        print(f"camera '{a.name}' -> index {a.index}")
    cap = open_cam(a.index)
    if cap is None:
        raise SystemExit(NO_CAM)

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
    return cap


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path.startswith("/latest.jpg"):
            jpg, t = LATEST["jpg"], LATEST["t"]
            if jpg is None:
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("X-Frame-Time", f"{t:.3f}")
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)
        else:
            self.send_response(404)
            self.end_headers()


def main():
    res = start_ffmpeg() if (a.backend == "ffmpeg" and IS_MAC) else start_opencv()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"wristcam server listening on http://127.0.0.1:{a.port}/latest.jpg", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(res, "kill"):
            res.kill()
        elif hasattr(res, "release"):
            res.release()


if __name__ == "__main__":
    main()
