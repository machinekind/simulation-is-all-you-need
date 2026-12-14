#!/usr/bin/env python3
"""Lightweight Orbbec Gemini 305 Pure-Depth HTTP Server (macOS libuvc -> loopback HTTP).

On macOS, OrbbecSDK v2 (libuvc) requires root privileges to claim the UVC depth interface
from macOS UVCAssistant. Run this server in your Terminal with sudo:

    cd ~/Repos/soarm101 && sudo .venv/bin/python scripts/orbbec_depth_server.py

Then run the non-root robot controller (`scripts/real_depth_pick.py`) which reads calibrated
16-bit metric depth frames + camera intrinsics over http://127.0.0.1:8651 with < 3 ms latency.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import signal
import sys
import threading
import time

import cv2
import numpy as np
from pyorbbecsdk import Config, Context, OBSensorType, Pipeline


class OrbbecDepthServer:
    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        ctx = Context()
        devs = ctx.query_devices()
        if devs.get_count() == 0:
            raise RuntimeError("No Orbbec device detected on USB! Check USB cable / hub.")
        dev = devs.get_device_by_index(0)
        dinfo = dev.get_device_info()

        self.pipe = Pipeline()
        cfg = Config()
        profs = self.pipe.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        prof = None
        try:
            prof = profs.get_video_stream_profile(width, height, profs.get_default_video_stream_profile().get_format(), fps)
        except Exception:
            prof = profs.get_default_video_stream_profile()
        cfg.enable_stream(prof)
        self.pipe.start(cfg)

        cp = self.pipe.get_camera_param()
        di = cp.depth_intrinsic
        fovy = math.degrees(2.0 * math.atan(di.height / (2.0 * di.fy)))
        fovx = math.degrees(2.0 * math.atan(di.width / (2.0 * di.fx)))

        self.info = {
            "name": dinfo.get_name(),
            "firmware": dinfo.get_firmware_version(),
            "serial": dinfo.get_serial_number(),
            "width": int(di.width),
            "height": int(di.height),
            "fps": int(prof.get_fps()),
            "fx": float(di.fx),
            "fy": float(di.fy),
            "cx": float(di.cx),
            "cy": float(di.cy),
            "fovx_deg": round(fovx, 2),
            "fovy_deg": round(fovy, 2),
            "depth_scale_m": 0.001,
        }
        print(f"[orbbec] Connected: {self.info['name']} (fw={self.info['firmware']}, sn={self.info['serial']})", flush=True)
        print(f"[orbbec] Depth stream: {self.info['width']}x{self.info['height']} @ {self.info['fps']} fps | "
              f"FOV={self.info['fovx_deg']}H x {self.info['fovy_deg']}V deg | fx={di.fx:.1f} fy={di.fy:.1f}", flush=True)

        self.lock = threading.Lock()
        self.latest_u16: np.ndarray | None = None
        self.latest_scale_m: float = 0.001
        self.latest_t: float = 0.0
        self.frame_count: int = 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        logged_first = False
        while not self._stop.is_set():
            try:
                fs = self.pipe.wait_for_frames(500)
                if fs is None:
                    continue
                df = fs.get_depth_frame()
                if df is None:
                    continue
                w, h = df.get_width(), df.get_height()
                scale_mm = float(df.get_depth_scale())
                # Orbbec SDK v2 get_depth_scale() returns mm per count (typically 1.0 or 0.1 mm -> /1000 for meters)
                scale_m = scale_mm / 1000.0 if scale_mm >= 0.01 else scale_mm
                u16 = np.frombuffer(df.get_data(), dtype=np.uint16).reshape(h, w).copy()
                t_now = time.time()
                with self.lock:
                    self.latest_u16 = u16
                    self.latest_scale_m = scale_m
                    self.latest_t = t_now
                    self.frame_count += 1
                    self.info["depth_scale_m"] = scale_m
                    self.info["width"] = w
                    self.info["height"] = h
                if not logged_first and self.frame_count >= 5:
                    d_m = u16.astype(np.float32) * scale_m
                    v = (d_m >= 0.04) & (d_m <= 1.2)
                    med = float(np.median(d_m[v])) * 100.0 if v.any() else 0.0
                    print(f"[orbbec] Streaming OK: valid={100*v.mean():.1f}% | median={med:.1f} cm | scale={scale_m*1000:.3f} mm/LSB",
                          flush=True)
                    logged_first = True
            except Exception as e:
                print(f"[orbbec] frame err: {e}", flush=True)
                time.sleep(0.05)

    def get_latest(self):
        with self.lock:
            return self.latest_u16, self.latest_scale_m, self.latest_t, self.frame_count

    def close(self):
        self._stop.set()
        self._th.join(timeout=2.0)
        try:
            self.pipe.stop()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Orbbec Gemini 305 Pure-Depth HTTP Server")
    ap.add_argument("--port", type=int, default=8651)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    cam = OrbbecDepthServer(width=args.width, height=args.height, fps=args.fps)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            if self.path == "/info":
                payload = json.dumps(cam.info).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/depth.npz":
                u16, sc, t_w, seq = cam.get_latest()
                if u16 is None:
                    self.send_error(503, "No depth frame yet")
                    return
                buf = io.BytesIO()
                np.savez(buf, depth_u16=u16, scale_m=np.float64(sc), t_wall=np.float64(t_w), seq=np.int64(seq))
                payload = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/preview.jpg":
                u16, sc, _, _ = cam.get_latest()
                if u16 is None:
                    self.send_error(503, "No depth frame yet")
                    return
                d_m = u16.astype(np.float32) * sc
                v = (d_m >= 0.04) & (d_m <= 0.80)
                u8 = np.clip((1.0 - np.clip(d_m / 0.50, 0.0, 1.0)) * 255.0, 0, 255).astype(np.uint8)
                cm = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
                cm[~v] = (20, 20, 25)
                ok, jpg = cv2.imencode(".jpg", cm, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                payload = jpg.tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_error(404)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[orbbec] Serving pure depth on http://127.0.0.1:{args.port}/ (endpoints: /info, /depth.npz, /preview.jpg)", flush=True)

    def _shutdown(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    try:
        srv.serve_forever()
    finally:
        cam.close()
        print("[orbbec] Stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
