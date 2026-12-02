"""Live view of every real policy input, built with the robot's own code path (no arm needed).

  .venv/bin/python scripts/live_inputs.py [--port 8660] [--px 196]     then open http://localhost:8660

Rows: Kinect | wrist. Kinect: colour of the policy crop (mapped per depth pixel, holes included), raw depth crop
(black = no return), policy depth input before / after the Depth-Anything hole fill. Wrist: camera frame (centre
square the policy uses), Depth Anything relative inverse depth, normalised policy input. RGB panels are for you;
the policy only ever gets the depth panels. Needs the wrist stream (scripts/diag/wristcam_web.py, Stream button).
Holds the Kinect: stop it before scripts/hw_eval.py.
"""
import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stacking import CONFIG  # noqa: E402
from stacking.camera import CameraModel  # noqa: E402
from stacking.config import camera_config, load  # noqa: E402
from stacking.da_obs import DAProcessor  # noqa: E402
from stacking.hw import KinectStream  # noqa: E402
from stacking.preprocess import DepthPreprocessor  # noqa: E402
from stacking.wrist_live import WristRGBStream  # noqa: E402

PAGE = b"""<!doctype html><html><head><meta charset=utf-8><title>Live policy inputs</title>
<style>body{background:#111;color:#ddd;font:13px system-ui;margin:12px}img{max-width:100%;image-rendering:pixelated}</style>
</head><body><div>Live policy inputs (refreshes continuously). Top: Kinect. Bottom: wrist.</div>
<img src="/stream.mjpg"></body></html>"""
T = 240                                           # panel size


def turbo(x, lo, hi, mask=None):
    v = cv2.applyColorMap(np.clip((x - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    if mask is not None:
        v[~mask] = 0
    return cv2.resize(v, (T, T), interpolation=cv2.INTER_NEAREST)


def label(img, text):
    for c, w in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, w)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8660)
    ap.add_argument("--px", type=int, default=196, help="Depth Anything input size (as the policy was trained)")
    ap.add_argument("--wrist-px", type=int, default=364, help="wrist Depth Anything input size")
    ap.add_argument("--wrist-rgb", type=int, default=256, help="wrist RGB size fed to Depth Anything")
    a = ap.parse_args()
    cam = CameraModel.from_config(camera_config())
    crop = load(str(CONFIG / "workspace_crop.yaml"))
    cam.roi = tuple(int(v) for v in crop["native_roi"])
    task = load("task_v1")
    pre = DepthPreprocessor(cam, 96, ref_point=(*task["workspace"]["stack_region"]["center"], 0.03))
    kin = KinectStream(keep_color=True)
    wr = WristRGBStream()
    dap = DAProcessor(px=a.px, wrist_px=a.wrist_px)
    state = {"jpg": None, "fps": 0.0, "err": ""}
    z_ref_set = [False]

    def loop():
        t_last = time.time()
        while True:
            try:
                f = kin.get(0.5)
                roi = pre.crop_native(f["depth_mm"] / 1000.0)
                if not z_ref_set[0] and (roi > 0).any():      # hardware convention without a pose
                    pre.z_ref = float(np.median(roi[roi > 0])); z_ref_set[0] = True
                d_obs = pre(roi)
                krgb = kin.color_for_depth_roi(f["color"], roi, cam.roi)
                wf = wr.get(1.0)
                rgb = wf["rgb"]; h, w = rgb.shape[:2]
                sq = rgb[:, (w - h) // 2:(w - h) // 2 + h]
                k128 = cv2.resize(krgb, (128, 128), interpolation=cv2.INTER_AREA)
                w128 = cv2.resize(sq, (a.wrist_rgb, a.wrist_rgb), interpolation=cv2.INTER_AREA)
                rel_w = dap.rel_inv(w128.transpose(2, 0, 1)[None], px=a.wrist_px)[0].cpu().numpy()
                out = dap({"depth": d_obs[None].copy(), "kinect_rgb": k128.transpose(2, 0, 1)[None],
                           "wrist_rgb": w128.transpose(2, 0, 1)[None]})
                m = d_obs[1] > 0.5
                ok = roi > 0
                lo, hi = (np.percentile(roi[ok], 2), np.percentile(roi[ok], 98)) if ok.any() else (0.4, 1.2)
                row1 = [label(cv2.resize(cv2.cvtColor(krgb, cv2.COLOR_RGB2BGR), (T, T)), "Kinect colour (crop)"),
                        label(turbo(roi, lo, hi, ok), f"Kinect raw depth ({ok.mean():.0%} valid)"),
                        label(turbo(d_obs[0], -1.5, 1.5, m), "policy depth, before fill"),
                        label(turbo(out["depth"][0, 0], -1.5, 1.5), "policy depth, filled (DA)")]
                row2 = [label(cv2.resize(cv2.cvtColor(sq, cv2.COLOR_RGB2BGR), (T, T)),
                              f"wrist RGB (age {wf['age_s'] * 1000:.0f} ms)"),
                        label(turbo(rel_w, rel_w.min(), rel_w.max()), "wrist Depth Anything"),
                        label(turbo(out["wrist"][0, 0], -1.5, 3.0), "wrist policy input"),
                        label(np.zeros((T, T, 3), np.uint8), f"{state['fps']:.1f} fps")]
                img = np.vstack([np.hstack(row1), np.hstack(row2)])
                state["jpg"] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                now = time.time(); state["fps"] = 0.8 * state["fps"] + 0.2 / max(now - t_last, 1e-3); t_last = now
                state["err"] = ""
            except Exception as e:  # noqa: BLE001
                state["err"] = repr(e)
                err = np.zeros((2 * T, 4 * T, 3), np.uint8)
                label(err, f"waiting: {state['err'][:90]}")
                state["jpg"] = cv2.imencode(".jpg", err)[1].tobytes()
                time.sleep(0.3)

    threading.Thread(target=loop, daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        j = state["jpg"]
                        if j:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    return
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers()
            self.wfile.write(PAGE)

        def log_message(self, *args):
            pass

    print(f"http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
