"""Full-frame Kinect live view for placing the camera (no arm needed).

  .venv/bin/python scripts/kinect_view.py [--port 8670]      then open http://localhost:8670

Left: depth (un-mirrored, 0.4 m red ... 1.6 m blue, black = no return). Magenta = pixels nearer than 0.5 m (below
the Kinect's minimum range: move the camera back until the workspace has none). Cyan = depth edges of the reference
view from the last self-calibration (config/rig_selfcal_ref.npz); white box = the workspace (x 11-29 cm, y +-17 cm)
and robot base as that calibration saw them. If you move the camera these ghosts stay put: that is fine, the next
scripted_tower.py run re-calibrates on its own. Right: colour. Holds the Kinect: stop it (Ctrl-C) before arm runs.
"""
import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stacking import kinect_selfcal as ks  # noqa: E402
from stacking.hw import KinectStream  # noqa: E402


def edges(d):
    z = cv2.medianBlur(np.where(d > 0, d, 0).astype(np.float32), 5)
    g = np.hypot(cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3))
    return g > 0.15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8670)
    a = ap.parse_args()
    ref_edges, ghost, watch = None, [], None
    refp = ROOT / "config/rig_selfcal_ref.npz"
    if refp.exists():
        z = np.load(refp)
        dref = ks.unmirror(z["depth"].astype(np.float64))
        ref_edges = edges(dref)
        cal = ks.Calib(T=z["T"], plane=(z["n"], float(z["d"])))
        watch = ks.MoveWatch(cal, z["depth"])
        fx, fy, cx, cy = ks._intr()
        Ti = np.linalg.inv(cal.T)
        tz = ks.TABLE_Z_CAD

        def proj(P):
            Pc = np.asarray(P, float) @ Ti[:3, :3].T + Ti[:3, 3]
            return np.stack([fx * Pc[:, 0] / Pc[:, 2] + cx, fy * Pc[:, 1] / Pc[:, 2] + cy], 1)
        box = [[0.11, -0.17, tz], [0.29, -0.17, tz], [0.29, 0.17, tz], [0.11, 0.17, tz]]
        ghost.append(proj(box).astype(np.int32))
        circ = [[0.06 * np.cos(t), 0.06 * np.sin(t), tz] for t in np.linspace(0, 2 * np.pi, 24)]
        ghost.append(proj(circ).astype(np.int32))
    kin = KinectStream(keep_rgb=True)
    state = {"jpg": None}

    def worker():
        while True:
            try:
                f = kin.get(1.0)
            except Exception:  # noqa: BLE001
                time.sleep(0.1)
                continue
            dm = f["depth_mm"].astype(np.float32) / 1000.0
            d = ks.unmirror(dm.astype(np.float64))
            v = np.clip((d - 0.4) / 1.2, 0, 1)
            img = cv2.applyColorMap((255 - v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            img[d <= 0] = 0
            near = (d > 0) & (d < 0.5)
            img[near] = (255, 0, 255)
            if ref_edges is not None:
                img[ref_edges] = (255, 255, 0)
                for poly in ghost:
                    cv2.polylines(img, [poly], True, (255, 255, 255), 1, cv2.LINE_AA)
            msg = f"too close (<0.5 m): {near.mean() * 100:.1f} % of pixels"
            if watch is not None:
                moved, why = watch.check(dm)
                sh, _ = watch.shift_px(dm)
                msg2 = f"vs last calibration: {'MOVED - ' + why if moved else 'unchanged'} (shift {sh:.1f} px)"
            else:
                msg2 = "no reference calibration yet"
            img = cv2.resize(img, (768, 636), interpolation=cv2.INTER_NEAREST)
            for k, t in enumerate((msg, msg2)):
                cv2.putText(img, t, (8, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, t, (8, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            rgb = f.get("rgb_small")
            if rgb is not None:
                c = cv2.cvtColor(rgb[:, ::-1].copy(), cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
                if c.shape[2] == 4:
                    c = c[:, :, :3]
                c = cv2.resize(c, (int(c.shape[1] * 636 / c.shape[0]), 636))
                img = np.hstack([img, c])
            ok, j = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            state["jpg"] = j.tobytes()
            time.sleep(0.08)

    threading.Thread(target=worker, daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_GET(self):
            if self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                try:
                    while True:
                        j = state["jpg"]
                        if j:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n")
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    return
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<html><body style='margin:0;background:#111'><img src='/stream' style='width:100%'>"
                             b"</body></html>")

    import socket

    class H6(ThreadingHTTPServer):
        address_family = socket.AF_INET6
    try:                                   # browsers may resolve localhost to ::1 (IPv6) -- serve both loopbacks
        s6 = H6(("::1", a.port), H)
        threading.Thread(target=s6.serve_forever, daemon=True).start()
    except OSError as e:
        print(f"(no IPv6 loopback: {e})", flush=True)
    print(f"Kinect view: http://localhost:{a.port}  (or http://127.0.0.1:{a.port})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
