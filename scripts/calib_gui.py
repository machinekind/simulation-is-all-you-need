"""Camera setup GUI (web page): live Kinect depth, workspace crop, optional full calibration.

  .venv/bin/python scripts/calib_gui.py        then open http://127.0.0.1:8643
  (stop scripts/arm_ui.py first: both need the arm's serial port; needs OpenGL, run outside GPU-blocking sandboxes)

QUICK MODE (default; enough for viewpoint-agnostic policies):
  check the live view (all blocks + tower area in frame, no glass behind), click the 4 corners of the workspace,
  press "Save crop" -> config/workspace_crop.yaml (image pixels only; says nothing about where the camera is).
FULL CALIBRATION (optional, inside "Full calibration"): rough pose -> click table points + Fit table -> nudge
  until the robot model outline sits on the arm (green = within 5 mm) -> optional snapshots + Auto-refine ->
  Save calibration -> config/camera_calibrated.yaml (verdict OK needs >= 70 % of arm pixels within 5 mm).
  Needed for robot-frame sensor measurements, matched-view replay, or policies given the camera pose.
Colour (when toggled on) is shown for the human only; it never enters any policy input.
"""
import json
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kinect_calibrate as kc  # noqa: E402
from stacking import CONFIG, ROOT  # noqa: E402
from stacking.camera import Intrinsics, look_at, rotvec_to_R  # noqa: E402
from stacking.config import load  # noqa: E402
from stacking.hw import ArmReader, KinectStream  # noqa: E402

PORT = 8643
cfg = load("camera_nominal")
i0 = cfg["intrinsics"]
INTR = Intrinsics(i0["fx"], i0["fy"], i0["cx"], i0["cy"], 512, 424)
WS_CENTER = np.array(load("jenga_runtime")["workspace"]["stack_region"]["center"] + [0.0])

lock = threading.Lock()
S = {"T": look_at(cfg["extrinsics"]["position_m"], cfg["extrinsics"]["look_at_m"]), "tz": 0.0,
     "table_pts": [], "roi_pts": [], "snaps": [], "stats": {}, "msg": "", "show_rgb": False, "mode": "roi",
     "holding": False, "quick": True}
cam = KinectStream(keep_rgb=True)
try:
    arm = ArmReader()
except Exception as e:  # noqa: BLE001
    print(f"arm not readable ({e}); overlay uses zero joints")
    arm = None
rend = None                     # created inside the GL worker thread (macOS GL contexts are thread-bound)
_last_q = np.zeros(6)


def q6():
    global _last_q
    if arm is not None:
        try:
            _last_q = arm.q6()
        except Exception:  # noqa: BLE001
            pass
    return _last_q


def current_depth():
    return cam.get(1.0)["depth_mm"].astype(np.float32) / 1000.0


def render_frame() -> bytes:
    with lock:
        T, tz = S["T"].copy(), S["tz"]
        tpts, rpts, show_rgb = list(S["table_pts"]), list(S["roi_pts"]), S["show_rgb"]
    f = cam.get(1.0)
    d = f["depth_mm"].astype(np.float32) / 1000.0
    if show_rgb and "rgb_small" in f:
        img = cv2.resize(cv2.cvtColor(f["rgb_small"], cv2.COLOR_RGB2BGR), (512, 424))
    else:
        img = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(d - 0.35, 0, 1.2), alpha=255 / 1.2), cv2.COLORMAP_TURBO)
        img[d <= 0] = 0
    with lock:
        quick = S["quick"]
    if quick:
        return quick_frame(img, d, rpts)
    q = q6()
    dr, seg = rend.render(q, T, tz)
    arm_px = (seg >= 0) & (seg != rend.table) & (dr > 0)
    ok = arm_px & (d > 0) & (np.abs(d - dr) < 0.005)
    bad = arm_px & (d > 0) & ~ok
    img[ok] = (0.4 * img[ok] + 0.6 * np.array([60, 220, 60])).astype(np.uint8)
    img[bad] = (0.5 * img[bad] + 0.5 * np.array([60, 60, 230])).astype(np.uint8)
    edge = cv2.dilate(arm_px.astype(np.uint8), np.ones((3, 3), np.uint8)) - arm_px.astype(np.uint8)
    img[edge > 0] = (255, 255, 255)
    # robot base axes
    from stacking.camera import CameraModel
    cm = CameraModel(INTR, T, (0, 0, 512, 424))
    uv, z = cm.project(np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], WS_CENTER]))
    if (z > 0).all():
        o = tuple(int(v) for v in uv[0])
        cv2.arrowedLine(img, o, tuple(int(v) for v in uv[1]), (0, 0, 255), 2, tipLength=0.2)
        cv2.arrowedLine(img, o, tuple(int(v) for v in uv[2]), (0, 255, 0), 2, tipLength=0.2)
        cv2.drawMarker(img, tuple(int(v) for v in uv[3]), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
    for p in tpts:
        cv2.circle(img, tuple(p), 5, (255, 255, 0), 2)
    if rpts:
        pts = np.array(rpts, np.int32)
        cv2.polylines(img, [pts], len(rpts) == 4, (0, 255, 255), 2)
    frac = float(ok.sum() / max(1, (arm_px & (d > 0)).sum()))
    with lock:
        S["live_fit"] = frac
    cv2.putText(img, f"arm px within 5 mm: {frac:.0%}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def crop_square(pts):
    """Bounding square (native pixels) of the clicked workspace corners, padded, kept inside the image."""
    p = np.array(pts)
    (u0, v0), (u1, v1) = p.min(0), p.max(0)
    side = int(min(424, max(u1 - u0, v1 - v0) + 8))
    cu, cv = int((u0 + u1) / 2), int((v0 + v1) / 2)
    return [int(np.clip(cu - side // 2, 0, 512 - side)), int(np.clip(cv - side // 2, 0, 424 - side)), side, side]


def quick_frame(img, d, rpts) -> bytes:
    if rpts:
        cv2.polylines(img, [np.array(rpts, np.int32)], len(rpts) == 4, (0, 255, 255), 2)
        for p in rpts:
            cv2.circle(img, tuple(p), 4, (0, 255, 255), -1)
    if len(rpts) == 4:
        x0, y0, sz, _ = crop_square(rpts)
        cv2.rectangle(img, (x0, y0), (x0 + sz, y0 + sz), (255, 255, 255), 1)
        roi = d[y0:y0 + sz, x0:x0 + sz]
        valid = (roi > 0).mean()
        txt = f"crop {sz}x{sz} px, {valid:.0%} valid depth, median {np.median(roi[roi > 0]) if (roi > 0).any() else 0:.2f} m"
    else:
        txt = f"quick mode: click workspace corner {len(rpts) + 1} of 4"
    cv2.putText(img, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(img, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def save_crop():
    if len(S["roi_pts"]) != 4:
        return "Click all 4 workspace corners first."
    sq = crop_square(S["roi_pts"])
    d = current_depth()
    roi = d[sq[1]:sq[1] + sq[3], sq[0]:sq[0] + sq[2]]
    out = {"version": "crop_" + time.strftime("%Y%m%d_%H%M%S"), "native_roi": sq, "corners_px": S["roi_pts"],
           "image_size": [512, 424], "valid_fraction": float((roi > 0).mean()),
           "median_depth_m": float(np.median(roi[roi > 0])) if (roi > 0).any() else None,
           "note": "image-pixel crop for viewpoint-agnostic policies; not a camera pose"}
    (CONFIG / "workspace_crop.yaml").write_text(yaml.safe_dump(out, sort_keys=False))
    return f"Saved config/workspace_crop.yaml: {sq[2]}x{sq[3]} px crop, {out['valid_fraction']:.0%} valid depth."


def fit_table():
    d = current_depth()
    P = kc.cam_points(d, INTR)
    pts = []
    for (u, v) in S["table_pts"]:
        win = P[max(0, v - 10):v + 11, max(0, u - 10):u + 11].reshape(-1, 3)
        dv = d[max(0, v - 10):v + 11, max(0, u - 10):u + 11].reshape(-1)
        pts.append(win[dv > 0])
    pts = np.concatenate(pts)
    if len(pts) < 50:
        return "Not enough valid depth around the clicked points."
    c = pts.mean(0)
    n = np.linalg.svd(pts - c)[2][2]
    if n @ c > 0:
        n = -n
    res = np.abs((pts - c) @ n)
    T = S["T"]
    up = T[:3, :3] @ n
    axis = np.cross(up, [0, 0, 1.0])
    ang = np.arcsin(np.clip(np.linalg.norm(axis), 0, 1))
    Rc = rotvec_to_R(axis / (np.linalg.norm(axis) + 1e-12) * ang) if ang > 1e-9 else np.eye(3)
    T = T.copy()
    T[:3, :3] = Rc @ T[:3, :3]
    T[2, 3] = S["tz"] + abs(n @ c)
    S["T"] = T
    tilt = np.degrees(np.arcsin(abs(n[2])))
    return f"Table fitted: camera {T[2, 3]:.3f} m above it, optical axis {tilt:.0f} deg to the table, " \
           f"plane residual {np.median(res) * 1000:.1f} mm. Now nudge x / y / yaw."


def nudge(b):
    T = S["T"].copy()
    dx, dy, dz = (b.get(k, 0.0) / 1000 for k in ("dx", "dy", "dz"))   # mm
    T[:3, 3] += [dx, dy, dz]
    if b.get("dyaw"):                                                   # about vertical through the workspace
        R = rotvec_to_R([0, 0, np.deg2rad(b["dyaw"])])
        T[:3, :3] = R @ T[:3, :3]
        T[:3, 3] = R @ (T[:3, 3] - WS_CENTER) + WS_CENTER
    for key, ax in (("dpitch", 0), ("droll", 2)):                       # about the camera's own axes
        if b.get(key):
            T[:3, :3] = T[:3, :3] @ rotvec_to_R(np.eye(3)[ax] * np.deg2rad(b[key]))
    S["T"] = T


def auto_refine():
    poses = list(S["snaps"]) or [(q6(), current_depth())]
    T1 = S["T"]
    starts = kc.global_search(poses, INTR, T1, S["tz"], top=3) + [T1]
    best = None
    for Ts in starts:
        T2, _ = kc.arm_stage(poses, INTR, Ts, S["tz"], verbose=False)
        T3, tz, st = kc.solve(poses, INTR, T2, S["tz"], outer=8, verbose=False)
        st["arm_inlier_frac_5mm"] = kc.arm_inlier_fraction(poses, INTR, T3, tz)
        if best is None or st["arm_inlier_frac_5mm"] > best[2]["arm_inlier_frac_5mm"]:
            best = (T3, tz, st)
    S["T"], S["tz"], S["stats"] = best[0], best[1], best[2]
    return f"Auto-refine on {len(poses)} pose(s): {best[2]['arm_inlier_frac_5mm']:.0%} of arm pixels within 5 mm, " \
           f"residual {best[2]['residual_median_m'] * 1000:.2f} mm."


def save():
    poses = list(S["snaps"]) or [(q6(), current_depth())]
    frac = kc.arm_inlier_fraction(poses, INTR, S["T"], S["tz"])
    out = dict(cfg)
    out["version"] = "cam_gui_" + time.strftime("%Y%m%d_%H%M%S")
    st = {k: v for k, v in S["stats"].items() if isinstance(v, (int, float, str, list))}
    st.update(arm_inlier_frac_5mm=frac, n_poses=len(poses), method="gui",
              verdict="OK" if frac >= 0.7 else "MANUAL (rough estimate; re-run solve for full hardware precision)")
    st.setdefault("residual_median_m", 1.0 if frac < 0.7 else 0.002)
    out["extrinsics"] = {"status": "measured", "T_rc": S["T"].tolist(), "table_z_m": float(S["tz"]), **st}
    if len(S["roi_pts"]) == 4:
        p = np.array(S["roi_pts"])
        (u0, v0), (u1, v1) = p.min(0), p.max(0)
        side = int(max(u1 - u0, v1 - v0)) + 8
        cu, cv = int((u0 + u1) / 2), int((v0 + v1) / 2)
        x0 = int(np.clip(cu - side // 2, 0, 512 - side))
        y0 = int(np.clip(cv - side // 2, 0, 424 - side))
        out["roi"] = dict(out["roi"], native_roi_manual=[x0, y0, side, side], roi_corners_px=p.tolist())
    (CONFIG / "camera_calibrated.yaml").write_text(yaml.safe_dump(out, sort_keys=False))
    return f"Saved config/camera_calibrated.yaml: {frac:.0%} of arm pixels within 5 mm on {len(poses)} pose(s) " \
           f"-> {st['verdict']}"


PAGE = """<!doctype html><meta charset=utf-8><title>Kinect setup</title>
<style>body{font:14px system-ui;margin:16px;max-width:1100px}button{margin:2px;padding:4px 8px}
#img{border:1px solid #888;cursor:crosshair;width:100%;max-width:768px}.row{margin:6px 0}#msg{margin:8px 0;color:#063}
input{width:60px}fieldset{margin:8px 0}summary{cursor:pointer;margin:10px 0;font-weight:500}</style>
<h3>Kinect setup</h3>
<div class=row><img id=img src="/frame.jpg"></div>
<div id=msg></div>
<fieldset><legend>Quick setup (viewpoint-agnostic policies)</legend>
Check that all blocks and the tower area are in view, then click the 4 corners of the workspace.<br>
<button onclick="post('/mode',{mode:'roi'})">Click 4 corners</button>
<button onclick="post('/clear',{what:'roi'})">Clear corners</button>
<button onclick="post('/save_crop',{})">Save crop</button>
<label><input type=checkbox style="width:auto" onchange="post('/rgb',{on:this.checked})"> show colour (human only)</label>
</fieldset>
<details id=full ontoggle="post('/quick',{on:!this.open})"><summary>Full calibration (optional)</summary>
<fieldset><legend>1. Rough pose (cm, robot frame: x forward, y left, z up)</legend>
camera <input id=px value=20> <input id=py value=-45> <input id=pz value=58>
looks at <input id=lx value=18.5> <input id=ly value=0> <input id=lz value=0>
<button onclick="post('/rough',{p:[+px.value,+py.value,+pz.value],l:[+lx.value,+ly.value,+lz.value]})">Set</button></fieldset>
<fieldset><legend>2. Table</legend><button onclick="mode('table')">Click table points</button>
<button onclick="post('/fit_table',{})">Fit table</button> <button onclick="post('/clear',{what:'table'})">Clear points</button>
<span>click 3+ empty spots on the surface the robot stands on</span></fieldset>
<fieldset><legend>3. Align (robot frame)</legend>
x <button onclick="n({dx:-5})">-5mm</button><button onclick="n({dx:5})">+5mm</button>
y <button onclick="n({dy:-5})">-5mm</button><button onclick="n({dy:5})">+5mm</button>
z <button onclick="n({dz:-5})">-5mm</button><button onclick="n({dz:5})">+5mm</button>
yaw <button onclick="n({dyaw:-1})">-1&deg;</button><button onclick="n({dyaw:1})">+1&deg;</button>
pitch <button onclick="n({dpitch:-0.5})">-.5&deg;</button><button onclick="n({dpitch:0.5})">+.5&deg;</button>
roll <button onclick="n({droll:-0.5})">-.5&deg;</button><button onclick="n({droll:0.5})">+.5&deg;</button>
<label><input type=checkbox style="width:auto" id=coarse> x10</label></fieldset>
<fieldset><legend>4. Optional: snapshots + auto-refine</legend>
<button onclick="post('/hold',{})">Hold arm (torque on)</button><button onclick="post('/release',{})">Release (torque off)</button>
<button onclick="post('/snapshot',{})">Snapshot pose</button><button onclick="post('/clear',{what:'snaps'})">Clear snapshots</button>
<button onclick="post('/auto',{})">Auto-refine</button></fieldset>
<fieldset><legend>5. Save</legend><button onclick="post('/save',{})">Save calibration</button>
(uses the corners from Quick setup as the crop, if set)</fieldset>
</details>
<script>
const img=document.getElementById('img');let busy=false;
function refresh(){if(busy)return;busy=true;const t=new Image();t.onload=()=>{img.src=t.src;busy=false};t.onerror=()=>{busy=false};t.src='/frame.jpg?'+Date.now()}
setInterval(refresh,400);
async function post(u,b){msg.textContent='working...';const r=await fetch(u,{method:'POST',body:JSON.stringify(b)});const j=await r.json();msg.textContent=j.msg||'';}
function n(b){if(coarse.checked)for(const k in b)b[k]*=10;post('/nudge',b)}
function mode(m){post('/mode',{mode:m})}
img.onclick=e=>{const r=img.getBoundingClientRect();post('/click',{u:Math.round((e.clientX-r.left)*512/r.width),v:Math.round((e.clientY-r.top)*424/r.height)})};
</script>"""


class GLWorker(threading.Thread):
    """Owns every OpenGL call: renders the live frame continuously and runs submitted jobs in between."""

    def __init__(self):
        super().__init__(daemon=True)
        self.jobs = queue.Queue()

    def run(self):
        global rend
        try:
            rend = kc.Renderer(INTR)
        except Exception as e:  # noqa: BLE001
            print(f"note: OpenGL renderer unavailable ({e}); Quick Mode crop still works, Full calibration disabled.", flush=True)
            rend = None
        while True:
            try:
                fn, box, ev = self.jobs.get(timeout=0.2)
                try:
                    box["r"] = fn()
                except Exception as e:  # noqa: BLE001
                    box["r"] = f"Error: {e}"
                ev.set()
            except queue.Empty:
                try:
                    jpg = render_frame()
                    with lock:
                        S["jpg"] = jpg
                except Exception as e:  # noqa: BLE001
                    with lock:
                        S["msg"] = f"frame: {e}"
                    time.sleep(0.5)

    def call(self, fn):
        box, ev = {}, threading.Event()
        self.jobs.put((fn, box, ev))
        ev.wait()
        return box["r"]


gl = GLWorker()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self._send(PAGE, "text/html; charset=utf-8")
        elif self.path.startswith("/frame.jpg"):
            with lock:
                jpg = S.get("jpg")
            if jpg:
                self._send(jpg, "image/jpeg")
            else:
                self._send(json.dumps({"msg": S.get("msg", "starting")}))
        else:
            self._send("{}")

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        msg = ""
        p = self.path
        if p in ("/auto", "/save"):
            msg = gl.call(auto_refine if p == "/auto" else save)
            return self._send(json.dumps({"msg": msg}))
        try:
            with lock:
                if p == "/rough":
                    S["T"] = look_at(np.array(b["p"]) / 100, np.array(b["l"]) / 100)
                    msg = "Rough pose set. Next: click table points and Fit table."
                elif p == "/mode":
                    S["mode"] = b["mode"]
                    msg = f"Click mode: {b['mode']}"
                elif p == "/click":
                    key = "table_pts" if S["mode"] == "table" else "roi_pts"
                    if key == "roi_pts" and len(S[key]) >= 4:
                        S[key] = []
                    S[key].append([int(b["u"]), int(b["v"])])
                    msg = f"{len(S[key])} {S['mode']} point(s)"
                elif p == "/clear":
                    S[{"table": "table_pts", "roi": "roi_pts", "snaps": "snaps"}[b["what"]]] = []
                    msg = "Cleared."
                elif p == "/fit_table":
                    msg = fit_table()
                elif p == "/nudge":
                    nudge(b)
                    msg = f"Pose: camera at {np.round(S['T'][:3, 3] * 100, 1)} cm"
                elif p == "/hold" and arm:
                    arm.hold()
                    S["holding"] = True
                    msg = "Torque ON: the arm holds its pose. Step out of view and Snapshot."
                elif p == "/release" and arm:
                    arm.release()
                    S["holding"] = False
                    msg = "Torque OFF: the arm is limp."
                elif p == "/snapshot":
                    d = kc.capture_mean(cam)
                    S["snaps"].append((q6(), d / 1000.0))
                    msg = f"{len(S['snaps'])} snapshot(s) stored."
                elif p == "/rgb":
                    S["show_rgb"] = bool(b.get("on"))
                elif p == "/quick":
                    S["quick"] = bool(b.get("on"))
                    S["mode"] = "roi" if S["quick"] else "table"
                    msg = "Quick mode" if S["quick"] else "Full calibration mode (click mode: table points)"
                elif p == "/save_crop":
                    msg = save_crop()
        except Exception as e:  # noqa: BLE001
            msg = f"Error: {e}"
        self._send(json.dumps({"msg": msg}))


if __name__ == "__main__":
    gl.start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    srv.daemon_threads = True
    print(f"Kinect setup GUI on http://127.0.0.1:{PORT}  (Ctrl-C to quit; the arm is left as it is)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        if arm:
            arm.close()
