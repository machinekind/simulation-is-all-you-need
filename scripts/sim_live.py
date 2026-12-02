"""Watch policies act in the simulator, live in a browser (http://127.0.0.1:8644).

  .venv/bin/python scripts/sim_live.py                                   # composed grasp -> place (state diagnostic)
  .venv/bin/python scripts/sim_live.py --place runs/place_skill_v1_s0/latest.pt --rand full

Episodes start from blocks on the table. The grasp policy runs until the jaw angle says a block is held
(gripper commanded closed, jaw stopped open and still: measurable on the real arm), then the place policy
takes over. Left: RGB view (for humans). Right: the Kinect-like depth a depth policy would see.
These are PRIVILEGED-STATE diagnostic policies (they read simulator state); not deployable.
"""
import argparse
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking.control import GRIP_CLOSED_RAD  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.ppo import ActorCritic  # noqa: E402
from stacking.scene import renderer  # noqa: E402

W, H = 560, 420
state = {"jpg": None, "stats": Counter(), "ep": 0, "phase": "", "t": 0.0, "last": ""}
lock = threading.Lock()


def load(env, path):
    m = ActorCritic(env.observation_space, 5, "state")
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    m.eval()
    return m


def act(m, obs):
    with torch.no_grad():
        return m.dist({k: torch.as_tensor(v)[None] for k, v in obs.items()}).mean[0].numpy()


def worker(args):
    env = StackingEnv(stage=args.stage, obs_mode="depth", rand=args.rand, seed=args.seed)
    grasp, place = load(env, args.grasp), load(env, args.place)
    rr = renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.19, 0.02, 0.03]
    cam.distance, cam.azimuth, cam.elevation = 0.5, 130, -27
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    opt.sitegroup[:] = 0
    ep = 0
    while True:
        obs, _ = env.reset(seed=args.seed * 100000 + ep, options={"no_in_hand": True})
        phase, hold_k = "grasp", 0
        while True:
            t0 = time.time()
            obs, r, term, trunc, info = env.step(act(grasp if phase == "grasp" else place, obs))
            p = obs["proprio"]
            holding = p[17] < 0.5 and GRIP_CLOSED_RAD + 0.12 < p[5] < 0.35 and abs(p[28]) < 0.02
            hold_k = hold_k + 1 if holding else 0
            if phase == "grasp" and hold_k >= 8:
                phase = "place"
            rr.update_scene(env.data, camera=cam, scene_option=opt)
            rgb = cv2.cvtColor(rr.render(), cv2.COLOR_RGB2BGR)
            d = obs["depth"]
            dv = cv2.applyColorMap(np.clip((d[0] + 1.2) / 2.4 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            dv[d[1] < 0.5] = 0
            dv = cv2.resize(dv, (H, H), interpolation=cv2.INTER_NEAREST)
            txt = f"episode {ep + 1}  t={env.steps * env.dt:4.1f}s  skill: {phase}  tower {len(env.stack)}/{env.n_total}"
            for img, s, y in ((rgb, txt, 20), (rgb, "privileged-state diagnostic policy (sim only)", 40),
                              (dv, "Kinect-like depth (policy view)", 20)):
                cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            jpg = cv2.imencode(".jpg", np.hstack([rgb, dv]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            with lock:
                state.update(jpg=jpg, ep=ep, phase=phase)
            time.sleep(max(0.0, env.dt / args.speed - (time.time() - t0)))
            if term or trunc:
                st = env.stats
                res = ("aligned success" if st.success else "stable, misaligned" if st.placed_stable
                       else "collapse" if st.collapse else f"timeout ({phase})")
                with lock:
                    state["stats"][res] += 1
                    state["last"] = res + (f", error {st.place_err_xy[0] * 1000:.1f} mm" if st.place_err_xy else "")
                time.sleep(1.5)
                break
        ep += 1


PAGE = """<!doctype html><meta charset=utf-8><title>Sim live</title>
<style>body{font:14px system-ui;margin:12px;background:#111;color:#ddd}img{max-width:100%}</style>
<img src="/stream"><div id=s></div>
<script>setInterval(async()=>{const j=await (await fetch('/stats')).json();
document.getElementById('s').textContent='last: '+j.last+'   |   totals: '+JSON.stringify(j.stats)},1000)</script>"""


class Hd(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            b = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/stats":
            import json
            with lock:
                b = json.dumps({"stats": dict(state["stats"]), "last": state["last"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            try:
                while True:
                    with lock:
                        jpg = state["jpg"]
                    if jpg is not None and jpg is not last:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                                         + b"\r\n\r\n" + jpg + b"\r\n")
                        last = jpg
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grasp", default="runs/diag_state_v3_s0/latest.pt")
    ap.add_argument("--place", default="runs/diag_state_v6_s0/latest.pt")
    ap.add_argument("--rand", default="full")
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    ap.add_argument("--port", type=int, default=8644)
    args = ap.parse_args()
    threading.Thread(target=worker, args=(args,), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Hd)
    srv.daemon_threads = True
    print(f"Sim live on http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
