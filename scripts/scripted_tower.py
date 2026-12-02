"""Perception-scripted tower on the REAL arm: Kinect depth -> block poses (rig calibration) -> top-down grasp with the
jaws across the block -> carry -> put down on the stack spot with the yaw aligned -> re-scan to verify the height.

No learned policy: a baseline / fallback for building a tower while the stage-1 student is unreliable on the arm.
All motion goes through HardwareRobot.act (box limits, obstacle map, self-collision, contact/lag stop, load/temp).

  .venv/bin/python scripts/scripted_tower.py --levels 3            # build a 3-block tower from the blocks in reach
  .venv/bin/python scripts/scripted_tower.py --scan-only           # just print what perception finds
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from stacking.control import GRIP_SQUEEZE_RAD  # noqa: E402
from stacking.hw import HardwareRobot, HwLimits, SafetyStop  # noqa: E402
from hw_eval import home  # noqa: E402
from stacking.wrist_locate import StaleWristFrame, WristCam, grab, blocks_in_view  # noqa: E402
import cv2  # noqa: E402

BLOCK = np.array([0.075, 0.023, 0.013])
PAD_CLEAR = 0.004            # expert: block sits this far toward the moving jaw from the TCP
GRASP_DZ = 0.011             # TCP above the block's BOTTOM face at the grasp (expert: pads 2 mm above the bottom)
STACK = np.array([0.185, 0.0])
STACK_YAW = 0.0
REACH = dict(x=(0.13, 0.29), y=(-0.17, 0.17), r=0.295)   # widened 2026-12-02 (user OK); wall guarded by the Kinect map
V = 0.0025                   # height-map cell
HM = dict(x=(0.08, 0.38), y=(-0.20, 0.22))


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def wrap_pi2(a):
    return (a + np.pi / 2) % np.pi - np.pi / 2


class Scene:
    def __init__(self, robot):
        cfg = yaml.safe_load(open(ROOT / "config/rig_camera_extrinsics.yaml"))
        self.ex, self.it, self.robot = cfg["extrinsics"], cfg["intrinsics"], robot
        self.tz = float(self.ex.get("table_z_m", 0.0))

    def depth(self, n=12):
        frames, seq, t0 = [], -1, time.time()
        while len(frames) < n and time.time() - t0 < 10:
            with self.robot.kinect.lock:
                rec = self.robot.kinect.latest
            if rec is not None and rec["depth_sequence"] != seq:
                seq = rec["depth_sequence"]
                frames.append(rec["depth_mm"].astype(np.float32))
            time.sleep(0.01)
        D = np.stack(frames)
        nv = (D > 0).sum(0)
        return np.where(nv >= int(0.6 * len(frames)), D.sum(0) / np.maximum(nv, 1), 0) / 1000.0

    def heightmap(self):
        d = self.depth()
        h, w = d.shape
        cx = self.it["cx"]
        if self.ex.get("mirror_x"):
            d, cx = d[:, ::-1], (w - 1) - cx
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        ok = d > 0
        Pc = np.stack([(u - cx) / self.it["fx"] * d, (v - self.it["cy"]) / self.it["fy"] * d, d], -1)[ok]
        T = np.array(self.ex["T_rc"])
        P = Pc @ T[:3, :3].T + T[:3, 3]
        z = P[:, 2] - self.tz
        m = (P[:, 0] > HM["x"][0]) & (P[:, 0] < HM["x"][1]) & (P[:, 1] > HM["y"][0]) & (P[:, 1] < HM["y"][1]) & \
            (z > -0.01) & (z < 0.12)
        P, z = P[m], z[m]
        shape = (int((HM["x"][1] - HM["x"][0]) / V), int((HM["y"][1] - HM["y"][0]) / V))
        i = ((P[:, 0] - HM["x"][0]) / V).astype(int)
        j = ((P[:, 1] - HM["y"][0]) / V).astype(int)
        H = np.full(shape, -1.0)
        np.maximum.at(H, (i, j), z)
        return H

    def cell_xy(self, ij):
        return np.array([HM["x"][0], HM["y"][0]]) + (np.asarray(ij, float) + 0.5) * V

    def stack_height(self, H, r=0.015):
        c = ((STACK - [HM["x"][0], HM["y"][0]]) / V).astype(int)
        k = int(r / V)
        patch = H[c[0] - k:c[0] + k + 1, c[1] - k:c[1] + k + 1]
        vals = patch[patch > -0.5]
        return float(np.percentile(vals, 90)) if vals.size else float("nan")

    def blocks(self, H):
        """Single flat blocks (top 0.9-1.8 cm) as (xy, yaw of the long axis, length, width, top)."""
        from scipy.ndimage import label
        occ = H > 0.006
        lab, n = label(occ)
        out = []
        for k in range(1, n + 1):
            cells = np.argwhere(lab == k)
            if len(cells) < 40:
                continue
            top = H[lab == k].max()
            sel = cells[H[tuple(cells.T)] > top - 0.004]       # the top face only (side faces bias toward the camera)
            xy = self.cell_xy(sel)
            c = xy.mean(0)
            ev, evec = np.linalg.eigh(np.cov((xy - c).T))
            ax = evec[:, 1]
            yaw = float(wrap_pi2(np.arctan2(ax[1], ax[0])))
            proj = (xy - c) @ evec
            L, W = np.ptp(proj[:, 1]) + V, np.ptp(proj[:, 0]) + V
            out.append(dict(xy=c, yaw=yaw, L=L, W=W, top=top, n=len(sel)))
        return out


def reachable(b):
    x, y = b["xy"]
    return REACH["x"][0] <= x <= REACH["x"][1] and REACH["y"][0] <= y <= REACH["y"][1] and np.hypot(x, y) <= REACH["r"]


def is_single(b):
    return 0.009 <= b["top"] <= 0.019 and 0.045 <= b["L"] <= 0.095 and 0.012 <= b["W"] <= 0.04


class Mover:
    def __init__(self, robot):
        self.r = robot
        self.c = robot.ctrl

    def tcp(self):
        q = self.r.q6()
        p, R = self.r.kin.fk(q[:5])
        return q, p, R

    def raw_target(self, tool_yaw_goal):
        """Raw (absolute) yaw goal giving tool yaw == goal (mod pi) with the wrist roll inside its range."""
        q, _, R = self.tcp()
        raw = self.r.kin.raw_yaw(R)
        dy = float(wrap_pi2(tool_yaw_goal - self.r.kin.tool_yaw(R)))
        lo, hi = self.r.kin.lo[4] + self.c.roll_margin, self.r.kin.hi[4] - self.c.roll_margin
        if not (lo <= q[4] + dy <= hi):
            dy -= np.sign(dy) * np.pi
        return raw + dy

    def safe_raw(self, tool_yaw_goal, points, grip=0.4, margin=0.010):
        """Raw yaw giving tool yaw == goal (mod pi) whose IK poses at all `points` keep >= margin of CAD self-collision
        clearance and the wrist roll inside its range; the 180-deg alternative is tried too. None if neither does."""
        q, _, R = self.tcp()
        raw = self.r.kin.raw_yaw(R)
        dy = float(wrap_pi2(tool_yaw_goal - self.r.kin.tool_yaw(R)))
        best, best_c = None, -1.0
        for d in (dy, dy - np.sign(dy or 1.0) * np.pi):
            y = raw + d
            seed, worst = q[:5].copy(), 9.9
            for p in points:
                qi, err = self.r.kin.ik(np.asarray(p, float), y, seed)
                if err > 0.004 or not (self.r.kin.lo[4] + self.c.roll_margin <= qi[4] <= self.r.kin.hi[4] - self.c.roll_margin):
                    worst = -1.0
                    break
                c = self.r.selfcol.clearance(np.append(qi, grip))[0] if self.r.selfcol is not None else 9.9
                if self.r.obst is not None:        # wall / furniture (Kinect map): keep 5 mm over the hard stop
                    co = self.r.obst.clearance(np.append(qi, grip))[0] - (self.r.lim.obstacle_margin_m + 0.005)
                    c = min(c, co + margin)        # expressed on the self-collision margin scale
                worst = min(worst, c)
                seed = qi
            if worst > best_c:
                best, best_c = y, worst
        if best_c < margin:
            print(f"    no safe yaw (best self-collision clearance {best_c * 1000:.0f} mm)", flush=True)
            return None
        return best

    def clear_hover(self, target, yaw_raw=None, grip=0.4, need=0.012):
        """Camera hover target with >= obstacle margin + `need` whole-arm clearance to the Kinect map (wall): shifted
        horizontally away from the nearest obstacle in 1 cm steps (up to 8 cm). The wrist camera's wide view still
        covers the block. 2026-12-02: a hover over a block at y -16 cm brought the arm within 2 cm of the wall."""
        if self.r.obst is None:
            return np.asarray(target, float)
        q, _, R = self.tcp()
        y = self.r.kin.raw_yaw(R) if yaw_raw is None else yaw_raw
        t = np.asarray(target, float).copy()
        for k in range(9):
            qi, err = self.r.kin.ik(t, y, q[:5])
            c, pt = self.r.obst.clearance(np.append(qi, grip))
            if c >= self.r.lim.obstacle_margin_m + need:
                if k:
                    print(f"    hover moved {k} cm away from an obstacle (clearance {c * 100:.1f} cm)", flush=True)
                return t
            away = t[:2] - pt[:2]
            away = away / max(1e-6, np.linalg.norm(away))
            t[:2] += 0.01 * away
        print(f"    hover: no clear spot near {np.round(np.asarray(target) * 100, 1)}", flush=True)
        return None

    def go(self, target, yaw_raw, grip_open, n_max=80, tol=0.004, vmax=0.6, stop_on_contact=False, offset_pad=False):
        """Servo the commanded TCP to target (and the raw yaw). offset_pad: target is the BLOCK centre, the TCP goes
        PAD_CLEAR toward the fixed jaw of it (recomputed with the current gripper x axis)."""
        for _ in range(n_max):
            t0 = time.time()
            q, p, R = self.tcp()
            tgt = np.array(target, float)
            if offset_pad:
                xg = np.array([R[0, 0], R[1, 0], 0.0])
                xg /= max(1e-6, np.linalg.norm(xg))
                tgt = tgt - PAD_CLEAR * xg
            if stop_on_contact and self.c.p_cmd[2] < p[2] - 0.012:
                return "contact", p
            yerr = float(wrap_pi(yaw_raw - self.r.kin.raw_yaw(R))) if yaw_raw is not None else 0.0
            if np.linalg.norm(tgt - p) < tol and abs(yerr) < np.deg2rad(3):
                return "reached", p
            a = np.zeros(5, np.float32)
            a[:3] = np.clip((tgt - self.c.p_cmd) / self.c.max_dpos, -vmax, vmax)
            if yaw_raw is not None:
                a[3] = np.clip(float(wrap_pi(yaw_raw - self.c.yaw_cmd)) / self.c.max_dyaw, -1, 1)
            else:
                a[3] = 0.0
            a[4] = 1.0 if grip_open else -1.0
            self.r.act(a, q, duration=max(0.0, self.r.dt - (time.time() - t0) - 0.01))
            time.sleep(max(0.0, self.r.dt - (time.time() - t0)))
        return "timeout", self.tcp()[1]

    def hold(self, grip_open, n):
        q, p, R = self.tcp()
        tgt = self.c.p_cmd.copy()
        for _ in range(n):
            t0 = time.time()
            q = self.r.q6()
            a = np.zeros(5, np.float32)
            a[:3] = np.clip((tgt - self.c.p_cmd) / self.c.max_dpos, -0.3, 0.3)
            a[4] = 1.0 if grip_open else -1.0
            self.r.act(a, q, duration=max(0.0, self.r.dt - (time.time() - t0) - 0.01))
            time.sleep(max(0.0, self.r.dt - (time.time() - t0)))
        return self.r.q6()


# ------------------------------------------------------------------ wrist-camera perception (the Kinect depth is
# multipath-biased by 3-8 cm on this white table near the wall: unusable for cm-level grasps, 2026-12-01)
Z_TABLE = 0.0                 # controller frame: table top (touch-off, config/hw_offsets.yaml)
Z_GRASP = Z_TABLE + GRASP_DZ
WREACH = dict(x=(0.14, 0.29), y=(-0.17, 0.17))    # widened 2026-12-02 (user OK, was x<=26.8, y -8..13); wall = Kinect map   # x < 13.5 cm: gripper meets the shoulder (2026-12-01)
SURVEY = [(0.17, 0.04, 0.10), (0.21, 0.08, 0.10), (0.21, -0.03, 0.10), (0.16, 0.11, 0.10), (0.24, 0.03, 0.10)]


class Recorder:
    """Continuous run video: Kinect colour (un-mirrored) | wrist camera, side by side, 5 fps, into log_dir/run.mp4."""
    def __init__(self, robot, path, fps=5):
        import threading
        self.robot, self.path, self.fps, self.run = robot, str(path), fps, True
        self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 270))
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        blank = np.zeros((270, 480, 3), np.uint8)
        while self.run:
            t0 = time.time()
            try:
                with self.robot.kinect.lock:
                    rec = self.robot.kinect.latest
                k = rec.get("rgb_small") if rec is not None else None
                k = cv2.cvtColor(np.ascontiguousarray(k[:, ::-1]), cv2.COLOR_RGB2BGR) if k is not None else blank
                k = cv2.resize(k, (480, 270))
                try:
                    w = cv2.resize(grab(), (480, 270))
                except Exception:  # noqa: BLE001
                    w = blank
                fr = np.hstack([k, w])
                cv2.putText(fr, time.strftime("%H:%M:%S"), (8, 18), 0, 0.5, (255, 255, 255), 1)
                self.vw.write(fr)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))

    def close(self):
        import subprocess
        self.run = False
        self.th.join(timeout=2)
        self.vw.release()
        h264 = self.path.replace(".mp4", "_h264.mp4")    # mp4v does not play in QuickTime / browsers
        subprocess.run(["/opt/homebrew/bin/ffmpeg", "-y", "-loglevel", "error", "-i", self.path, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", h264], check=False)


def wreachable(xy):
    if xy[1] > 0.095 and xy[0] < 0.16:          # arm cable corner: obstacle stops at (10, 10, 20) cm, 2026-12-01
        return False
    return WREACH["x"][0] <= xy[0] <= WREACH["x"][1] and WREACH["y"][0] <= xy[1] <= WREACH["y"][1]


def on_table(xy):
    return 0.09 <= xy[0] <= 0.36 and -0.17 <= xy[1] <= 0.22


def plausible(b):
    """A single flat block seen from above: 7.5 x 2.3 cm top (+ up to ~1.5 cm of visible side faces)."""
    return 0.06 <= b["L"] <= 0.11 and 0.018 <= b["W"] <= 0.045 and not b["border"] and on_table(b["xy"])


def coarse(b):
    """Survey candidate: may be partly hidden by the jaws (refine() then needs a full view)."""
    return b["n"] >= 1200 and 0.035 <= b["L"] <= 0.11 and 0.008 <= b["W"] <= 0.045 and on_table(b["xy"])


def look(mv, wc, z_top=Z_TABLE + BLOCK[2], roi=None):
    mv.hold(True, 4)
    q = mv.r.q6()
    im = grab(n=3)
    bl, m = blocks_in_view(wc, q, im, z_top, roi=roi)
    return bl, im, m


SURVEY_YAW = None             # raw yaw of the start pose, set in main(): the survey always looks the same way


ALL_BLOBS = []
T_START = 0.0


def survey(mv, wc, log_dir, tag, keep_all=False):
    """Wrist-camera survey (the approach that built real towers). 2026-12-02: the Kinect block surveys (depth bumps,
    colour + Depth-Anything fill) were dropped -- the user: a survey is only a scripted-teacher crutch; the learned
    student needs none."""
    return wrist_survey(mv, wc, log_dir, tag, keep_all)


WALL_GUARD = False           # --wall-guard: Kinect obstacle map + clearance checks (off since 2026-12-02)


def wrist_survey(mv, wc, log_dir, tag, keep_all=False):
    found = []
    for k, p in enumerate(SURVEY):
        mv.go(p, SURVEY_YAW, True, 60, tol=0.006)
        bl, im, m = look(mv, wc)
        save_view(log_dir, f"{tag}_survey{k}", im, m)
        for b in bl:
            print(f"     pose{k} blob ({b['xy'][0]*100:5.1f}, {b['xy'][1]*100:5.1f}) L {b['L']*100:.1f} W {b['W']*100:.1f} "
                  f"n {b['n']} border {b['border']} -> {'ok' if plausible(b) else 'coarse' if coarse(b) else 'rej'}",
                  flush=True)
            if b["n"] >= 800 and on_table(b["xy"]):
                ALL_BLOBS.append(b)
            if not coarse(b):
                continue
            for f in found:
                if np.linalg.norm(f["xy"] - b["xy"]) < 0.02:
                    f["obs"].append(b)
                    break
            else:
                found.append(dict(xy=b["xy"], yaw=b["yaw"], obs=[b]))
    for f in found:
        full = [o for o in f["obs"] if plausible(o)]
        use = full or f["obs"]
        f["xy"] = np.mean([o["xy"] for o in use], 0)
        f["yaw"] = use[0]["yaw"]
        f["full"] = len(full)
    return found


# ------------------------------------------------------------------ Kinect: self-calibration + block survey
# (2026-12-02) The Kinect pose is solved from the scene at the start (stacking/kinect_selfcal.py) and re-solved when
# the view changes (camera bumped / moved mid-run). Blocks come from one Kinect frame; the wrist camera only refines
# the chosen block right before the grasp.
CAL = None
WATCH = None
CAL_POSES = [None, (0.21, -0.03, 0.10), (0.24, 0.03, 0.10), (0.16, 0.11, 0.10)]


def kdepth(robot, n=8):
    """Averaged raw (mirrored) Kinect depth in m."""
    frames, seq, t0 = [], -1, time.time()
    while len(frames) < n and time.time() - t0 < 5:
        with robot.kinect.lock:
            rec = robot.kinect.latest
        if rec is not None and rec["depth_sequence"] != seq:
            seq = rec["depth_sequence"]
            frames.append(rec["depth_mm"].astype(np.float32))
        time.sleep(0.005)
    D = np.stack(frames)
    nv = (D > 0).sum(0)
    return np.where(nv >= max(2, int(0.6 * len(frames))), D.sum(0) / np.maximum(nv, 1), 0) / 1000.0


def kinect_calibrate(mv, log_dir, why="start"):
    """Arm through CAL_POSES (~10 s), solve the camera pose, rebuild the obstacle map in the new frame."""
    global CAL, WATCH
    from stacking import kinect_selfcal as ks
    from stacking.obstacles import ObstacleMap
    ref = ROOT / "config/rig_selfcal_ref.npz"
    if why == "start" and ref.exists():            # camera unchanged since the last solve -> reuse it (no 50 s solve)
        home(mv.r)
        mv.r.reset_controller()
        q, d = mv.r.q6(), kdepth(mv.r, 10)
        z = np.load(ref)
        cal0 = ks.Calib(T=z["T"], plane=(z["n"], float(z["d"])))
        moved, why_m = ks.MoveWatch(cal0, z["depth"]).check(d)
        if not moved:
            print(f"kinect calibration reused (view unchanged since {str(z['when'])})", flush=True)
            return _adopt_cal(mv, cal0, q, d, log_dir, why, save=False)
        e_ws = ks.table_err(cal0.T, ks.unmirror(np.asarray(d, np.float64)))
        if e_ws < 0.010:      # 2026-12-02: after a ~2 deg bump the old pose still fit (8 mm) while re-solves wandered 15 cm
            print(f"kinect: view changed ({why_m}) but the last calibration still fits the table "
                  f"({e_ws * 1000:.0f} mm) -> kept", flush=True)
            return _adopt_cal(mv, cal0, q, d, log_dir, why, save=True)
        print(f"kinect: camera moved since the last calibration ({why_m}, table off by {e_ws * 1000:.0f} mm) "
              f"-> re-solving", flush=True)
        CAL = cal0                                 # start from the last good pose: bumps are usually small
    print(f"kinect self-calibration ({why})", flush=True)
    poses = []
    for p in CAL_POSES:
        if p is not None:
            mv.go(p, SURVEY_YAW, True, 60, tol=0.008)
        else:
            home(mv.r)
            mv.r.reset_controller()
        mv.hold(True, 3)
        poses.append((mv.r.q6(), kdepth(mv.r, 10)))
    home(mv.r)
    mv.r.reset_controller()
    q, d = mv.r.q6(), kdepth(mv.r, 10)
    poses.append((q, d))
    np.savez_compressed(log_dir / f"selfcal_poses_{time.strftime('%H%M%S')}.npz", q=np.stack([p[0] for p in poses]),
                        depth=np.stack([p[1] for p in poses]).astype(np.float32))   # saved first: debug failed solves
    cal, info = ks.solve(poses, prior=CAL)
    if not info["ok"] and CAL is not None:
        cal, info = ks.solve(poses, prior=None)
    if not info["ok"]:
        raise SafetyStop(f"Kinect self-calibration failed: {info}")
    np.savez_compressed(log_dir / f"selfcal_{time.strftime('%H%M%S')}.npz", T=cal.T, q=np.stack([p[0] for p in poses]),
                        depth=np.stack([p[1] for p in poses]).astype(np.float32))
    return _adopt_cal(mv, cal, q, d, log_dir, why, save=True)


def _adopt_cal(mv, cal, q, d, log_dir, why, save):
    """Make `cal` current: move watch on depth `d` (arm at q), obstacle map rebuilt in its frame, yaml + reference."""
    global CAL, WATCH
    from stacking import kinect_selfcal as ks
    from stacking.obstacles import ObstacleMap
    cal.offset = np.zeros(2)
    CAL = cal
    WATCH = ks.MoveWatch(cal, d)
    it = yaml.safe_load(open(ROOT / "config/camera_nominal.yaml"))["intrinsics"]
    if WALL_GUARD:
        mv.r.obst = ObstacleMap.from_depth(d, cal.T, q, ks.TABLE_Z_CAD, it["fx"], it["fy"], it["cx"], it["cy"],
                                           arm=mv.r.obst.arm if mv.r.obst is not None else None, mirror_x=True)
        c, pt = mv.r.obst.clearance(q)
        print(f"  obstacle map rebuilt: {int(mv.r.obst.occ.sum())} voxels, arm clearance {c * 100:.1f} cm", flush=True)
    if save:
        cal.save(note=f"run {log_dir.name}, {why}")
        n, dd = cal.plane if cal.plane is not None else (np.zeros(3), 0.0)
        np.savez_compressed(ROOT / "config/rig_selfcal_ref.npz", T=cal.T, n=np.asarray(n, float), d=float(dd),
                            depth=np.asarray(d, np.float32), when=time.strftime("%Y-%m-%d %H:%M"))
    save_kinect_overlay(cal, d, q, log_dir / f"selfcal_{time.strftime('%H%M%S')}.jpg")
    return cal


def save_kinect_overlay(cal, d, q, path, blobs=()):
    """Depth image (un-mirrored) with the CAD arm projected through the calibration (white) and blobs (boxes)."""
    from stacking import kinect_selfcal as ks
    du = ks.unmirror(d)
    v = np.clip((du - 0.4) / 0.9, 0, 1)
    img = cv2.applyColorMap((255 * (1 - v)).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[du <= 0] = 0
    Ti = np.linalg.inv(cal.T)

    def proj(X):
        Pc = X @ Ti[:3, :3].T + Ti[:3, 3]
        Pc = Pc[Pc[:, 2] > 0.1]
        rng = np.linalg.norm(Pc, axis=1, keepdims=True)
        Pc = Pc * (rng + cal.bias) / rng                 # where the Kinect reports the arm
        return np.stack([Pc[:, 0] / Pc[:, 2] * ks.FX + ks.CX, Pc[:, 1] / Pc[:, 2] * ks.FY + ks.CY], 1)

    for u, w in proj(ks.arm_cloud().points(q)[::7]).astype(int):
        if 0 <= u < img.shape[1] and 0 <= w < img.shape[0]:
            img[w, u] = (255, 255, 255)
    for b in blobs:
        ax = np.array([np.cos(b["yaw"]), np.sin(b["yaw"])])
        nr = np.array([-ax[1], ax[0]])
        c = np.append(b["xy"] - cal.offset, ks.TABLE_Z_CAD + b["top"])
        corners = [c[:2] + sa * ax * b["L"] / 2 + sb * nr * b["W"] / 2 for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        uv = proj(np.array([[x, y, c[2]] for x, y in corners])).astype(np.int32)
        cv2.polylines(img, [uv.reshape(-1, 1, 2)], True, (255, 255, 255), 1)
    # table grid every 5 cm
    for x in np.arange(0.10, 0.35, 0.05):
        for y in np.arange(-0.15, 0.20, 0.05):
            uv = proj(np.array([[x, y, ks.TABLE_Z_CAD]]))
            if len(uv):
                cv2.circle(img, tuple(int(t) for t in uv[0]), 2, (0, 0, 0), -1)
    cv2.imwrite(str(path), img)


def save_view(log_dir, name, im, m):
    if log_dir is None:
        return
    ov = im.copy()
    ov[m > 0] = (0, 255, 0)
    cv2.imwrite(str(log_dir / f"{name}.jpg"), cv2.addWeighted(im, 0.6, ov, 0.4, 0))
    cv2.imwrite(str(log_dir / f"{name}_raw.png"), im)


def view_offset(mv, wc, z, z_top, px=(320, 120)):
    """Where (relative to the TCP) the table point seen at image pixel px lies, at hover height z and the CURRENT wrist
    yaw: hovering at block - offset puts the block in the clear upper image (jaws are at the bottom), no wrist turn."""
    q = mv.r.q6()
    tcp, _ = mv.r.kin.fk(q[:5])
    P = wc.backproject(q, [px], z_top)[0]
    off = P[:2] - tcp[:2]
    cam_h = 0.07                                   # camera ~7 cm above the TCP
    return off * (z + cam_h - z_top) / max(tcp[2] + cam_h - z_top, 0.02)


def refine(mv, wc, xy, yaw, log_dir, tag, z=0.08, n=4, z_top=Z_TABLE + BLOCK[2], tower=False):
    """tower=True: measuring the top block of the tower -- only wood inside a 11 x 6 cm rectangle around the expected
    pose counts (neighbouring blocks excluded), and the LARGEST block-sized piece is taken (the top face is fully
    visible; the layer below is partly covered)."""
    """Hover right above the estimate and re-measure until it stops moving. The gripper is turned 90 deg from the
    grasp yaw: the block then lies ACROSS the image, clear of the jaws (which sit at the bottom left/right)."""
    est = dict(xy=np.array(xy, float), yaw=yaw)
    if not tower:
        n = min(n, 2)
    for k in range(n):
        if tower:
            yaw_raw = mv.safe_raw(est["yaw"] + np.pi / 2, [(est["xy"][0], est["xy"][1], z)])
            if yaw_raw is None:
                return None
            mv.go([est["xy"][0], est["xy"][1], z], yaw_raw, True, 60, tol=0.003)
        else:                                      # no wrist turn: hover offset so the block sits in the clear image
            hv = est["xy"] - view_offset(mv, wc, z, z_top)
            hv = np.array([np.clip(hv[0], WREACH["x"][0] - 0.005, 0.265), np.clip(hv[1], WREACH["y"][0] + 0.005, WREACH["y"][1])])
            ht = mv.clear_hover([hv[0], hv[1], z])
            if ht is None:
                return None
            mv.go(ht, None, True, 60, tol=0.004)
        roi = (xy[0], xy[1], yaw, 0.055, 0.03) if tower else None
        bl, im, m = look(mv, wc, z_top, roi=roi)
        save_view(log_dir, f"{tag}_refine{k}", im, m)
        cands = [b for b in bl if 0.045 <= b["L"] <= 0.12 and 0.008 <= b["W"] <= 0.07 and on_table(b["xy"])
                 and b["n"] >= 1200]
        if not cands:
            print(f"    refine {k}: block not seen; blobs " + ", ".join(
                f"({b['xy'][0]*100:.1f},{b['xy'][1]*100:.1f} L{b['L']*100:.1f} W{b['W']*100:.1f} n{b['n']})" for b in bl),
                flush=True)
            return None
        if tower:                               # the single-block-sized piece near the estimate (merges are longer)
            near = [c for c in cands if np.linalg.norm(c["xy_top"] - est["xy"]) < 0.03] or cands
            b = min(near, key=lambda c: abs(c["L"] - 0.075) + 0.3 * np.linalg.norm(c["xy_top"] - est["xy"]))
        else:
            b = min(cands, key=lambda b: np.linalg.norm(b["xy_top"] - est["xy"]))
        if np.linalg.norm(b["xy_top"] - est["xy"]) > 0.03 and not tower and k == 0:
            single = [c for c in cands if 0.06 <= c["L"] <= 0.11 and c["W"] <= 0.045 and wreachable(c["xy_top"])
                      and np.linalg.norm(c["xy_top"] - STACK) > 0.06]
            if single:                          # work on whatever single block is clearly in view instead
                b = min(single, key=lambda c: np.linalg.norm(c["xy_top"] - est["xy"]))
                print(f"    refine {k}: switching to the block at ({b['xy_top'][0]*100:.1f}, {b['xy_top'][1]*100:.1f})",
                      flush=True)
                est = dict(xy=b["xy_top"], yaw=b["yaw"])
                continue
        if np.linalg.norm(b["xy_top"] - est["xy"]) > 0.03:
            print(f"    refine {k}: nearest blob {np.round(b['xy'] * 100, 1)} too far from the estimate; all " + ", ".join(
                f"({c['xy'][0]*100:.1f},{c['xy'][1]*100:.1f} L{c['L']*100:.1f} W{c['W']*100:.1f})" for c in bl),
                flush=True)
            return None
        step = np.linalg.norm(b["xy_top"] - est["xy"])
        est = dict(xy=b["xy_top"], yaw=b["yaw"], L=b["L"], W=b["W"], border=b["border"])
        print(f"    refine {k}: ({est['xy'][0] * 100:.1f}, {est['xy'][1] * 100:.1f}) yaw {np.rad2deg(est['yaw']):.0f} "
              f"L {b['L'] * 100:.1f} W {b['W'] * 100:.1f} (moved {step * 1000:.0f} mm)", flush=True)
        if step < (0.003 if tower else 0.004) and k > 0 and (tower or not b["border"]):
            break
    if est.get("border", True) and not tower:
        print("    refine: block still partly hidden / cut at the image edge", flush=True)
        return None
    return est


def measure_height(mv, wc, est, log_dir, tag, z=0.09, base=0.035):
    """Top-face height of the block at est by parallax: two views with the camera shifted +-base along the block's
    long axis (same side, so the same far edge is seen). The top-face edge point back-projected onto plane h agrees
    between the views only at the true h. Returns (h, xy of the top-face centre at that h) or (None, None)."""
    ax = np.array([np.cos(est["yaw"]), np.sin(est["yaw"])])
    feats = []
    for k, sgn in enumerate((-1, 1)):
        c = est["xy"] + sgn * base * ax
        yr = mv.safe_raw(est["yaw"] + np.pi / 2, [(c[0], c[1], z)])
        if yr is None:
            return None, None
        mv.go([c[0], c[1], z], yr, True, 60, tol=0.003)
        mv.hold(True, 8)
        q = mv.r.q6()
        im = grab(n=3)
        fh = []
        for h in (0.010, 0.040):
            bl, m = blocks_in_view(wc, q, im, Z_TABLE + h)
            bl = [b for b in bl if b["n"] >= 1200]
            if not bl:
                return None, None
            # nearest blob to the estimate (compare at the plane that is closest to "flat")
            b = min(bl, key=lambda b: np.linalg.norm(b["xy_top"] - est["xy"]))
            if np.linalg.norm(b["xy_top"] - est["xy"]) > 0.05:
                return None, None
            fh.append((b["edge_pt"], b["xy_top"], b["L"]))
        save_view(log_dir, f"{tag}_h{k}", im, m)
        feats.append(fh)
    # edge point of view v at plane h: e_v(h) = e_v0 + (h - 0.01) / 0.03 * (e_v1 - e_v0); solve e_a(h) == e_b(h)
    (ea0, ta0, _), (ea1, ta1, _) = feats[0]
    (eb0, tb0, _), (eb1, tb1, _) = feats[1]
    d0, dd = ea0 - eb0, (ea1 - ea0) - (eb1 - eb0)
    t = float(-np.dot(d0, dd) / max(np.dot(dd, dd), 1e-9))
    h = 0.010 + 0.03 * t
    tt = np.clip(t, -1, 4)
    xy = 0.5 * (ta0 + tb0) + tt * 0.5 * ((ta1 - ta0) + (tb1 - tb0))
    resid = float(np.linalg.norm(d0 + t * dd))
    print(f"    height: {h * 100:.1f} cm (parallax residual {resid * 1000:.1f} mm) top centre "
          f"({xy[0] * 100:.1f}, {xy[1] * 100:.1f})", flush=True)
    return h, xy


def topple(mv, est, h, z_safe=0.09):
    """Push a block standing on its edge / end over: the closed gripper sweeps across its top, perpendicular to the
    long axis, away from the robot base when possible."""
    ax = np.array([np.cos(est["yaw"]), np.sin(est["yaw"])])
    nrm = np.array([-ax[1], ax[0]])
    c = np.asarray(est["xy"], float)
    if np.dot(nrm, c) < 0:                      # push away from the base (outward)
        nrm = -nrm
    z_push = Z_TABLE + max(h - 0.006, 0.008) + 0.009   # pads' bottom 6 mm below the top
    start, end = c - 0.035 * nrm, c + 0.03 * nrm
    for pt in (start, end):
        if not wreachable(pt):
            print(f"    topple: path point ({pt[0]*100:.1f}, {pt[1]*100:.1f}) outside reach", flush=True)
            return False
    yr = mv.safe_raw(est["yaw"], [(start[0], start[1], z_safe), (start[0], start[1], z_push), (end[0], end[1], z_push)])
    if yr is None:
        return False
    print(f"    topple: push from ({start[0]*100:.1f}, {start[1]*100:.1f}) to ({end[0]*100:.1f}, {end[1]*100:.1f}) "
          f"at TCP z {z_push*100:.1f} cm", flush=True)
    mv.go([start[0], start[1], z_safe], yr, False, 80, tol=0.004)
    mv.go([start[0], start[1], z_push], yr, False, 50, tol=0.003, vmax=0.3)
    mv.go([end[0], end[1], z_push], yr, False, 50, tol=0.004, vmax=0.25)
    mv.go([end[0], end[1], z_safe], None, False, 50, tol=0.006)
    return True


def flatten_sweep(mv, blobs, pad_h=0.017, z_safe=0.09):
    """Knock over everything taller than a flat block inside tangles: the CLOSED gripper sweeps along +y through each
    big merged blob with its pads' bottom pad_h above the table (flat blocks: 13 mm, pass under; on-edge 23 mm /
    standing 75 mm: pushed over)."""
    z = Z_TABLE + pad_h + 0.009
    done = []
    for b in blobs:
        x = float(np.clip(b["xy"][0], WREACH["x"][0] + 0.005, WREACH["x"][1] - 0.015))   # pushing deflects the arm
        if any(abs(x - d) < 0.015 for d in done):
            continue
        y0 = max(float(b["xy"][1]) - 0.055, WREACH["y"][0] + 0.005)
        y1 = min(float(b["xy"][1]) + 0.055, WREACH["y"][1] - 0.015)
        if np.hypot(x, y0) < 0.15 or np.hypot(x, y1) < 0.15:
            continue
        yr = mv.safe_raw(0.0, [(x, y0, z_safe), (x, y0, z), (x, y1, z)])
        if yr is None:
            continue
        print(f"  flatten sweep at x {x*100:.1f}: y {y0*100:.1f} -> {y1*100:.1f} cm, pads {pad_h*100:.1f} cm up", flush=True)
        mv.go([x, y0, z_safe], yr, False, 80, tol=0.005)
        mv.go([x, y0, z], yr, False, 50, tol=0.003, vmax=0.3, stop_on_contact=True)
        mv.go([x, y1, z], yr, False, 80, tol=0.004, vmax=0.25)
        mv.go([x, y1, z_safe], None, False, 50, tol=0.006)
        done.append(x)
    return len(done)


def drag_closer(mv, est, dist=0.05, z_safe=0.09):
    """Block whose centre is out of reach but lies roughly along the reach direction: grip its NEAR end, slide it
    `dist` toward the robot along the table, let go. Only the end grip has to be reachable."""
    ax = np.array([np.cos(est["yaw"]), np.sin(est["yaw"])])
    c = np.asarray(est["xy"], float)
    if np.dot(ax, c) > 0:
        ax = -ax                                # ax points from the centre toward the robot
    g = c + ax * 0.022                          # grip 1.5 cm in from the near end
    pull = ax * dist                            # slide along its own axis, toward the robot
    g2 = g + pull
    # never drag a block into the tower: its new centre >= 7 cm and the gripper path >= 5 cm from the stack spot
    path = [g + t * pull for t in np.linspace(0, 1, 6)]
    if np.linalg.norm(c + pull - STACK) < 0.07 or min(np.linalg.norm(pp - STACK) for pp in path) < 0.05:
        print(f"    drag: would bring the block within reach of the tower at ({STACK[0]*100:.1f}, "
              f"{STACK[1]*100:.1f}) -> skipped", flush=True)
        return False
    if not (wreachable(g) and wreachable(g2)):
        print(f"    drag: grip point ({g[0]*100:.1f}, {g[1]*100:.1f}) not reachable", flush=True)
        return False
    zg = Z_GRASP + 0.002
    yr = mv.safe_raw(est["yaw"], [(g[0], g[1], z_safe), (g[0], g[1], zg), (g2[0], g2[1], zg)])
    if yr is None:
        return False
    print(f"    drag: grip near end at ({g[0]*100:.1f}, {g[1]*100:.1f}), slide to ({g2[0]*100:.1f}, {g2[1]*100:.1f})",
          flush=True)
    mv.go([g[0], g[1], z_safe], yr, True, 80, tol=0.004)
    r = mv.go([g[0], g[1], zg], yr, True, 50, tol=0.003, vmax=0.3, stop_on_contact=True)
    if r[0] == "contact" and r[1][2] > zg + 0.006:
        mv.go([g[0], g[1], z_safe], None, True, 40)
        return False
    mv.hold(False, 12)
    mv.go([g2[0], g2[1], zg], None, False, 60, tol=0.004, vmax=0.25)
    mv.hold(True, 8)
    mv.go([*mv.tcp()[1][:2], z_safe], None, True, 50)
    return True


def squeeze_align(mv, level, z_safe=0.09):
    """Mechanical alignment of the top block with the one below: open jaws come down around the tower so the pads span
    the top block and the upper part of the block below, then close (pushing both flush against the fixed jaw: same
    side plane across the 23 mm width, long sides parallel to the jaws), open, rise. level = blocks in the tower."""
    if level < 2:
        return
    z_sq = Z_GRASP + (level - 1) * BLOCK[2] - 0.007          # pads' bottom ~7 mm down the block below
    cx, cy = STACK
    yr = mv.safe_raw(STACK_YAW, [(cx, cy, z_safe), (cx, cy, z_sq)])
    if yr is None:
        return
    mv.go([cx, cy, z_safe], yr, True, 60, tol=0.004, offset_pad=True)
    r = mv.go([cx, cy, z_sq], yr, True, 50, tol=0.003, vmax=0.25, stop_on_contact=True, offset_pad=True)
    if r[0] == "contact" and r[1][2] > z_sq + 0.008:
        print(f"  squeeze: a pad landed on the tower (TCP z {r[1][2]*100:.1f} cm) -> skipped", flush=True)
        mv.go([*mv.tcp()[1][:2], z_safe], None, True, 40)
        return
    q = mv.hold(False, 12)
    print(f"  squeeze-aligned levels {level - 1}-{level}: jaws closed to {q[5]:.3f} rad at TCP z {r[1][2]*100:.1f} cm",
          flush=True)
    squeeze_align.last_grip = float(q[5])
    mv.hold(True, 8)
    mv.go([*mv.tcp()[1][:2], z_set_above(level)], None, True, 40, tol=0.004, vmax=0.3)
    mv.go([*mv.tcp()[1][:2], z_safe], None, True, 50)


def z_set_above(level):
    return Z_GRASP + level * BLOCK[2] + 0.03


def free_spot(occupied, tower_xy, clear=0.07):
    """A reachable table spot >= clear from every known block / used spot and >= 9 cm from the tower."""
    spots = [(x, y) for x in (0.17, 0.20, 0.23, 0.155, 0.25) for y in (0.095, 0.07, -0.05, -0.065, 0.04)]
    for sp in spots:
        sp = np.array(sp)
        if np.linalg.norm(sp - tower_xy) < 0.09 or np.hypot(*sp) < 0.15:
            continue
        if all(np.linalg.norm(sp - o) >= clear for o in occupied):
            return sp
    return None


def unstack(mv, wc, n, log_dir):
    """Take the top n blocks off the tower at STACK, one by one, and lay each flat at a free table spot."""
    occupied = [b["xy"] for b in ALL_BLOBS if np.linalg.norm(b["xy"] - STACK) > 0.06]
    for lvl in range(n, 0, -1):
        # the tower position is KNOWN (placed there + squeeze-aligned); camera estimates on a tower are ~1 cm noisy
        est = dict(xy=STACK.copy(), yaw=STACK_YAW)
        sp = free_spot(occupied, STACK)
        if sp is None:
            print("  unstack: no free table spot left", flush=True)
            return False
        print(f"  unstack level {lvl}: block at ({est['xy'][0]*100:.1f}, {est['xy'][1]*100:.1f}) -> table "
              f"({sp[0]*100:.1f}, {sp[1]*100:.1f})", flush=True)
        if not pick(mv, est, z_base=(lvl - 1) * BLOCK[2]):
            print("  unstack: grasp failed", flush=True)
            return False
        put_back(mv, sp)
        occupied.append(sp)
    return True


def calib_grip(mv, wc, n, log_dir):
    """Pick a clean flat block, set it down (offset_pad model) with its centre aimed at a target on open table, then
    measure where it really is: the error in the gripper frame (x = closing direction, toward the moving jaw)."""
    found = survey(mv, wc, log_dir, "cg", keep_all=True)
    cand = [f for f in found if wreachable(f["xy"]) and f["full"] > 0]
    if not cand:
        cand = [f for f in found if wreachable(f["xy"])]
    errs = []
    est = None
    for f in cand:
        est = refine(mv, wc, f["xy"], f["yaw"], log_dir, "cg_first")
        if est is not None and 0.066 <= est.get("L", 0) <= 0.092:
            break
        est = None
    if est is None:
        print("calib: no clean block", flush=True)
        return
    occupied = [b["xy"] for b in ALL_BLOBS]
    for k in range(n):
        tgt = free_spot([o for o in occupied if np.linalg.norm(o - est["xy"]) > 0.03], np.array([0.0, 0.0]), clear=0.06)
        if tgt is None:
            print("calib: no free target", flush=True)
            break
        yaw_t = est["yaw"]
        if not pick(mv, est):
            print("calib: pick failed", flush=True)
            break
        q = mv.r.q6()
        _, R = mv.r.kin.fk(q[:5])
        # put down: TCP so that the block centre (offset_pad model) lands on tgt
        yr = mv.raw_target(yaw_t)
        mv.go([tgt[0], tgt[1], 0.08], yr, False, 80, tol=0.003, offset_pad=True)
        mv.go([tgt[0], tgt[1], Z_GRASP], yr, False, 50, tol=0.003, vmax=0.25, stop_on_contact=True, offset_pad=True)
        q = mv.r.q6()
        _, R = mv.r.kin.fk(q[:5])
        xg = np.array([R[0, 0], R[1, 0]]); xg /= np.linalg.norm(xg)
        yg = np.array([-xg[1], xg[0]])
        mv.hold(True, 8)
        mv.go([*mv.tcp()[1][:2], 0.08], None, True, 40)
        m = refine(mv, wc, tgt, yaw_t, log_dir, f"cg{k}")
        if m is None:
            print(f"calib {k}: not measured", flush=True)
            break
        d = m["xy"] - tgt
        errs.append([d @ xg, d @ yg])
        print(f"calib {k}: block landed {d @ xg * 1000:+.0f} mm along the closing axis (toward moving jaw), "
              f"{d @ yg * 1000:+.0f} mm along the jaws", flush=True)
        occupied.append(tgt)
        est = m
    if errs:
        e = np.array(errs)
        print(f"CALIB: mean closing-axis error {e[:, 0].mean()*1000:+.1f} mm (std {e[:, 0].std()*1000:.1f}), "
              f"along-jaw {e[:, 1].mean()*1000:+.1f} mm -> PAD_CLEAR should be {(PAD_CLEAR - e[:, 0].mean())*1000:.1f} mm",
              flush=True)


def held(q):
    return q[5] > GRIP_SQUEEZE_RAD + 0.04      # 23 mm block stalls the jaws at ~0.08 rad, empty ~0.0


def pick(mv, est, z_safe=0.065, z_base=0.0):
    """z_base: height of the surface the block lies on (0 = table, k * 13 mm = on a k-block tower)."""
    bx, by = est["xy"]
    z_grasp = Z_GRASP + z_base
    z_safe = max(z_safe, z_grasp + 0.05)
    near_base = np.hypot(bx, by) < 0.15          # 2026-12-01: two stops here with 10 mm predicted -> 4 mm real
    zs = np.linspace(z_safe, z_grasp, 12)
    yaw_raw = mv.safe_raw(est["yaw"], [(bx, by, z) for z in zs], margin=0.016 if near_base else 0.010)
    if yaw_raw is None:
        return False
    mv.go([bx, by, z_safe], yaw_raw, True, 80, tol=0.004, offset_pad=True)
    r2 = mv.go([bx, by, z_grasp + 0.025], yaw_raw, True, 50, tol=0.003, vmax=0.4, offset_pad=True,
               stop_on_contact=True)
    r3 = mv.go([bx, by, z_grasp], yaw_raw, True, 50, tol=0.003, vmax=0.3, stop_on_contact=True, offset_pad=True)
    for r in (r2, r3):
        if r[0] == "contact" and r[1][2] > z_grasp + 0.006:
            top = r[1][2] - 0.009 - z_base           # pads' bottom = block top
            print(f"    descend: touched at TCP z {r[1][2]*100:.1f} cm (block top ~{top*100:.1f} cm): not lying flat",
                  flush=True)
            mv.go([*mv.tcp()[1][:2], z_safe], None, True, 40)
            est["touched_top"] = top
            return False
    q = mv.hold(False, 15)
    print(f"    descend {r2[0]}/{r3[0]} at TCP {np.round(r3[1] * 100, 1)} cm; closed grip {q[5]:.3f} rad", flush=True)
    if not held(q):
        mv.hold(True, 6)
        mv.go([*mv.tcp()[1][:2], z_safe], None, True, 40)
        return False
    mv.go([*mv.tcp()[1][:2], z_safe], None, False, 50)
    q = mv.r.q6()
    print(f"    lifted, grip {q[5]:.3f} rad -> {'HELD' if held(q) else 'LOST'}", flush=True)
    return held(q)


def put_back(mv, xy, z_safe=0.09):
    """Held block is not level in the jaws: set it down on the table at xy (where it came from) and let go."""
    print(f"    put back on the table at ({xy[0]*100:.1f}, {xy[1]*100:.1f})", flush=True)
    _, p, _ = mv.tcp()
    mv.go([p[0], p[1], z_safe], None, False, 30)
    mv.go([xy[0], xy[1], z_safe], None, False, 80, tol=0.004)
    mv.go([xy[0], xy[1], Z_GRASP], None, False, 50, tol=0.003, vmax=0.25, stop_on_contact=True)
    mv.hold(True, 8)
    mv.go([*mv.tcp()[1][:2], z_safe], None, True, 50)


def place(mv, level, origin=None):
    """Returns True when the block was released on the tower."""
    top = level * BLOCK[2]
    z_carry = max(0.07, top + 0.045)
    z_set = Z_GRASP + top
    yaw_raw = mv.safe_raw(STACK_YAW, [(STACK[0], STACK[1], z_carry), (STACK[0], STACK[1], z_set + 0.015),
                                      (STACK[0], STACK[1], z_set)])
    if yaw_raw is None:
        raise SafetyStop("place: no yaw keeps the self-collision margin at the stack spot")
    _, p, _ = mv.tcp()
    mv.go([p[0], p[1], z_carry], None, False, 30)
    r1 = mv.go([STACK[0], STACK[1], z_carry], yaw_raw, False, 80, tol=0.003, offset_pad=True)
    r2 = mv.go([STACK[0], STACK[1], z_set + 0.015], yaw_raw, False, 50, tol=0.003, vmax=0.35, offset_pad=True,
               stop_on_contact=True)
    r3 = mv.go([STACK[0], STACK[1], z_set], yaw_raw, False, 40, tol=0.003, vmax=0.2, stop_on_contact=True,
               offset_pad=True)
    print(f"  place level {level}: carry {r1[0]}, pre {r2[0]}, set {r3[0]} at TCP {np.round(r3[1] * 100, 1)} cm",
          flush=True)
    if r3[0] == "contact" and r3[1][2] > z_set + 0.006 and origin is not None:
        print(f"  place: touched down {(r3[1][2] - z_set)*1000:.0f} mm early -> block tilted in the jaws", flush=True)
        put_back(mv, origin)
        return False
    if r2[0] == "contact" and origin is not None:
        print("  place: contact before the pre-set height -> block tilted / tower higher than expected", flush=True)
        put_back(mv, origin)
        return False
    mv.hold(True, 10)
    mv.go([*mv.tcp()[1][:2], z_set + 0.03], None, True, 40, tol=0.004, vmax=0.3)   # straight up, slowly
    mv.go([*mv.tcp()[1][:2], z_carry + 0.01], None, True, 50)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, default=3, help="tower height to reach (blocks)")
    ap.add_argument("--start-level", type=int, default=0, help="blocks already standing on the stack spot")
    ap.add_argument("--survey-only", action="store_true")
    ap.add_argument("--inspect", action="store_true", help="measure the block on the stack spot and exit")
    ap.add_argument("--disassemble", type=int, default=0, help="unstack this many blocks from the tower at "
                    "--tower-at onto free table spots first, then build from level 0")
    ap.add_argument("--tower-at", default=None, help="x,y (cm): approximate tower position for --disassemble")
    ap.add_argument("--calib-grip", type=int, default=0, help="measure where a gripped block really sits in the "
                    "jaws: N pick + put-down-at-target + measure cycles, then exit")
    ap.add_argument("--sweep", default=None, help="x1,x2,..:y0:y1 (cm): flatten sweeps before building")
    ap.add_argument("--pick-at", default=None, help="x,y,yaw_deg (cm, cm, deg): grasp a block measured in an earlier "
                    "run directly (no survey/refine), place it, and exit")
    ap.add_argument("--tries", type=int, default=8)
    ap.add_argument("--wall-guard", action="store_true", help="wall guards ON (Kinect obstacle map); off by default "
                    "since 2026-12-02 (wall cleared)")
    ap.add_argument("--calib-only", action="store_true", help="Kinect calibration check / self-calibration only, then exit")
    args = ap.parse_args()
    log_dir = ROOT / "data/hw_eval/scripted_tower" / time.strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    global WALL_GUARD
    WALL_GUARD = args.wall_guard
    grab()          # wrist stream alive? checked BEFORE the arm connects (an exit after connecting drops torque)
    robot = HardwareRobot(limits=HwLimits(), require_calibration=False, viewpoint_agnostic=True, wrist_size=0,
                          da_px=0, n_hist=0, obstacle_map=WALL_GUARD, rig_keepout=WALL_GUARD)
    robot.bus.write("Goal_Velocity", "gripper", 900)
    robot.ctrl.i_gain = 0.3
    robot.ctrl.grip_binary = True
    # scripted builder only: wider box than config/hw_workspace.yaml (user OK 2026-12-02). Wall guards (Kinect
    # obstacle clearance in hw.check_clearance / Mover.safe_raw / clear_hover) only with --wall-guard.
    robot.ctrl.bounds = {**robot.ctrl.bounds, "x": [0.11, WREACH["x"][1] + 0.005], "y": [WREACH["y"][0] - 0.005, WREACH["y"][1] + 0.005]}
    print(f"scripted-tower box: {robot.ctrl.bounds}", flush=True)
    mv = Mover(robot)
    from stacking.obstacles import ArmModel
    wc = WristCam(robot.obst.arm if robot.obst is not None else ArmModel(), robot.table_dz)
    level, tries, failed = args.start_level, 0, []
    swept = False
    dragged = False
    print(f"log: {log_dir}", flush=True)
    global T_START
    T_START = time.time()
    recorder = Recorder(robot, log_dir / "run.mp4")
    try:
        home(robot)
        robot.reset_controller()
        global SURVEY_YAW
        SURVEY_YAW = robot.kin.raw_yaw(robot.kin.fk(robot.q6()[:5])[1])
        # Kinect: start with a calibration check -- reuse when the view is unchanged, re-solve when the camera or
        # table was pushed (config/rig_camera_extrinsics.yaml stays current for policies / obstacle maps). The wrist
        # build itself works in robot coordinates and does not depend on it, so a failed solve only warns.
        try:
            kinect_calibrate(mv, log_dir)
        except SafetyStop as e:
            if args.calib_only:
                raise
            print(f"WARNING: Kinect calibration not updated ({e}); the wrist-camera build does not need it", flush=True)
        if args.calib_only:
            args.tries, args.survey_only = 0, True
        global STACK, STACK_YAW
        found = None
        adopted = False
        if args.calib_grip:
            calib_grip(mv, wc, args.calib_grip, log_dir)
            args.tries = 0
            args.start_level = args.levels
        if args.tower_at and not args.disassemble and args.start_level > 0:   # continue a tower at a KNOWN pose
            v = [float(x) for x in args.tower_at.split(",")]
            STACK, STACK_YAW = np.array(v[:2]) / 100, np.deg2rad(v[2]) if len(v) > 2 else 0.0
            adopted = True
            print(f"stack target = known tower ({STACK[0]*100:.1f}, {STACK[1]*100:.1f}) cm", flush=True)
        if args.disassemble:
            v = [float(x) for x in args.tower_at.split(",")]
            STACK, STACK_YAW = np.array(v[:2]) / 100, np.deg2rad(v[2]) if len(v) > 2 else 0.0
            survey(mv, wc, log_dir, "pre_unstack", keep_all=True)   # only to know where the free table is
            if not unstack(mv, wc, args.disassemble, log_dir):
                raise SafetyStop("disassembly incomplete")
            print("tower taken apart -> building again from level 0", flush=True)
            ALL_BLOBS.clear()
            STACK, STACK_YAW = np.array([0.185, 0.0]), 0.0
            args.start_level = 0
        if args.sweep:
            xs, y0, y1 = args.sweep.split(":")
            for x in xs.split(","):
                flatten_sweep(mv, [dict(xy=np.array([float(x), 0.5 * (float(y0) + float(y1))]) / 100)])
            swept = True
        if args.start_level == 0 and not (args.inspect or args.pick_at or args.survey_only):
            found = survey(mv, wc, log_dir, "spot", keep_all=True)
            blobs = [b for b in ALL_BLOBS if b["n"] >= 1500 and b["L"] >= 0.03]
            spots = [(x, y) for x in (0.185, 0.17, 0.20, 0.16, 0.215, 0.23) for y in
                     (0.0, 0.02, -0.02, 0.04, -0.04, 0.06, -0.06, 0.08, 0.095)]
            best = max(spots, key=lambda sp: min([np.linalg.norm(b["xy"] - sp) for b in blobs] + [9.9]))
            for sp in spots:
                dmin = min([np.linalg.norm(b["xy"] - sp) for b in blobs] + [9.9])
                if dmin > 0.065:
                    STACK = np.array(sp)
                    break
            else:
                # cluttered table: sweep the most open spot clear (low pass: flat blocks too), then build there.
                # (Adopting a block in clutter as the base failed: its measured position was 1-2 cm off.)
                STACK = np.array(best)
                print(f"no empty stack spot -> clearing ({best[0]*100:.1f}, {best[1]*100:.1f}) with a low sweep", flush=True)
                for xo in (-0.025, 0.0, 0.025):
                    flatten_sweep(mv, [dict(xy=STACK + [xo, 0.0])], pad_h=0.003)
                ALL_BLOBS.clear()
                found = survey(mv, wc, log_dir, "after_clear", keep_all=True)
                blobs = [b for b in ALL_BLOBS if b["n"] >= 1500 and b["L"] >= 0.03]
                dmin = min([np.linalg.norm(b["xy"] - STACK) for b in blobs] + [9.9])
                print(f"after clearing: nearest wood {dmin*100:.1f} cm from the spot", flush=True)
            if False:
                print("no empty stack spot -> looking for a flat, isolated block to build on", flush=True)
                def iso(f):
                    return min([np.linalg.norm(o["xy"] - f["xy"]) for g in found if g is not f for o in g["obs"]] + [9.9])
                cands = sorted([f for f in found if 0.15 <= f["xy"][0] <= 0.23 and abs(f["xy"][1]) <= 0.06],
                               key=lambda f: -iso(f))
                base = None
                for f in cands[:3]:
                    est = refine(mv, wc, f["xy"], f["yaw"], log_dir, "basecand")
                    if est is None:
                        continue
                    flat = est.get("W", 0) >= 0.021 and 0.066 <= est.get("L", 0) <= 0.092
                    print(f"   base candidate ({est['xy'][0]*100:.1f}, {est['xy'][1]*100:.1f}): L {est.get('L',0)*100:.1f} "
                          f"W {est.get('W',0)*100:.1f} -> {'flat' if flat else 'not flat/partial'}, "
                          f"clearance {iso(f)*100:.1f} cm", flush=True)
                    if flat:
                        base = est
                        break
                if base is None:
                    raise SafetyStop(f"no free stack spot and no flat base block (best spot ({best[0]*100:.1f}, "
                                     f"{best[1]*100:.1f}))")
                STACK, STACK_YAW = base["xy"].copy(), float(base["yaw"])
                args.start_level = 1
                level = 1
                adopted = True
                dmin = iso(f)
                found = None
            print(f"stack spot ({STACK[0]*100:.1f}, {STACK[1]*100:.1f}) cm, yaw {np.rad2deg(STACK_YAW):.0f}: "
                  f"nearest wood {dmin*100:.1f} cm away", flush=True)
        if args.start_level > 0 and not args.inspect and not adopted:   # stack on the base where it really is
            est = refine(mv, wc, STACK, STACK_YAW, log_dir, "base", z_top=Z_TABLE + args.start_level * BLOCK[2],
                         tower=True)
            if est is None or np.linalg.norm(est["xy"] - STACK) > 0.025:
                raise SafetyStop(f"base block not found near the stack spot ({est and np.round(est['xy'] * 100, 1)})")
            STACK, STACK_YAW = est["xy"].copy(), float(est["yaw"])
            print(f"stack target = measured top block ({STACK[0]*100:.1f}, {STACK[1]*100:.1f}) cm, "
                  f"yaw {np.rad2deg(STACK_YAW):.0f} deg", flush=True)
            squeeze_align(mv, args.start_level)
        if args.pick_at:
            x, y, yd = (float(v) for v in args.pick_at.split(","))
            est = dict(xy=np.array([x, y]) / 100, yaw=np.deg2rad(yd))
            print(f"pick-at ({x}, {y}) yaw {yd}", flush=True)
            if pick(mv, est):
                place(mv, level)
                level += 1
                est = refine(mv, wc, STACK, STACK_YAW, log_dir, f"check{level}", z_top=Z_TABLE + level * BLOCK[2])
                if est is not None:
                    d = (est["xy"] - STACK) * 1000
                    print(f"  check level {level}: top block offset ({d[0]:.0f}, {d[1]:.0f}) mm", flush=True)
                mv.go([STACK[0], STACK[1] + 0.06, 0.10], None, True, 60, tol=0.006)
                bl, im, m = look(mv, wc)
                save_view(log_dir, f"tower_level{level}", im, m)
                print(f"TOWER now {level} blocks", flush=True)
            args.tries = 0
        if args.inspect:
            est = refine(mv, wc, STACK, STACK_YAW, log_dir, "inspect")
            if est is not None:
                d = est["xy"] - STACK
                print(f"INSPECT stack block at ({est['xy'][0]*100:.1f}, {est['xy'][1]*100:.1f}) cm: offset "
                      f"({d[0]*1000:.0f}, {d[1]*1000:.0f}) mm, yaw {np.rad2deg(est['yaw']):.0f} deg", flush=True)
            args.tries = 0
        found = locals().get("found")           # reuse the stack-spot survey for the first pick
        while level < args.levels and tries < args.tries:
            fresh = found is None
            if found is None:                   # survey only at the start and when the list runs dry
                found = survey(mv, wc, log_dir, f"t{tries}")
            print(f"\nsurvey (level {level}): {len(found)} blocks", flush=True)
            cand = []
            for f in found:
                ok = wreachable(f["xy"]) and np.linalg.norm(f["xy"] - STACK) > 0.06 and \
                    not any(np.linalg.norm(f["xy"] - x) < 0.015 for x in failed)
                print(f"   ({f['xy'][0] * 100:5.1f}, {f['xy'][1] * 100:5.1f}) yaw {np.rad2deg(f['yaw']):4.0f} "
                      f"seen {len(f['obs'])}x (full {f['full']}) {'PICKABLE' if ok else ''}", flush=True)
                if ok:
                    cand.append(f)
            if args.survey_only:
                break
            if not cand and not fresh:            # list ran dry since the last survey: look once more
                found = None
                continue
            if not cand and not dragged:
                far = [f for f in found if WREACH["x"][1] < f["xy"][0] <= WREACH["x"][1] + 0.06 and WREACH["y"][0] <= f["xy"][1] <= WREACH["y"][1]
                       and abs(np.cos(f["yaw"])) > 0.75]
                if far:
                    f = min(far, key=lambda f: f["xy"][0])
                    print(f"no block in reach; dragging the one at ({f['xy'][0]*100:.1f}, {f['xy'][1]*100:.1f}) closer",
                          flush=True)
                    est = refine(mv, wc, f["xy"], f["yaw"], log_dir, f"drag{tries}") or dict(xy=f["xy"], yaw=f["yaw"])
                    dragged = drag_closer(mv, est)
                    found = None
                    continue
            if not cand:
                tangles = [b for b in ALL_BLOBS if (b["W"] > 0.04 or b["L"] > 0.11) and wreachable(b["xy"])
                           and np.linalg.norm(b["xy"] - STACK) > 0.08]
                if tangles and not swept:
                    print(f"no single block left; {len(tangles)} tangles in reach -> flatten sweep", flush=True)
                    swept = flatten_sweep(mv, tangles) > 0
                    ALL_BLOBS.clear()
                    failed = []
                    found = survey(mv, wc, log_dir, f"after_sweep{tries}", keep_all=True)
                    continue
                print("no pickable block in reach", flush=True)
                break
            tries += 1
            f = min(cand, key=lambda f: (-min(f["full"], 1), -min(len(f["obs"]), 2), np.linalg.norm(f["xy"] - STACK)))
            found = [g for g in found if g is not f]   # tried once per survey
            print(f"try {tries}: block at ({f['xy'][0] * 100:.1f}, {f['xy'][1] * 100:.1f})", flush=True)
            est = refine(mv, wc, f["xy"], f["yaw"], log_dir, f"t{tries}")
            if est is not None and not wreachable(est["xy"]) and est["xy"][0] > WREACH["x"][1] \
                    and abs(np.cos(est["yaw"])) > 0.75 and not dragged:
                print(f"    centre out of reach, long axis toward the robot -> drag it closer", flush=True)
                dragged = drag_closer(mv, est)
                found = None
                continue
            if est is None or not wreachable(est["xy"]):
                failed.append(f["xy"])
                if est is not None:
                    failed.append(est["xy"])
                    found = [g for g in found if np.linalg.norm(g["xy"] - est["xy"]) > 0.03]
                continue
            if est.get("W", 0.03) > 0.036 and est.get("L", 0.075) > 0.09:
                print(f"    {est['L']*100:.1f} x {est['W']*100:.1f} cm: several blocks merged, not grasping", flush=True)
                failed.append(est["xy"])
                continue
            if not (0.066 <= est.get("L", 0.075) <= 0.092):
                print(f"    length {est.get('L', 0)*100:.1f} cm: block partly hidden, not centring on it", flush=True)
                failed.append(est["xy"])
                continue
            origin = est["xy"].copy()
            ok = pick(mv, est)
            if not ok and "touched_top" in est:     # on its edge (2.3 cm) or standing (7.5 cm): push it over
                h = est["touched_top"]
                print(f"    block is {'on its edge' if h < 0.045 else 'standing up'} -> topple", flush=True)
                topple(mv, est, h)
                found = None
                continue
            if ok and place(mv, level, origin=origin):
                level += 1
                found = [g for g in found if np.linalg.norm(g["xy"] - origin) > 0.03]   # no re-survey
                squeeze_align.last_grip = None
                squeeze_align(mv, level)
                g = squeeze_align.last_grip
                bad = None
                if level >= 2 and g is not None and not (0.05 <= g <= 0.14):
                    bad = f"squeeze closed to {g:.3f} rad (one block = 0.08): the layers are not on top of each other"
                for fix in range(0):            # visual check off (slow, ~1 cm noise): squeeze grip decides
                    est = refine(mv, wc, STACK, STACK_YAW, log_dir, f"check{level}_{fix}",
                                 z_top=Z_TABLE + level * BLOCK[2], tower=True)
                    if est is None:
                        print(f"  check level {level}: top block not measured", flush=True)
                        if level >= 2:
                            bad = bad or "top block not found at the expected height (fallen?)"
                        break
                    d = (est["xy"] - STACK) * 1000
                    dyaw = np.rad2deg(wrap_pi2(est["yaw"] - STACK_YAW))
                    ax_ = np.array([np.cos(STACK_YAW), np.sin(STACK_YAW)])
                    d_al, d_ac = float(d @ ax_), float(d @ [-ax_[1], ax_[0]])
                    print(f"  check level {level}: top block offset along {d_al:.0f} / across {d_ac:.0f} mm, "
                          f"yaw {dyaw:.0f} deg", flush=True)
                    if level == 1:              # base placed at a known target (~2 mm, calib 2026-12-01): keep it
                        break
                    # across the 23 mm width is what topples a tower (COM leaves the support at 11.5 mm); along the
                    # 75 mm length the reading is noisy (ends of the layers merge) and 15 mm is harmless
                    if level >= 2 and abs(d_ac) > 9:
                        bad = bad or f"top block {d_ac:.0f} mm off across (tips at ~11 mm)"
                    if abs(d_ac) <= 5 and abs(d_al) <= 15 and abs(dyaw) <= 6:
                        break
                    print(f"  -> top block still off after the squeeze (logged, not re-placed)", flush=True)
                    break
                    print(f"  -> re-placing level {level}", flush=True)
                    if not pick(mv, est, z_base=(level - 1) * BLOCK[2]):
                        break
                    if not place(mv, level - 1, origin=None):
                        break
                if bad:
                    print(f"TOWER FAILED at level {level}: {bad} -> taking it apart, starting over", flush=True)
                    unstack(mv, wc, level, log_dir)
                    raise SystemExit(3)
                print(f"TOWER now {level} blocks (view saved)", flush=True)
            else:
                failed.append(est["xy"])
        if level:
            mv.go([STACK[0], STACK[1] + 0.06, 0.10], None, True, 60, tol=0.006)
            bl, im, m = look(mv, wc)
            save_view(log_dir, f"tower_final{level}", im, m)
        print(f"\nDONE: tower {level} blocks, {tries} tries, {time.time() - T_START:.0f} s", flush=True)
    except (SafetyStop, StaleWristFrame) as e:
        print(f"[SAFETY STOP] {e}", flush=True)
    finally:
        robot.stopped = False
        try:
            home(robot)
            print("ended at the start pose, torque ON", flush=True)
        except SafetyStop as e:
            print(f"[end] home refused: {e}", flush=True)
        recorder.close()
        print(f"video: {log_dir / 'run_h264.mp4'}", flush=True)
        robot.close(limp=False)


if __name__ == "__main__":
    main()
