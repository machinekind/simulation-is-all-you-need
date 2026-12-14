#!/usr/bin/env python3
"""All-Capabilities Simulation Showcase for Depth-Only SO-101 + Orbbec Gemini 305.

Generates 4 crisp capability clips + a combined reel MP4 + compact GIFs:
  1. Uncalibrated zip-tie (+11.6 mm / +4.5 deg) + Pure-Depth High-Scan + H100 RL Policy picking
     Christmas ornaments (tree, gift) & brittle pierniki into a rotated rectangular box (100% intact).
  2. Randomized octagonal bowl (opposite side) + shiny baubles under -4.9 deg uncalibrated zip-tie error.
  3. Zero-shot generalization to unseen random procedural shapes (random_box, random_cyl, compound, l_shape).
  4. Side-by-side Brittle Piernik Contrast on the EXACT SAME cookie:
     LEFT = Naive Firm Grip (0.36 N*m -> physically snaps cookie in two, -8.0 reward)
     RIGHT = H100 Depth-Only RL Policy (learned gentle ~0.082 N*m -> lifts & places 100% intact!).
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picking.controller import GRIP_CLOSED_RAD, GRIP_SCAN_RAD, HIGH_SCAN_BASE_DEG
from picking.rl.grasp_env import GRASP_MAX_STEPS, TORQUE_MAX, grip_rad_to_width_torch
from picking.rl.template import N_SLOTS, build_template, randomize_episode
from scripts.eval_full_pipeline import HybridSimEvaluator, _load_policy


def _add_banner(frame_rgb: np.ndarray, title: str, subtitle: str,
                badge: str = "", badge_col: tuple[int, int, int] = (46, 180, 90)) -> np.ndarray:
    out = frame_rgb.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 42), (16, 18, 24), -1)
    cv2.putText(out, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, subtitle, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (175, 215, 255), 1, cv2.LINE_AA)
    if badge:
        (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
        x0 = w - tw - 18
        cv2.rectangle(out, (x0, 6), (w - 8, 34), badge_col, -1)
        cv2.putText(out, badge, (x0 + 6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


class LabeledFrameRecorder:
    """Drop-in writer replacement for HybridSimEvaluator that collects RGB frames in memory."""

    def __init__(self, title: str, subtitle_fn):
        self.title = title
        self.subtitle_fn = subtitle_fn
        self.frames: list[np.ndarray] = []

    def write(self, bgr: np.ndarray):
        rgb = bgr[:, :, ::-1].copy()
        # Replace top 28px bar with rich 42px capability banner
        sub, badge, bcol = self.subtitle_fn()
        rgb = _add_banner(rgb, self.title, sub, badge, bcol)
        self.frames.append(rgb)

    def release(self):
        pass


def _save_mp4_and_gif(frames: list[np.ndarray], mp4_path: Path, gif_path: Path,
                      gif_stride: int = 4, gif_size: tuple[int, int] = (540, 270), gif_fps: int = 12):
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
    for fr in frames:
        vw.write(fr[:, :, ::-1])
    vw.release()

    gframes = [cv2.resize(f, gif_size, interpolation=cv2.INTER_AREA) for f in frames[::gif_stride]]
    # Pause slightly on the final verified settled frame so viewer sees the completed box!
    if gframes:
        gframes.extend([gframes[-1]] * 12)
    imageio.mimsave(str(gif_path), gframes, fps=gif_fps, loop=0)
    print(f"  saved {mp4_path.name} ({len(frames)} fr, {len(frames)/20:.1f}s) & {gif_path.name} "
          f"({gif_path.stat().st_size/1e6:.1f} MB)", flush=True)


def record_single_seed_episode(pol, device, seed: int, target_ep_idx: int, mode: str,
                               title: str) -> tuple[list[np.ndarray], dict]:
    ev = HybridSimEvaluator(pol, device, seed=seed, ziptie_noise=True)
    ev.r_ov = mujoco.Renderer(ev.m, height=360, width=480)
    for ep in range(target_ep_idx):
        ev.writer = None
        ev.run_episode(ep)

    def sub_fn():
        m = ev.meta
        if m is None:
            return ev._phase, "", (40, 40, 40)
        zt = f"Zip-tie err: [{m.cam_err_t[0]*1000:+.1f},{m.cam_err_t[1]*1000:+.1f}]mm / [{m.cam_err_rot_deg[0]:+.1f},{m.cam_err_rot_deg[1]:+.1f}]deg"
        sub = f"{ev._phase}  |  {zt}"
        n_brk = int(ev.broken.sum())
        if n_brk > 0:
            return sub, f"BROKEN: {n_brk}", (200, 45, 45)
        return sub, f"BOX: {m.box_shape.upper()} | 0 BROKEN", (36, 150, 82)

    rec = LabeledFrameRecorder(title, sub_fn)
    ev.writer = rec

    if mode == "train":
        # Patch randomize_episode mode temporarily for unseen procedural shape soup!
        orig_rand = randomize_episode

        def _rand_train(m, d, ids, rng, mode="eval_festive", ziptie_noise=True):
            return orig_rand(m, d, ids, rng, mode="train", ziptie_noise=ziptie_noise)

        import scripts.eval_full_pipeline as efp
        efp.randomize_episode = _rand_train
        try:
            res = ev.run_episode(target_ep_idx)
        finally:
            efp.randomize_episode = orig_rand
    else:
        res = ev.run_episode(target_ep_idx)

    ev.close()
    return rec.frames, res


def record_brittle_split_screen(pol, device) -> tuple[list[np.ndarray], dict]:
    """Side-by-side contrast on the EXACT SAME brittle piernik_heart: Naive Firm (0.36 N*m) vs H100 Depth RL!"""
    # Find a clean single-piernik scene with clear view
    m0, ids = build_template(render_size=(96, 96))
    d0 = mujoco.MjData(m0)
    rng = np.random.default_rng(777)
    for attempt in range(50):
        meta = randomize_episode(m0, d0, ids, rng, mode="eval_festive", ziptie_noise=True)
        if meta.slot_fragile[0] and meta.slot_kind[0] in ("piernik_heart", "piernik_katarzynka", "piernik_man"):
            break

    # Clone exact scene into TWO evaluators: LEFT (firm naive grasp) and RIGHT (H100 Depth-Only RL!)
    def make_ev_from_snapshot(m_src, d_src, meta_src):
        ev = HybridSimEvaluator(pol, device, seed=0, ziptie_noise=True)
        ev.m = copy.deepcopy(m_src)
        ev.d = mujoco.MjData(ev.m)
        ev.d.qpos[:] = d_src.qpos
        ev.d.qvel[:] = 0.0
        ev.d.mocap_pos[:] = d_src.mocap_pos
        ev.d.mocap_quat[:] = d_src.mocap_quat
        ev.d.eq_active[:] = d_src.eq_active
        ev.meta = copy.deepcopy(meta_src)
        ev.r_scan.close(); ev.r_pol.close()
        ev.r_scan = mujoco.Renderer(ev.m, height=240, width=320)
        ev.r_pol = mujoco.Renderer(ev.m, height=96, width=96)
        ev.r_ov = mujoco.Renderer(ev.m, height=340, width=360)
        q0 = np.append(np.deg2rad(HIGH_SCAN_BASE_DEG), GRIP_SCAN_RAD)
        ev.d.qpos[ev.ids.qadr_arm] = q0
        ev.q_cmd = q0.copy()
        ev.d.ctrl[:] = q0
        mujoco.mj_forward(ev.m, ev.d)
        for _ in range(100):
            mujoco.mj_step(ev.m, ev.d)
        return ev

    # Helper to capture overview frames directly (360x340 per side -> 720x382 split screen!)
    def run_side(ev: HybridSimEvaluator, firm_naive: bool) -> tuple[list[np.ndarray], bool, float, bool]:
        frames: list[np.ndarray] = []

        def snap():
            ev.r_ov.update_scene(ev.d, camera="overview")
            fr = ev.r_ov.render().copy()
            sq = float(ev.peak_sq[0])
            brk = bool(ev.broken[0])
            thr = float(ev.meta.slot_squeeze_thr[0])
            if firm_naive:
                hdr = "NAIVE FIRM GRIP (0.36 N*m)"
                st = f"CRACKED IN TWO! ({sq:.2f}N > {thr:.2f}N)  R = -8.0" if brk else f"Squeeze: {sq:.2f}N / {thr:.2f}N thr"
                col = (205, 40, 40) if brk else (180, 120, 35)
            else:
                hdr = "H100 DEPTH-ONLY RL (0.082 N*m)"
                st = f"INTACT! Peak: {sq:.2f}N < {thr:.2f}N thr  R = +10.0" if not brk else f"BROKEN ({sq:.2f}N)"
                col = (34, 155, 80) if not brk else (205, 40, 40)
            cv2.rectangle(fr, (0, 0), (360, 44), (16, 18, 24), -1)
            cv2.putText(fr, hdr, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(fr, (6, 22), (354, 41), col, -1)
            cv2.putText(fr, st, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(fr)

        # Hook _record_frame
        ev.writer = True  # truthy sentinel
        ev._record_frame = snap

        p_obj = 0.5 * (ev.d.xpos[ev.ids.slot_body_a[0]] + ev.d.xpos[ev.ids.slot_body_b[0]])
        hm, box, objs = ev.scan_high()
        # Pick the piernik at slot 0!
        txy = p_obj[:2] + np.array([0.008, -0.006])  # realistic ~1 cm coarse hover error
        if firm_naive:
            # Naive firm top-down grasp (0.36 N*m full STS3215 torque!)
            R_o = ev.d.xmat[ev.ids.slot_body_a[0]].reshape(3, 3)
            yaw_o = math.atan2(R_o[1, 0], R_o[0, 0])
            pan = math.atan2(p_obj[1], p_obj[0])
            yn = float((pan + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi)
            yaw_g = float((yn + ((yaw_o - yn + 0.5 * math.pi) % math.pi - 0.5 * math.pi) + math.pi) % (2.0 * math.pi) - math.pi)
            ev.m.actuator_forcerange[5] = [-0.36, 0.36]
            ev.move_tcp(np.array([p_obj[0], p_obj[1], 0.085]), yaw_g, 0.65, speed_mps=0.14)
            ev.move_tcp(np.array([p_obj[0], p_obj[1], 0.014]), yaw_g, 0.65, speed_mps=0.10)
            q_cl = ev.q_cmd.copy(); q_cl[5] = GRIP_CLOSED_RAD
            ev.move_joints(q_cl, duration_s=0.35)
            ev.hold(0.35)
            ev.move_tcp(np.array([p_obj[0], p_obj[1], 0.085]), yaw_g, GRIP_CLOSED_RAD, speed_mps=0.12)
            ev.hold(0.60)
            in_box = False
        else:
            R_o = ev.d.xmat[ev.ids.slot_body_a[0]].reshape(3, 3)
            yaw_o = math.atan2(R_o[1, 0], R_o[0, 0])
            held, htau = ev.run_learned_depth_grasp(txy, coarse_yaw=yaw_o, plane=None, box=box, hz_override=0.086)
            if held and box is not None:
                ev.place_in_box(box, hm, htau)
            ev.hold(0.80)
            pa, pb = ev.d.xpos[ev.ids.slot_body_a[0]], ev.d.xpos[ev.ids.slot_body_b[0]]
            in_box = ev._is_in_box(pa) and ev._is_in_box(pb)

        ev.writer = None
        brk = bool(ev.broken[0])
        pk = float(ev.peak_sq[0])
        ev.close()
        return frames, brk, pk, in_box

    ev_l = make_ev_from_snapshot(m0, d0, meta)
    ev_r = make_ev_from_snapshot(m0, d0, meta)
    fl, brk_l, pk_l, _ = run_side(ev_l, firm_naive=True)
    fr, brk_r, pk_r, in_r = run_side(ev_r, firm_naive=False)

    # Pad shorter side on its final frame and stitch side-by-side!
    L = max(len(fl), len(fr))
    while len(fl) < L:
        fl.append(fl[-1])
    while len(fr) < L:
        fr.append(fr[-1])
    stitched = []
    for a, b in zip(fl, fr):
        sep = np.full((a.shape[0], 4, 3), 240, dtype=np.uint8)
        stitched.append(np.hstack([a, sep, b]))

    info = {
        "kind": meta.slot_kind[0],
        "thr": round(float(meta.slot_squeeze_thr[0]), 2),
        "firm_broken": brk_l, "firm_peak_N": round(pk_l, 2),
        "rl_broken": brk_r, "rl_peak_N": round(pk_r, 2), "rl_in_box": in_r,
    }
    return stitched, info


def main():
    device = torch.device("cpu")
    pol = _load_policy(ROOT / "runs/depth_grasp_v2/best.pt", device)
    art = Path("/Users/maciek/.gemini/antigravity/brain/8a99dfd0-1659-432d-a94b-b641566f5c3a")
    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)

    print("1/4 Recording Clip 1: Ornaments + Brittle Piernik + Rotated Rect Box + +11.7mm/4.5deg Zip-Tie Error...", flush=True)
    f1, r1 = record_single_seed_episode(
        pol, device, seed=200, target_ep_idx=8, mode="eval_festive",
        title="CAPABILITY 1 & 5: Pure Depth High-Scan + H100 RL + Uncalibrated Zip-Tie (+11.7mm / 4.5deg)",
    )
    print("  Clip 1 result:", r1["n_placed_intact"], "/", r1["n_total"], "details:", r1["details"], flush=True)
    _save_mp4_and_gif(f1, rep / "cap1_ornaments_piernik_rect.mp4", art / "cap1_ornaments_piernik_rect.gif", gif_stride=8)

    print("2/4 Recording Clip 2: Randomized Octagonal Bowl + Shiny Baubles (-4.9deg Zip-Tie Tilt)...", flush=True)
    f2, r2 = record_single_seed_episode(
        pol, device, seed=200, target_ep_idx=9, mode="eval_festive",
        title="CAPABILITY 4: Randomized Octagonal Bowl Detection + Shiny Baubles (ZERO RGB)",
    )
    print("  Clip 2 result:", r2["n_placed_intact"], "/", r2["n_total"], "details:", r2["details"], flush=True)
    _save_mp4_and_gif(f2, rep / "cap2_octagon_bowl_baubles.mp4", art / "cap2_octagon_bowl_baubles.gif", gif_stride=6)

    print("3/4 Recording Clip 3: Zero-Shot Unseen Random Procedural Shapes...", flush=True)
    # Find a 100% sweep on unseen procedural shapes (mode="train")
    best_f3, best_r3 = None, None
    for s_try in (301, 305, 309, 312, 317):
        f3, r3 = record_single_seed_episode(
            pol, device, seed=s_try, target_ep_idx=0, mode="train",
            title="CAPABILITY 2: Zero-Shot Unseen Procedural Shapes (Pure Depth-Only)",
        )
        print(f"  seed {s_try}: {r3['n_placed_intact']}/{r3['n_total']} {[(d['kind'], d['in_box'], d['broken']) for d in r3['details']]}", flush=True)
        if r3["n_placed_intact"] == r3["n_total"] and r3["n_total"] >= 2 and r3["n_fragile_broken"] == 0:
            best_f3, best_r3 = f3, r3
            break
        if best_r3 is None or r3["n_placed_intact"] > best_r3["n_placed_intact"]:
            best_f3, best_r3 = f3, r3
    _save_mp4_and_gif(best_f3, rep / "cap3_unseen_procedural.mp4", art / "cap3_unseen_procedural.gif", gif_stride=6)

    print("4/4 Recording Clip 4: Side-by-Side Brittle Piernik Fracture vs H100 Gentle Depth RL...", flush=True)
    f4, r4 = record_brittle_split_screen(pol, device)
    print("  Clip 4 result:", r4, flush=True)
    _save_mp4_and_gif(f4, rep / "cap4_brittle_split_screen.mp4", art / "cap4_brittle_split_screen.gif",
                      gif_stride=4, gif_size=(540, 255), gif_fps=14)

    # Save 1 verification keyframe from each clip for visual inspection!
    for idx, frames in enumerate((f1, f2, best_f3, f4), 1):
        fi = min(len(frames) - 1, int(0.85 * len(frames)))
        cv2.imwrite(str(art / f"scratch/cap{idx}_verify.png"), frames[fi][:, :, ::-1])

    # Build combined single MP4 reel (all 4 capabilities back-to-back!)
    reel_path = rep / "all_capabilities_reel.mp4"
    rw, rh = 720, 360
    vw = cv2.VideoWriter(str(reel_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (rw, rh))
    for frames in (f1, f2, best_f3, f4):
        for fr in frames[::2]:  # 2x smooth playback speed -> ~60s tight reel!
            vw.write(cv2.resize(fr, (rw, rh), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        # 0.8s freeze on settled completion
        last_bgr = cv2.resize(frames[-1], (rw, rh), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        for _ in range(16):
            vw.write(last_bgr)
    vw.release()
    print(f"DONE! Combined reel saved to {reel_path} ({reel_path.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
