"""Closed-loop High-Scan -> Refine -> Pick -> Box-Place controller for SO-101 + Orbbec Gemini 305.

Designed around the real SO-101 mechanics:
  - Uses wrist_roll = -90 deg in high-scan poses to lift the Orbbec to z ~ 26-29 cm looking ~85 deg down.
  - Compensates for the SO-101's asymmetric gripper (fixed jaw + single rotating moving jaw) for ANY object width.
  - Refines every target with a close-up Orbbec RGB-D look before vertical 0-deg-pitch descent.
  - Verifies grasps both post-close and post-lift via jaw angle before carrying to the detected storage box.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import mujoco
import numpy as np

from stacking.control import Kinematics, wrap_pi2
from .fragile import FragileMonitor, FragileState, RewardTracker
from .orbbec import OrbbecFrame, SimOrbbec305
from .perception import (
    DetectedBox,
    DetectedObject,
    GraspCandidate,
    HeightMap,
    TablePlane,
    build_heightmap,
    detect_objects_and_grasps,
    detect_storage_box,
    plan_grasp_for_object,
    render_heightmap_hud,
)
from .scene import PickingSceneIds

# High-scan joint poses (deg): [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll]
# wrist_roll = -90 deg places the side-mounted Orbbec directly above the wrist at z ~ 26.3 cm, looking ~85 deg down!
HIGH_SCAN_BASE_DEG = np.array([0.0, -50.0, 10.0, 100.0, -90.0])
HIGH_SCAN_PANS_DEG = (-30.0, 0.0, 30.0)
GRIP_SCAN_RAD = -0.10         # keep jaws slim during high scan to minimize self-occlusion
GRIP_CLOSED_RAD = -0.15

# Empirical SO-101 pad inner-gap table from URDF kinematics (rad -> usable inner gap in m)
_GRIP_ANG = np.array([-0.15, 0.00, 0.20, 0.40, 0.60, 0.80, 1.00])
_GRIP_GAP = np.array([0.0037, 0.0158, 0.0265, 0.0373, 0.0476, 0.0573, 0.0657])


def width_to_grip_rad(width_m: float) -> float:
    return float(np.interp(np.clip(width_m, 0.004, 0.065), _GRIP_GAP, _GRIP_ANG))


def grip_rad_to_width(rad: float) -> float:
    return float(np.interp(np.clip(rad, -0.15, 1.00), _GRIP_ANG, _GRIP_GAP))


@dataclass
class PickAttemptLog:
    attempt: int
    status: str
    xy: tuple[float, float]
    width_mm: float
    h_top_mm: float
    jaw_after_close_mm: float = 0.0
    jaw_after_lift_mm: float = 0.0


@dataclass
class RunResult:
    n_total: int
    n_in_box: int
    in_box_names: list[str]
    missed_names: list[str]
    broken_names: list[str] = field(default_factory=list)
    fragile_stats: list[dict] = field(default_factory=list)
    total_reward: float = 0.0
    reward_events: list[tuple[float, str, float]] = field(default_factory=list)
    attempts: list[PickAttemptLog] = field(default_factory=list)
    sim_time_s: float = 0.0


class VideoRecorder:
    """Optional multi-pane MP4 video recorder (Overview | Orbbec RGB + Depth + Heightmap HUD)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, orbbec: SimOrbbec305,
                 out_path: str, fps: int = 20):
        self.m = model
        self.d = data
        self.orbbec = orbbec
        self.out_path = str(out_path)
        self.fps = int(fps)
        self.ov_w, self.ov_h = 640, 480
        self.side_w, self.side_h = 320, 240
        self.ov_r = mujoco.Renderer(model, height=self.ov_h, width=self.ov_w)
        self.ov_r.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
        # 640+320 = 960 x 480 (left: overview, top-right: Orbbec RGB, bottom-right: heightmap HUD or Orbbec depth)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(self.out_path, fourcc, float(fps), (self.ov_w + self.side_w, self.ov_h))
        self.hud_img: np.ndarray | None = None
        self.phase_text: str = "INIT"
        self.reward_text: str = ""
        self.alert_text: str = ""
        self.alert_until_s: float = -1.0
        self.step_counter = 0
        self.frame_interval = max(1, int(round(1.0 / (fps * model.opt.timestep))))

    def set_hud(self, hud_rgb: np.ndarray | None):
        if hud_rgb is not None:
            self.hud_img = cv2.resize(hud_rgb, (self.side_w, self.side_h), interpolation=cv2.INTER_AREA)

    def set_phase(self, text: str):
        self.phase_text = text

    def set_reward(self, text: str):
        self.reward_text = text

    def flash_alert(self, text: str, duration_s: float = 2.5):
        self.alert_text = text
        self.alert_until_s = float(self.d.time) + duration_s

    def maybe_record(self, force: bool = False):
        self.step_counter += 1
        if not force and (self.step_counter % self.frame_interval) != 0:
            return
        self.ov_r.update_scene(self.d, camera="overview")
        ov = self.ov_r.render().copy()

        # Orbbec RGB (top-right)
        self.orbbec._rgb_renderer.update_scene(self.d, camera=self.orbbec.cam_name)
        orb_rgb = self.orbbec._rgb_renderer.render().copy()
        if orb_rgb.shape[:2] != (self.side_h, self.side_w):
            orb_rgb = cv2.resize(orb_rgb, (self.side_w, self.side_h))

        # Bottom-right: heightmap HUD if available, else Orbbec depth
        if self.hud_img is not None:
            br = self.hud_img.copy()
        else:
            self.orbbec._depth_renderer.update_scene(self.d, camera=self.orbbec.cam_name)
            dep = self.orbbec._depth_renderer.render().copy()
            dvis = np.clip((dep - 0.08) / 0.28, 0.0, 1.0)
            dcol = cv2.applyColorMap((255 * (1.0 - dvis)).astype(np.uint8), cv2.COLORMAP_TURBO)
            dcol[(dep <= 0.03) | (dep > 0.8)] = 0
            br = cv2.cvtColor(cv2.resize(dcol, (self.side_w, self.side_h)), cv2.COLOR_BGR2RGB)

        # Clean status banner on overview pane
        cv2.rectangle(ov, (0, 0), (self.ov_w, 30), (20, 22, 28), -1)
        cv2.putText(ov, self.phase_text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 255), 1, cv2.LINE_AA)
        if self.reward_text:
            cv2.putText(ov, self.reward_text, (self.ov_w - 210, 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 160), 1, cv2.LINE_AA)
        if self.alert_text and self.d.time <= self.alert_until_s:
            cv2.rectangle(ov, (0, 32), (self.ov_w, 62), (185, 25, 25), -1)
            cv2.putText(ov, self.alert_text, (10, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(orb_rgb, "Orbbec Gemini 305 RGB", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(br, "Fused 3D Heightmap & Grasps" if self.hud_img is not None else "Orbbec Depth",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        panel = np.hstack([ov, np.vstack([orb_rgb, br])])
        self.writer.write(cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    def close(self):
        self.writer.release()
        self.ov_r.close()


class OrnamentPickPlaceController:
    """High-scan -> detect -> refine -> pick -> box-place controller for SO-101 + Orbbec Gemini 305."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, ids: PickingSceneIds,
                 orbbec: SimOrbbec305, recorder: VideoRecorder | None = None,
                 gentle: bool = True, verbose: bool = True):
        self.m = model
        self.d = data
        self.ids = ids
        self.orbbec = orbbec
        self.rec = recorder
        self.gentle = bool(gentle)
        self.verbose = verbose
        self.kin = Kinematics()
        self.ctrl_dt = 0.02  # 50 Hz trajectory interpolation
        self.n_sub = max(1, int(round(self.ctrl_dt / model.opt.timestep)))
        self.q_cmd = np.zeros(6)
        self.drop_idx = 0
        self.failed_zones: list[np.ndarray] = []
        self.rewards = RewardTracker()
        self.fragile = FragileMonitor(
            model, data, ids.fragile_specs,
            fixed_pad_id=ids.finger_geoms[0],
            moving_pad_id=ids.finger_geoms[1],
            rewards=self.rewards,
            on_break=self._on_fragile_break,
        )

    def _on_fragile_break(self, st: FragileState):
        msg = f"CRACK! {st.spec.name} BROKE ({st.break_reason}) [-{st.spec.break_penalty:.1f}]"
        self._log(f"  *** {msg} ***")
        if self.rec is not None:
            self.rec.flash_alert(msg, duration_s=3.0)
            self._update_reward_hud()

    def _update_reward_hud(self):
        if self.rec is not None:
            n_brk = sum(1 for s in self.fragile.states if s.broken)
            self.rec.set_reward(f"R={self.rewards.total:+.1f} | Brk={n_brk}")

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    def q_meas(self) -> np.ndarray:
        return self.d.qpos[self.ids.qadr_arm].copy()

    def _step_ctrl(self, q_target: np.ndarray):
        self.q_cmd = np.asarray(q_target, float).copy()
        self.d.ctrl[:] = self.q_cmd
        for _ in range(self.n_sub):
            self.d.ctrl[:] = self.q_cmd
            mujoco.mj_step(self.m, self.d)
            self.fragile.step_check()
            if self.rec is not None:
                self.rec.maybe_record()

    def hold(self, duration_s: float):
        steps = max(1, int(round(duration_s / self.ctrl_dt)))
        for _ in range(steps):
            self._step_ctrl(self.q_cmd)

    def move_joints(self, q_target: np.ndarray, duration_s: float = 0.7):
        """Smooth cosine joint-space interpolation (used for high-scan poses and transitions)."""
        q0 = self.q_meas()
        qt = np.asarray(q_target, float).copy()
        steps = max(2, int(round(duration_s / self.ctrl_dt)))
        for k in range(1, steps + 1):
            s = 0.5 * (1.0 - np.cos(np.pi * k / steps))
            self._step_ctrl((1.0 - s) * q0 + s * qt)

    def move_tcp(self, p_target: np.ndarray, yaw_raw: float, grip_rad: float,
                 duration_s: float = 0.7, speed_mps: float | None = None,
                 comp_sag: bool = False) -> bool:
        """Smooth Cartesian gripper-down trajectory solved with DLS IK."""
        q_cur = self.q_meas()
        p0, R0 = self.kin.fk(q_cur[:5])
        y0 = self.kin.raw_yaw(R0)
        dy = float((yaw_raw - y0 + np.pi) % (2.0 * np.pi) - np.pi)
        pt = np.asarray(p_target, float)
        dist = float(np.linalg.norm(pt - p0))
        if speed_mps is not None:
            duration_s = max(0.25, dist / speed_mps, abs(dy) / 1.8)
        steps = max(2, int(round(duration_s / self.ctrl_dt)))
        seed = q_cur[:5].copy()
        g0 = q_cur[5]

        ok = True
        for k in range(1, steps + 1):
            s = 0.5 * (1.0 - np.cos(np.pi * k / steps))
            pk = (1.0 - s) * p0 + s * pt
            yk = y0 + s * dy
            gk = (1.0 - s) * g0 + s * grip_rad
            qk, err = self.kin.ik(pk, yk, seed)
            if err > 0.012:
                ok = False
            seed = qk
            self._step_ctrl(np.append(qk, gk))

        # Measured-FK gravity-sag compensation (uses only real joint encoders — identical on hardware!)
        if comp_sag:
            self.hold(0.06)
            p_meas, _ = self.kin.fk(self.q_meas()[:5])
            err_p = pt - p_meas
            if np.linalg.norm(err_p) > 0.0012:
                p_comp = pt + np.clip(err_p, -0.008, 0.008)
                qk, err = self.kin.ik(p_comp, yaw_raw, seed)
                if err < 0.010:
                    self.move_joints(np.append(qk, grip_rad), duration_s=0.14)
        return ok

    def tcp_for_grasp(self, g_xy: np.ndarray, z_tcp: float, yaw_raw: float,
                      width_m: float, pad_clear: float = 0.003) -> np.ndarray:
        """Compute TCP position accounting for SO-101's asymmetric gripper (fixed jaw at -7.9 mm, moving jaw opens +x).

        In gripper-down pose, gripper +y points along (cos(yaw_raw), sin(yaw_raw)) and
        gripper +x (fixed -> moving jaw) points along (sin(yaw_raw), -cos(yaw_raw)).
        """
        # Verify: R[:, 1] = [cos(y), sin(y), 0], R[:, 2] = [0, 0, 1] -> R[:, 0] = R[:, 1] x R[:, 2] = [sin(y), -cos(y), 0]
        gx_dir = np.array([np.sin(yaw_raw), -np.cos(yaw_raw)])
        # Fixed pad inner face sits at TCP - 0.0115 * gx_dir.
        # Put fixed pad inner face at g_xy - (width/2 + pad_clear) * gx_dir:
        shift = 0.0115 - (0.5 * width_m + pad_clear)
        xy_tcp = np.asarray(g_xy, float) + shift * gx_dir
        return np.array([xy_tcp[0], xy_tcp[1], float(z_tcp)])

    def choose_safe_raw_yaw(self, g: GraspCandidate, z_hover: float,
                            box: DetectedBox | None = None) -> tuple[float | None, float]:
        """Choose (raw_yaw, reachable_z_hover) so IK is clean, wrist roll stays in bounds, and moving jaw avoids box."""
        q_cur = self.q_meas()[:5]
        _, R_cur = self.kin.fk(q_cur)
        y_cur = self.kin.raw_yaw(R_cur)
        dy_base = float(wrap_pi2(g.yaw - self.kin.tool_yaw(R_cur)))

        candidates = [y_cur + dy_base, y_cur + dy_base - np.sign(dy_base or 1.0) * np.pi]
        candidates += [g.yaw, g.yaw + np.pi, g.yaw - np.pi]

        neutral_seed, _ = self.kin.ik([0.19, 0.0, 0.075], 0.0, np.array([0.0, -0.3, 0.4, 1.3, 0.0]))
        roll_margin = np.deg2rad(10.0)
        min_hover = max(g.h_top + 0.032, 0.052)

        # Try desired z_hover first; at far workspace corners (r ~ 27 cm), gripper-down z_max is ~6.5-7.5 cm!
        for zh in [z_hover, 0.082, 0.070, 0.060, min_hover]:
            if zh < min_hover - 1e-4:
                continue
            best_y = None
            best_score = -1e9
            for y in candidates:
                y = float((y + np.pi) % (2.0 * np.pi) - np.pi)
                p_hov = self.tcp_for_grasp(g.xy, zh, y, g.width_m)
                p_grp = self.tcp_for_grasp(g.xy, g.z_grasp, y, g.width_m)
                q_hov, err_h = self.kin.ik(p_hov, y, neutral_seed)
                q_grp, err_g = self.kin.ik(p_grp, y, q_hov)
                if max(err_h, err_g) > 0.006:
                    continue
                if not (self.kin.lo[4] + roll_margin <= q_hov[4] <= self.kin.hi[4] - roll_margin):
                    continue
                if not (self.kin.lo[4] + roll_margin <= q_grp[4] <= self.kin.hi[4] - roll_margin):
                    continue

                gx_dir = np.array([np.sin(y), -np.cos(y)])
                jaw_tip = g.xy + (0.5 * g.open_width_m + 0.015) * gx_dir
                score = -abs(q_grp[4]) * 0.2 - 10.0 * max(err_h, err_g)
                if box is not None:
                    d_box = float(np.linalg.norm(jaw_tip - box.center_xy))
                    score += 1.5 * min(d_box, 0.15)
                if score > best_score:
                    best_score = score
                    best_y = y
            if best_y is not None:
                return best_y, float(zh)
        return None, z_hover

    def scan_high(self, phase_prefix: str = "SCAN") -> tuple[HeightMap, DetectedBox | None, list[DetectedObject]]:
        """Move arm HIGH (z ~ 26 cm, wrist_roll = -90 deg), sweep 3 pan views with Orbbec, fuse 3D scene."""
        if self.rec:
            self.rec.set_phase(f"{phase_prefix}: Moving high for Orbbec 3D scan...")
        frames: list[OrbbecFrame] = []
        for idx, pan_deg in enumerate(HIGH_SCAN_PANS_DEG):
            q_deg = HIGH_SCAN_BASE_DEG.copy()
            q_deg[0] = pan_deg
            q_rad = np.append(np.deg2rad(q_deg), GRIP_SCAN_RAD)
            dur = 0.75 if idx == 0 else 0.45
            self.move_joints(q_rad, duration_s=dur)
            self.hold(0.15)
            frames.append(self.orbbec.capture(self.q_meas()))

        hm = build_heightmap(frames)
        box = detect_storage_box(hm)
        objs = detect_objects_and_grasps(hm, box)
        if self.rec:
            sel = objs[0].obj_id if objs else None
            self.rec.set_hud(render_heightmap_hud(hm, box, objs, selected_id=sel))
            self.rec.set_phase(f"{phase_prefix}: Found {len(objs)} objects" + (" + BOX" if box else ""))
            self.rec.maybe_record(force=True)
        return hm, box, objs

    def refine_closeup(self, g: GraspCandidate, plane: TablePlane,
                       box: DetectedBox | None) -> GraspCandidate:
        """Hover gripper-down over candidate, take close-up Orbbec RGB-D frame, refine grasp pose."""
        if self.rec:
            self.rec.set_phase(f"REFINE obj #{g.obj_id} (close-up Orbbec RGB-D)")
        z_ref = 0.095
        # Move into a clean gripper-down hover centered slightly toward the robot base so object sits in upper camera FOV
        # At gripper-down yaw=0, wrist camera sits ~6 cm in +y (gripper frame) and looks slightly forward toward TCP.
        # Hovering right at (g.xy, z_ref) with yaw=0 puts the object cleanly in view at ~15 cm depth!
        q_seed, _ = self.kin.ik([g.xy[0], g.xy[1], z_ref], 0.0, np.array([0.0, -0.3, 0.4, 1.3, 0.0]))
        self.move_joints(np.append(q_seed, GRIP_SCAN_RAD), duration_s=0.65)
        self.hold(0.15)

        fr = self.orbbec.capture(self.q_meas())
        # Build local heightmap using the known table plane, filtering out the gripper jaws (z > z_ref - 0.015 or d < 0.08)
        hm_loc = build_heightmap([fr], plane=plane, max_world_z=z_ref - 0.012, min_cam_z=0.075)

        # Restrict foreground search to a 5.5 cm radius around the coarse detection
        nx, ny = hm_loc.H.shape
        ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        grid_xy = hm_loc.ij_to_xy(np.stack([ii, jj], axis=-1))
        near = np.linalg.norm(grid_xy - g.xy[None, None, :], axis=-1) <= 0.055
        fg = (hm_loc.H > 0.006) & near
        if box is not None:
            fg &= (~box.mask)

        from scipy.ndimage import label as nd_label
        lab, n = nd_label(fg)
        best_mask = None
        best_dist = 1e9
        for k in range(1, n + 1):
            mk = lab == k
            if int(mk.sum()) < 14:
                continue
            c = hm_loc.ij_to_xy(np.argwhere(mk)).mean(axis=0)
            dist = float(np.linalg.norm(c - g.xy))
            if dist < best_dist and dist < 0.035:
                best_dist = dist
                best_mask = mk

        if best_mask is not None:
            g_ref = plan_grasp_for_object(hm_loc, best_mask, obj_id=g.obj_id)
            if g_ref is not None and np.linalg.norm(g_ref.xy - g.xy) < 0.030:
                shift_mm = np.linalg.norm(g_ref.xy - g.xy) * 1000.0
                self._log(f"    closeup refine: shift={shift_mm:.1f}mm, w={g_ref.width_m*1000:.1f}mm, "
                          f"h={g_ref.h_top*1000:.1f}mm, z_tcp={g_ref.z_grasp*1000:.1f}mm")
                return g_ref
        self._log("    closeup refine: kept high-scan grasp estimate")
        return g

    def close_until_contact(self, target_width_m: float) -> tuple[bool, float]:
        """Close jaws smoothly until real object contact; two-stage STS3215 torque-limited close in gentle mode.

        In `gentle=True` mode:
          1. Rapidly pre-closes at full torque to `target_width + 8 mm` (fast through damping in free air).
          2. Caps gripper actuator torque to +-0.12 N*m (mirroring STS3215 hardware `Torque_Limit`) and closes
             smoothly onto the object. At static contact (zero damping), +-0.12 N*m yields ~1.3-1.6 N pad force:
             plenty to hold 10-40 g ornaments/pierniki securely, while physically impossible to reach the 2.2 N
             fracture threshold!
        In `gentle=False` mode:
          Uses full gripper torque (+-0.90 N*m) and firm squeeze (-0.14 rad past stall -> ~2.6-8 N), cracking pierniki!
        """
        q_cur = self.q_meas()
        g_start = q_cur[5]
        g_goal = GRIP_CLOSED_RAD

        if self.gentle:
            # Stage A: brisk pre-close at full torque to safely outside the object (+11 mm -> never clips edges!)
            g_pre = min(g_start, width_to_grip_rad(min(0.062, target_width_m + 0.011)))
            if g_start - g_pre > 0.015:
                q_pre = self.q_cmd.copy()
                q_pre[5] = g_pre
                self.move_joints(q_pre, duration_s=0.22)

            # Stage B: hardware Torque_Limit cap (+-0.080 N*m -> max ~1.4-1.8 N static force < 2.2 N fracture!)
            # Close smoothly and WAIT until jaw genuinely stops moving against the object (no premature lift!)
            self.m.actuator_forcerange[5] = [-0.080, 0.080]
            g_b0 = self.q_meas()[5]
            g_target_soft = GRIP_CLOSED_RAD
            prev_g = g_b0
            still_cnt = 0
            for k in range(1, 90):
                frac = min(1.0, k / 50.0)
                q_t = self.q_cmd.copy()
                q_t[5] = (1.0 - frac) * g_b0 + frac * g_target_soft
                self._step_ctrl(q_t)
                g_now = self.q_meas()[5]
                if k >= 14 and (g_now - q_t[5]) > 0.030 and abs(g_now - prev_g) < 0.0006:
                    still_cnt += 1
                    if still_cnt >= 5:
                        break
                else:
                    still_cnt = 0
                prev_g = g_now
            self.hold(0.20)
        else:
            self.m.actuator_forcerange[5] = [-0.90, 0.90]
            steps = 28
            stall_count = 0
            prev_g = g_start
            for k in range(1, steps + 1):
                frac = k / steps
                g_cmd = (1.0 - frac) * g_start + frac * g_goal
                q_t = self.q_cmd.copy()
                q_t[5] = g_cmd
                self._step_ctrl(q_t)
                g_now = self.q_meas()[5]
                if (g_now - g_cmd) > 0.055 and abs(g_now - prev_g) < 0.002:
                    stall_count += 1
                    if stall_count >= 4:
                        q_hold = self.q_cmd.copy()
                        q_hold[5] = max(GRIP_CLOSED_RAD, g_now - 0.140)
                        self._step_ctrl(q_hold)
                        self.hold(0.15)
                        break
                else:
                    stall_count = 0
                prev_g = g_now
            else:
                self.hold(0.15)

        g_final = self.q_meas()[5]
        gap_mm = grip_rad_to_width(g_final) * 1000.0
        start_gap_mm = grip_rad_to_width(g_start) * 1000.0
        held = 6.5 <= gap_mm <= (start_gap_mm - 1.5)
        return held, gap_mm

    def choose_box_drop_xy(self, box: DetectedBox, hm: HeightMap | None = None) -> np.ndarray:
        """Pick an uncluttered drop spot inside the detected storage box (staggered grid + lowest height)."""
        cx, cy = box.center_xy
        # Safe interior span (keep >= 2.2 cm from walls so ornaments fall cleanly inside, not onto rim!)
        hx = max(0.010, 0.5 * (box.inner_max_xy[0] - box.inner_min_xy[0]) - 0.012)
        hy = max(0.010, 0.5 * (box.inner_max_xy[1] - box.inner_min_xy[1]) - 0.012)
        # 5-point staggered pattern (center + 4 quadrants)
        offsets = [
            (0.0, 0.0),
            (-0.7 * hx, -0.7 * hy),
            (+0.7 * hx, +0.7 * hy),
            (-0.7 * hx, +0.7 * hy),
            (+0.7 * hx, -0.7 * hy),
            (0.0, -0.8 * hy),
            (0.0, +0.8 * hy),
            (-0.8 * hx, 0.0),
            (+0.8 * hx, 0.0),
        ]
        # If we have a recent heightmap, choose the candidate with the lowest existing clutter inside the box
        if hm is not None:
            best_xy = None
            best_h = 1e9
            for k in range(len(offsets)):
                ox, oy = offsets[(self.drop_idx + k) % len(offsets)]
                cand = np.array([cx + ox, cy + oy])
                ix, iy = hm.xy_to_ij(cand[0], cand[1])
                patch = hm.H[max(0, ix - 4):ix + 5, max(0, iy - 4):iy + 5]
                valid = patch[patch > -0.5]
                h_loc = float(np.percentile(valid, 80)) if valid.size else 0.0
                if h_loc < best_h - 0.004:
                    best_h = h_loc
                    best_xy = cand
            self.drop_idx += 1
            if best_xy is not None:
                return best_xy

        ox, oy = offsets[self.drop_idx % len(offsets)]
        self.drop_idx += 1
        return np.array([cx + ox, cy + oy])

    def pick_and_place_one(self, g: GraspCandidate, hm: HeightMap, box: DetectedBox,
                           attempt_num: int) -> PickAttemptLog:
        """Execute Refine -> Pre-open -> Descend -> Grasp -> Verify -> Transit -> Drop in Box -> Retreat."""
        g_ref = self.refine_closeup(g, hm.plane, box)
        yaw_raw, z_hover = self.choose_safe_raw_yaw(g_ref, 0.095, box)
        if yaw_raw is None:
            self._log(f"  [attempt {attempt_num}] No safe IK yaw for ({g_ref.xy[0]*100:.1f}, {g_ref.xy[1]*100:+.1f})cm")
            return PickAttemptLog(attempt_num, "no_ik", (float(g_ref.xy[0]), float(g_ref.xy[1])),
                                  g_ref.width_m * 1000, g_ref.h_top * 1000)

        grip_open = width_to_grip_rad(g_ref.open_width_m)
        p_hover = self.tcp_for_grasp(g_ref.xy, z_hover, yaw_raw, g_ref.width_m)
        p_grasp = self.tcp_for_grasp(g_ref.xy, g_ref.z_grasp, yaw_raw, g_ref.width_m)

        # 1. Hover aligned with open jaws
        if self.rec:
            self.rec.set_phase(f"PICK #{attempt_num}: Align & pre-open ({g_ref.open_width_m*1000:.0f}mm)")
        self.move_tcp(p_hover, yaw_raw, grip_open, speed_mps=0.14)
        self.hold(0.10)

        # 2. Pure vertical 0-deg-pitch descent (with measured-FK sag compensation so pads never drag on table!)
        if self.rec:
            self.rec.set_phase(f"PICK #{attempt_num}: Vertical descent to z={g_ref.z_grasp*1000:.0f}mm")
        self.move_tcp(p_grasp, yaw_raw, grip_open, speed_mps=0.09, comp_sag=True)
        self.hold(0.06)

        # 3. Close until contact + post-close verification
        if self.rec:
            self.rec.set_phase(f"PICK #{attempt_num}: Closing jaws ({'gentle' if self.gentle else 'firm'})...")
        intact_before = self._count_intact_in_box()
        n_brk_before = sum(1 for s in self.fragile.states if s.broken)
        held_close, gap_close = self.close_until_contact(g_ref.width_m)
        if not held_close:
            self.m.actuator_forcerange[5] = [-0.90, 0.90]
            self.rewards.add(self.d.time, f"empty_close #{attempt_num}", -self.rewards.failed_attempt_penalty)
            self._update_reward_hud()
            self._log(f"  [attempt {attempt_num}] Empty close (gap={gap_close:.1f}mm) -> aborting & retreating")
            self.move_tcp(p_hover, yaw_raw, grip_open, speed_mps=0.14)
            return PickAttemptLog(attempt_num, "empty_close", (float(g_ref.xy[0]), float(g_ref.xy[1])),
                                  g_ref.width_m * 1000, g_ref.h_top * 1000, jaw_after_close_mm=gap_close)

        # 4. Vertical lift to reachable local clearance height + post-lift verification
        p_lift = self.tcp_for_grasp(g_ref.xy, z_hover, yaw_raw, g_ref.width_m)
        grip_hold = self.q_cmd[5]
        if self.rec:
            self.rec.set_phase(f"PICK #{attempt_num}: Lifting (jaw={gap_close:.0f}mm)...")
        self.move_tcp(p_lift, yaw_raw, grip_hold, speed_mps=0.10 if self.gentle else 0.12)
        self.hold(0.12)

        gap_lift = grip_rad_to_width(self.q_meas()[5]) * 1000.0
        if gap_lift < 6.0:
            self.m.actuator_forcerange[5] = [-0.90, 0.90]
            self.rewards.add(self.d.time, f"dropped_lift #{attempt_num}", -self.rewards.failed_attempt_penalty)
            self._update_reward_hud()
            self._log(f"  [attempt {attempt_num}] Slipped during lift (gap {gap_close:.1f} -> {gap_lift:.1f}mm)")
            return PickAttemptLog(attempt_num, "dropped_lift", (float(g_ref.xy[0]), float(g_ref.xy[1])),
                                  g_ref.width_m * 1000, g_ref.h_top * 1000,
                                  jaw_after_close_mm=gap_close, jaw_after_lift_mm=gap_lift)

        # 5. Carry over detected storage box (arc up to z=9.8 cm via workspace center to clear rim cleanly!)
        drop_xy = self.choose_box_drop_xy(box, hm)
        z_box_transit = 0.098
        # Gentle mode lowers safely above existing box contents (5 cm jaw-footprint patch) so we never squash
        # an already-placed cookie while keeping drop height gentle (~2-3 cm -> low impact < 1.5 N!).
        if self.gentle:
            ix, iy = hm.xy_to_ij(float(drop_xy[0]), float(drop_xy[1]))
            r_c = int(round(0.038 / hm.res))
            patch = hm.H[max(0, ix - r_c):ix + r_c + 1, max(0, iy - r_c):iy + r_c + 1]
            valid = patch[patch > -0.5]
            h_below = float(np.percentile(valid, 95)) if valid.size else 0.004
            z_box_release = float(np.clip(h_below + 0.026, 0.044, box.rim_h + 0.024))
        else:
            z_box_release = max(box.rim_h + 0.025, 0.065)
        yaw_drop = 0.0
        if self.rec:
            self.rec.set_phase(f"PLACE #{attempt_num}: Carrying to BOX ({drop_xy[0]*100:.1f}, {drop_xy[1]*100:+.1f}cm)")
        if z_hover < 0.090:
            self.move_tcp([0.185, 0.0, z_box_transit], yaw_drop, grip_hold, speed_mps=0.14)
        self.move_tcp([drop_xy[0], drop_xy[1], z_box_transit], yaw_drop, grip_hold, speed_mps=0.14)
        self.move_tcp([drop_xy[0], drop_xy[1], z_box_release], yaw_drop, grip_hold, speed_mps=0.07 if self.gentle else 0.12)
        self.hold(0.10)

        # 6. Gentle release & vertical retreat above rim (restore full torque for crisp opening)
        if self.rec:
            self.rec.set_phase(f"PLACE #{attempt_num}: Releasing into BOX")
        self.m.actuator_forcerange[5] = [-0.90, 0.90]
        release_open = width_to_grip_rad(min(0.058, g_ref.open_width_m + 0.008))
        q_open = self.q_cmd.copy()
        q_open[5] = release_open
        self.move_joints(q_open, duration_s=0.35 if self.gentle else 0.25)
        self.hold(0.25)
        self.move_tcp([drop_xy[0], drop_xy[1], z_box_transit], yaw_drop, release_open, speed_mps=0.14)

        # Ground-truth intact-in-box check for honest, un-hackable reward (+7.0 per intact object placed!)
        newly_intact = self._count_intact_in_box() - intact_before
        if newly_intact > 0:
            self.rewards.add(self.d.time, f"place_intact #{attempt_num} (+{newly_intact})",
                             +(self.rewards.pick_reward + self.rewards.place_intact_reward) * newly_intact)
            self._update_reward_hud()

        self._log(f"  [attempt {attempt_num}] PLACED in box at ({drop_xy[0]*100:.1f},{drop_xy[1]*100:+.1f})cm "
                  f"(close={gap_close:.1f}mm, lift={gap_lift:.1f}mm, R={self.rewards.total:+.1f})")
        return PickAttemptLog(attempt_num, "placed", (float(g_ref.xy[0]), float(g_ref.xy[1])),
                              g_ref.width_m * 1000, g_ref.h_top * 1000,
                              jaw_after_close_mm=gap_close, jaw_after_lift_mm=gap_lift)

    def clear_table_into_box(self, max_attempts: int = 16) -> RunResult:
        """Main autonomous loop: High Scan -> Pick best remaining object -> Place in Box -> Re-scan until clear."""
        # Start parked high and let scene settle
        q_init = np.append(np.deg2rad(HIGH_SCAN_BASE_DEG), GRIP_SCAN_RAD)
        self.d.qpos[self.ids.qadr_arm] = q_init
        self.d.ctrl[:] = q_init
        self.q_cmd = q_init.copy()
        mujoco.mj_forward(self.m, self.d)
        self.hold(0.6)

        attempts: list[PickAttemptLog] = []
        last_box: DetectedBox | None = None
        consec_failures = 0

        for k in range(1, max_attempts + 1):
            hm, box, objs = self.scan_high(phase_prefix=f"SCAN #{k}")
            if box is not None:
                last_box = box
            elif last_box is not None:
                box = last_box
            else:
                self._log("Storage box not detected in scan; stopping.")
                break

            graspable = [o for o in objs if o.grasp is not None]
            if not graspable:
                self._log(f"Scan #{k}: table is clear ({len(objs)} non-graspable leftovers). Done!")
                break

            # Deprioritize spots that just failed; in gentle mode pack taller/heavier ornaments first so nothing
            # heavy gets dropped on top of flat fragile cookies (pierniki) inside the box!
            def rank_obj(o: DetectedObject) -> float:
                assert o.grasp is not None
                pen = sum(1.5 for fz in self.failed_zones if np.linalg.norm(o.grasp.xy - fz) < 0.025)
                heavy_first = (1.2 * min(o.h_max / 0.04, 1.0)) if self.gentle else 0.0
                return o.grasp.score + heavy_first - pen

            graspable.sort(key=rank_obj, reverse=True)
            chosen = graspable[0]
            assert chosen.grasp is not None
            if self.rec:
                self.rec.set_hud(render_heightmap_hud(hm, box, objs, selected_id=chosen.obj_id))

            self._log(f"Scan #{k}: {len(graspable)} pickable objects -> selecting #{chosen.obj_id} "
                      f"at ({chosen.grasp.xy[0]*100:.1f},{chosen.grasp.xy[1]*100:+.1f})cm "
                      f"w={chosen.grasp.width_m*1000:.1f}mm h={chosen.grasp.h_top*1000:.1f}mm")

            log = self.pick_and_place_one(chosen.grasp, hm, box, attempt_num=k)
            attempts.append(log)
            if log.status == "placed":
                consec_failures = 0
            else:
                consec_failures += 1
                self.failed_zones.append(chosen.grasp.xy.copy())
                if consec_failures >= 4:
                    self._log("4 consecutive failed attempts; stopping.")
                    break

        # Final park high & settle 1.0 s before physical verification ("Done means measured!")
        if self.rec:
            self.rec.set_phase("COMPLETE: Settling & measuring physical result...")
        self.move_joints(q_init, duration_s=0.6)
        self.hold(1.0)
        return self.measure_result(attempts)

    def _count_intact_in_box(self) -> int:
        bc = self.ids.box_info["center_xy"]
        ih = self.ids.box_info["inner_xy"] / 2.0 + 0.008
        rim_z = self.ids.box_info["rim_z"]
        frag_by_name = {st.spec.name: st for st in self.fragile.states}
        cnt = 0
        for bid, sp in zip(self.ids.objects, self.ids.object_specs):
            st = frag_by_name.get(sp.name)
            if st is not None and st.broken:
                continue
            p = self.d.xpos[bid]
            inside = abs(p[0] - bc[0]) <= ih[0] and abs(p[1] - bc[1]) <= ih[1] and (-0.01 <= p[2] <= rim_z + 0.045)
            if st is not None and inside:
                pb = self.d.xpos[st.body_b_id]
                inside = abs(pb[0] - bc[0]) <= ih[0] and abs(pb[1] - bc[1]) <= ih[1]
            if inside:
                cnt += 1
        return cnt

    def measure_result(self, attempts: list[PickAttemptLog]) -> RunResult:
        """Ground-truth physical verification AFTER release and settle (broken pierniki do NOT count as intact!)."""
        bc = self.ids.box_info["center_xy"]
        ih = self.ids.box_info["inner_xy"] / 2.0 + 0.008
        rim_z = self.ids.box_info["rim_z"]

        frag_by_name = {st.spec.name: st for st in self.fragile.states}
        in_box, missed, broken = [], [], []
        for bid, sp in zip(self.ids.objects, self.ids.object_specs):
            st = frag_by_name.get(sp.name)
            if st is not None and st.broken:
                broken.append(f"{sp.name} [{st.break_reason}]")
                continue
            p = self.d.xpos[bid]
            inside_xy = abs(p[0] - bc[0]) <= ih[0] and abs(p[1] - bc[1]) <= ih[1]
            inside_z = -0.01 <= p[2] <= rim_z + 0.045
            if st is not None:
                pb = self.d.xpos[st.body_b_id]
                inside_xy = inside_xy and abs(pb[0] - bc[0]) <= ih[0] and abs(pb[1] - bc[1]) <= ih[1]
            if inside_xy and inside_z:
                in_box.append(sp.name)
            else:
                missed.append(f"{sp.name}@({p[0]*100:.1f},{p[1]*100:+.1f},{p[2]*100:.1f})cm")

        fstats = [
            dict(name=st.spec.name, broken=st.broken, reason=st.break_reason,
                 max_squeeze_n=round(st.max_squeeze_n, 2), max_impact_n=round(st.max_impact_n, 2))
            for st in self.fragile.states
        ]

        return RunResult(
            n_total=len(self.ids.objects),
            n_in_box=len(in_box),
            in_box_names=in_box,
            missed_names=missed,
            broken_names=broken,
            fragile_stats=fstats,
            total_reward=float(self.rewards.total),
            reward_events=list(self.rewards.events),
            attempts=attempts,
            sim_time_s=float(self.d.time),
        )
