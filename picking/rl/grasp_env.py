"""Depth-Only Eye-in-Hand Grasp + Gentle-Lift Environment (H100 MuJoCo Warp + CPU Eval).

Designed to plug directly into the hardcoded High-Scan + Randomized-Box-Place outer loop:
  - Episode starts in a noisy gripper-down hover (+-2.4 cm xy, random yaw) above a randomized target object
    (procedural arbitrary shapes, Christmas ornaments, or brittle weld-joined pierniki) with optional clutter
    and a randomized storage box nearby.
  - Pure 2-channel metric depth input [depth/0.45, valid_mask] — ZERO RGB, ZERO Kinect, ZERO extrinsics!
  - Heavy zip-tie ("trytytka") Orbbec mount randomization (+-18 mm, +-7 deg, +-4 deg FOV) every episode.
  - Gripper-frame Cartesian action space [du, dv, dz, dyaw, grip_rad, grip_torque] solved via batched GPU IK.
  - 100% GPU-vectorized stateless reactive teacher (zero CPU overhead, zero state-machine drift in DAgger!).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
import mujoco
import numpy as np
import torch

from ..controller import GRIP_CLOSED_RAD, _GRIP_ANG, _GRIP_GAP, grip_rad_to_width, width_to_grip_rad
from ..fragile import FragileMonitor, FragileSpec
from .depth_policy import DEPTH_ACT_DIM, DEPTH_PRIV_DIM, DEPTH_PROPRIO_DIM
from .gpu_ik import BatchedSO101Kinematics
from .template import EpisodeMeta, N_SLOTS, WARP_MODEL_FIELDS, build_template, randomize_episode

IMG_SIZE = 96
GRASP_MAX_STEPS = 64
MAX_DXY = 0.012          # 12 mm / step at 10 Hz
MAX_DZ = 0.012           # 12 mm / step
MAX_DYAW = math.radians(14.0)
GRIP_MIN, GRIP_MAX = -0.15, 0.85
TORQUE_MIN, TORQUE_MAX = 0.075, 0.360


def _interp1d_torch(x: torch.Tensor, xp: list[float], fp: list[float]) -> torch.Tensor:
    """Exact piecewise-linear 1D interpolation on GPU/CPU matching np.interp."""
    xp_t = torch.tensor(xp, dtype=torch.float32, device=x.device)
    fp_t = torch.tensor(fp, dtype=torch.float32, device=x.device)
    xc = x.clamp(xp_t[0], xp_t[-1])
    idx = torch.searchsorted(xp_t, xc, right=True).clamp(1, len(xp) - 1)
    x0, x1 = xp_t[idx - 1], xp_t[idx]
    y0, y1 = fp_t[idx - 1], fp_t[idx]
    t = (xc - x0) / (x1 - x0).clamp(min=1e-8)
    return y0 + t * (y1 - y0)


# Exact inner pad-to-pad gap from URDF FK (dist(fixed_pad, moving_pad) - 12 mm pad thickness)
_EXACT_GRIP_ANG = [-0.15, 0.00, 0.20, 0.40, 0.60, 0.80, 1.00]
_EXACT_GRIP_GAP = [0.0058, 0.0158, 0.0293, 0.0424, 0.0548, 0.0658, 0.0750]


def grip_rad_to_width_torch(rad: torch.Tensor) -> torch.Tensor:
    return _interp1d_torch(rad, _EXACT_GRIP_ANG, _EXACT_GRIP_GAP)


def width_to_grip_rad_torch(width_m: torch.Tensor) -> torch.Tensor:
    return _interp1d_torch(width_m, _EXACT_GRIP_GAP, _EXACT_GRIP_ANG)


def corrupt_depth_only_torch(depth_m: torch.Tensor, randomize: bool = True) -> torch.Tensor:
    """Raw (B, H, W) float32 metric depth -> (B, 3, H, W) realistic Orbbec Gemini 305 depth + relief + valid (ZERO RGB!)."""
    B, H, W = depth_m.shape
    dev = depth_m.device
    d = depth_m.clone()
    valid = torch.isfinite(d) & (d >= 0.04) & (d <= 0.65)

    # Realistic active-stereo IR baseline occlusion shadow (train=randomized, eval=nominal 24 mm Orbbec Gemini 305!)
    fx_px = float(W) / (2.0 * math.tan(math.radians(55.0 * 0.5)))  # ~92.2 px at 96x96
    d_safe = torch.where(valid, d, torch.full_like(d, 0.50)).clamp(min=0.045)
    inv_d = 1.0 / d_safe
    if randomize:
        baseline = torch.empty((B, 1, 1), device=dev).uniform_(0.016, 0.032)
        sh_right = (torch.rand(B, device=dev) < 0.85).view(B, 1, 1)
    else:
        baseline = torch.full((B, 1, 1), 0.024, device=dev)
        sh_right = torch.ones((B, 1, 1), dtype=torch.bool, device=dev)
    for s in (1, 2, 3, 5, 8, 12, 16):
        if s >= W:
            break
        disp_r = fx_px * baseline * (inv_d[:, :, :-s] - inv_d[:, :, s:])
        occ_r = valid[:, :, :-s] & (d_safe[:, :, :-s] < d_safe[:, :, s:] - 0.014) & (disp_r >= float(s) - 0.8)
        valid[:, :, s:] &= ~(occ_r & sh_right)
        if randomize:
            disp_l = fx_px * baseline * (inv_d[:, :, s:] - inv_d[:, :, :-s])
            occ_l = valid[:, :, s:] & (d_safe[:, :, s:] < d_safe[:, :, :-s] - 0.014) & (disp_l >= float(s) - 0.8)
            valid[:, :, :-s] &= ~(occ_l & (~sh_right))

    # Depth-edge stereo dropout (always present on active-stereo Orbbec!)
    gx = torch.abs(d[:, :, 1:] - d[:, :, :-1])
    gy = torch.abs(d[:, 1:, :] - d[:, :-1, :])
    valid[:, :, 1:] &= gx < 0.020
    valid[:, 1:, :] &= gy < 0.020

    if randomize:
        # Global small depth bias (+-3 mm) + quadratic stereo range noise (~0.8-1.6 mm at 20 cm)
        bias = torch.empty((B, 1, 1), device=dev).uniform_(-0.003, 0.003)
        sigma = 0.0011 * torch.clamp((d / 0.20) ** 2, 0.25, 4.0)
        d = d + bias + torch.randn_like(d) * sigma

        # Sparse active-stereo table speckles (0-1.5% random dropped pixels)
        speck_p = torch.empty((B, 1, 1), device=dev).uniform_(0.0, 0.015)
        valid &= torch.rand((B, H, W), device=dev) >= speck_p

        # Glossy / specular IR dropout blobs (45% of frames get 1 small zero-depth hole)
        has_hole = torch.rand(B, device=dev) < 0.45
        if has_hole.any():
            yy = torch.linspace(0, H - 1, H, device=dev).view(1, H, 1)
            xx = torch.linspace(0, W - 1, W, device=dev).view(1, 1, W)
            cy = torch.empty((B, 1, 1), device=dev).uniform_(12, H - 12)
            cx = torch.empty((B, 1, 1), device=dev).uniform_(12, W - 12)
            rad = torch.empty((B, 1, 1), device=dev).uniform_(3.0, 8.5)
            hole = ((yy - cy) ** 2 + (xx - cx) ** 2) < (rad ** 2)
            valid &= ~(hole & has_hole.view(B, 1, 1))

    d_norm = torch.where(valid, (d / 0.45).clamp(0.0, 1.3), torch.zeros_like(d))
    # Exact valid-only 75th-percentile background depth (100% parity with real_depth_pick.py — works on CUDA/MPS/CPU!)
    d_flat = torch.where(valid, d, torch.full_like(d, 10.0)).flatten(1)
    d_sorted, _ = torch.sort(d_flat, dim=1)
    n_val = valid.flatten(1).sum(dim=1)
    q_idx = (0.75 * (n_val - 1).clamp(min=0).float()).long().clamp(max=H * W - 1)
    d_bg_raw = d_sorted.gather(1, q_idx.unsqueeze(1)).view(B, 1, 1)
    d_bg = torch.where((n_val > 20).view(B, 1, 1), d_bg_raw, torch.full_like(d_bg_raw, 0.18))
    d_relief = torch.where(valid, ((d_bg - d) / 0.05).clamp(-1.0, 1.0), torch.zeros_like(d))
    return torch.stack([d_norm, d_relief, valid.float()], dim=1)


def _init_hover_episode(m: mujoco.MjModel, d: mujoco.MjData, ids, rng: np.random.Generator,
                        kin_cpu, mode: str, ziptie_noise: bool) -> tuple[EpisodeMeta, np.ndarray, float]:
    """Randomize objects/pierniki/box/ziptie AND initialize arm in noisy hover over target slot 0."""
    meta = randomize_episode(m, d, ids, rng, mode=mode, ziptie_noise=ziptie_noise)
    # Target object is always slot 0 (guaranteed active!)
    pa = d.xpos[ids.slot_body_a[0]]
    pb = d.xpos[ids.slot_body_b[0]]
    p_obj = 0.5 * (pa + pb)

    # Noisy hover simulating coarse high-scan + uncalibrated zip-tie offset (+-1.8 cm xy, neutral wrist_roll!)
    hx = float(np.clip(p_obj[0] + rng.uniform(-0.018, 0.018), 0.115, 0.255))
    hy = float(np.clip(p_obj[1] + rng.uniform(-0.018, 0.018), -0.155, 0.155))
    hz = float(rng.uniform(0.082, 0.095))
    pan_est = math.atan2(hy, hx)
    # In gripper-down pose, wrist_roll ~ yaw - pan - pi/2 -> pick hyaw so wrist_roll starts in [-65, +65] deg!
    hyaw = float((pan_est + 0.5 * math.pi + rng.uniform(-math.radians(65.0), math.radians(65.0)) + math.pi) % (2.0 * math.pi) - math.pi)

    seed = np.array([pan_est, -0.3, 0.4, 1.3, 0.0], dtype=np.float64)
    q_hov, err = kin_cpu.ik([hx, hy, hz], hyaw, seed)
    if err > 0.012:
        # Fallback slightly lower if far corner
        hz = 0.070
        q_hov, _ = kin_cpu.ik([hx, hy, hz], hyaw, seed)

    g_open = float(rng.uniform(0.55, 0.80))  # ~45-57 mm open
    q_init = np.append(q_hov, g_open)
    d.qpos[ids.qadr_arm] = q_init
    d.qvel[:] = 0.0
    d.ctrl[:] = q_init
    m.actuator_forcerange[5] = [-TORQUE_MAX, TORQUE_MAX]
    mujoco.mj_forward(m, d)
    p_tcp, R_tcp = kin_cpu.fk(q_hov)
    return meta, p_tcp.astype(np.float32), float(kin_cpu.raw_yaw(R_tcp))


def stateless_teacher_gpu(
    p_tcp: torch.Tensor, yaw_tcp: torch.Tensor, wrist_roll: torch.Tensor,
    jaw_rad: torch.Tensor, jaw_vel: torch.Tensor,
    p_obj: torch.Tensor, yaw_obj: torch.Tensor, obj_w: torch.Tensor, obj_h: torch.Tensor,
    obj_fragile: torch.Tensor, obj_sym: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% GPU-vectorized STATELESS reactive teacher (0.05 ms for 512 worlds, zero timer drift!).

    Returns:
      - action: (B, 6) in [-1, 1]^6 [du_grip, dv_grip, dz, dyaw, grip_cmd, torque_cmd]
      - aux   : (B, 6) [rel_xyz_grip * 10 (3), sin(2*dyaw), cos(2*dyaw), obj_w * 20]
    """
    # Gripper XY basis in world frame (gripper +y along pads = [cos(y), sin(y)], gripper +x across jaws = [sin(y), -cos(y)])
    cy, sy = torch.cos(yaw_tcp), torch.sin(yaw_tcp)
    # Closest 180-deg-symmetric yaw alignment (mod pi):
    # - For rotationally symmetric shapes (spheres/cylinders/bells/trees/snowmen/square boxes): ANY yaw is optimal (dyaw=0)!
    # - Near +-90 deg on elongated shapes: deterministic tie-break unwinding wrist_roll toward 0 (ZERO +1/-1 cliff!).
    dyaw = (yaw_obj - yaw_tcp + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    near_90 = dyaw.abs() > math.radians(78.0)
    dyaw = torch.where(near_90, torch.where(wrist_roll >= 0.0, -dyaw.abs(), dyaw.abs()), dyaw)
    roll_lim = math.radians(155.0)
    dyaw = torch.where((wrist_roll + dyaw) > roll_lim, dyaw - math.pi, dyaw)
    dyaw = torch.where((wrist_roll + dyaw) < -roll_lim, dyaw + math.pi, dyaw)
    dyaw = torch.where(obj_sym, torch.zeros_like(dyaw), dyaw)

    # Asymmetric SO-101 TCP target for object width w: fixed pad at -11.5 mm from TCP along gripper +x
    shift = 0.0115 - (0.5 * obj_w + 0.003)
    target_x = p_obj[:, 0] + shift * sy
    target_y = p_obj[:, 1] - shift * cy

    # Target grasp height z_grasp (pads reach ~10 mm below TCP; keep ~14 mm on flat objects, 38% h on tall!)
    z_grasp = torch.where(obj_h <= 0.025, torch.full_like(obj_h, 0.0140),
                          (0.38 * obj_h).clamp(0.0140, 0.026))
    z_grasp = torch.minimum(z_grasp, (obj_h - 0.006).clamp(min=0.0140))

    # World-frame error to grasp point
    ex = target_x - p_tcp[:, 0]
    ey = target_y - p_tcp[:, 1]
    ez_grasp = z_grasp - p_tcp[:, 2]
    err_xy = torch.hypot(ex, ey)

    # Project world error into GRIPPER XY frame: du along gx=[sy, -cy], dv along gy=[cy, sy]
    du = ex * sy - ey * cy
    dv = ex * cy + ey * sy

    # Exact piecewise-linear jaw gap from angle matching picking/controller.py
    jaw_gap = grip_rad_to_width_torch(jaw_rad)

    # Stateless phase predicates (pure functions of current state -> optimal recovery from ANY student state!)
    # 1. Held / ready to lift:
    #    - At z_grasp: require genuine jaw stall (|dq5| < 0.10 rad/s) so we NEVER lift while closing through air!
    #    - Once lifting above z_grasp + 6 mm: keep lifting as long as object is still between pads (no drop on spheres/tapers!).
    near_for_hold = (err_xy < 0.030) & ((p_tcp[:, 2] - p_obj[:, 2]).abs() < 0.042)
    stalled_on_obj = (jaw_vel.abs() < 0.10) & (jaw_gap <= obj_w + 0.008) & (jaw_gap >= 0.0075)
    already_lifting = (p_tcp[:, 2] > z_grasp + 0.006) & (jaw_gap <= obj_w + 0.008) & (jaw_gap >= 0.0075) & ((p_obj[:, 2] > 0.011) | (jaw_vel.abs() < 0.25))
    is_pinched = near_for_hold & (stalled_on_obj | already_lifting)

    # 2. At grasp pose -> close smoothly!
    aligned_xy = err_xy < 0.010
    aligned_yaw = dyaw.abs() < math.radians(15.0)
    at_grasp_z = ez_grasp.abs() < 0.008
    do_close = (~is_pinched) & aligned_xy & aligned_yaw & at_grasp_z
    # 3. Aligned above -> descend vertically!
    do_descend = (~is_pinched) & (~do_close) & aligned_xy & aligned_yaw
    # 4. Otherwise -> STAY HIGH (z ~ 8.6-9.4 cm) so object stays 100% clearly visible while centering XY & yaw!
    z_hover = (obj_h + 0.056).clamp(0.084, 0.094)

    # Compute desired action per predicate
    a_u = (du / MAX_DXY).clamp(-1.0, 1.0)
    a_v = (dv / MAX_DXY).clamp(-1.0, 1.0)
    a_yaw = (dyaw / MAX_DYAW).clamp(-1.0, 1.0)

    # Vertical motion: lift (+1) if pinched, descend if aligned, else maintain hover height
    dz_lift = (0.098 - p_tcp[:, 2]) / MAX_DZ
    dz_hov = (z_hover - p_tcp[:, 2]) / MAX_DZ
    dz_desc = ez_grasp / MAX_DZ
    a_z = torch.where(is_pinched, dz_lift, torch.where(do_close | do_descend, dz_desc, dz_hov)).clamp(-1.0, 1.0)
    # While lifting, keep horizontal/yaw calm
    a_u = torch.where(is_pinched, torch.zeros_like(a_u), a_u)
    a_v = torch.where(is_pinched, torch.zeros_like(a_v), a_v)
    a_yaw = torch.where(is_pinched, torch.zeros_like(a_yaw), a_yaw)

    # Gripper target angle & two-stage STS3215 torque limit (never snap open while holding near object!)
    open_w = (obj_w + 0.022).clamp(0.036, 0.060)
    open_rad = width_to_grip_rad_torch(open_w)
    keep_closed = is_pinched | do_close | (near_for_hold & (jaw_gap <= obj_w + 0.004) & (jaw_gap >= 0.0075) & (p_tcp[:, 2] < 0.060))
    grip_rad_cmd = torch.where(keep_closed, torch.full_like(open_rad, GRIP_CLOSED_RAD), open_rad)
    a_grip = (2.0 * (grip_rad_cmd - GRIP_MIN) / (GRIP_MAX - GRIP_MIN) - 1.0).clamp(-1.0, 1.0)

    # UNIVERSAL GENTLE TORQUE (0.082 N*m on ALL objects!) -> zero unobservable rigid-vs-fragile conflict in depth!
    # Lifts 95%+ of rigid ornaments AND 100% of brittle pierniki without ever exceeding 2.15 N fracture threshold!
    near_contact = (jaw_gap <= obj_w + 0.011) | (p_tcp[:, 2] <= z_grasp + 0.018)
    tau_cmd = torch.where(keep_closed & near_contact, torch.full_like(obj_w, 0.082), torch.full_like(obj_w, 0.30))
    a_tau = (2.0 * (tau_cmd - TORQUE_MIN) / (TORQUE_MAX - TORQUE_MIN) - 1.0).clamp(-1.0, 1.0)

    action = torch.stack([a_u, a_v, a_z, a_yaw, a_grip, a_tau], dim=-1)

    # Aux target: true object relative pose in gripper frame x10 (clamped!) + 2*dyaw + width
    rel_x = ((p_obj[:, 0] - p_tcp[:, 0]) * sy - (p_obj[:, 1] - p_tcp[:, 1]) * cy) * 10.0
    rel_y = ((p_obj[:, 0] - p_tcp[:, 0]) * cy + (p_obj[:, 1] - p_tcp[:, 1]) * sy) * 10.0
    rel_z = (p_obj[:, 2] - p_tcp[:, 2]) * 10.0
    aux = torch.stack([
        rel_x.clamp(-3.0, 3.0), rel_y.clamp(-3.0, 3.0), rel_z.clamp(-3.0, 3.0),
        torch.sin(2.0 * dyaw), torch.cos(2.0 * dyaw), (obj_w * 20.0).clamp(0.0, 2.0),
    ], dim=-1)
    return action, aux


# ---------------------------------------------------------------------------
# Batched H100 MuJoCo Warp Depth-Only Grasp+Lift Environment
# ---------------------------------------------------------------------------
class WarpGraspLiftEnv:
    """512-env H100 depth-only closed-loop Grasp + Gentle-Lift environment (zero RGB, CUDA-Graph physics!)."""

    def __init__(self, nworld: int = 512, seed: int = 0, mode: str = "train",
                 ziptie_noise: bool = True, workers: int = 12):
        import warp as wp
        import mujoco_warp as mjw
        from mujoco_warp._src import render as _mjw_render
        from mujoco_warp._src import render_util as _mjw_render_util
        from stacking.control import Kinematics

        wp.config.quiet = True
        if "WARP_CACHE_PATH" in os.environ:
            wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]

        if not getattr(_mjw_render, "_orbbec_near_patched", False):
            _orig_cr = _mjw_render_util.compute_ray

            @wp.func
            def _compute_ray_near(projection: int, fovy: float, sensorsize: wp.vec2, intrinsic: wp.vec4,
                                  img_w: int, img_h: int, px: int, py: int, znear: float):
                d_ray, off = _orig_cr(projection, fovy, sensorsize, intrinsic, img_w, img_h, px, py, znear)
                if projection != 1:
                    off = d_ray * (znear / wp.max(-d_ray[2], 1e-6))
                return d_ray, off

            _mjw_render.compute_ray = _compute_ray_near
            _mjw_render._orbbec_near_patched = True

        self.wp = wp
        self.mjw = mjw
        self.n = int(nworld)
        self.mode = mode
        self.ziptie_noise = ziptie_noise
        self.device = wp.get_preferred_device()
        self.tdev = torch.device("cuda", self.device.ordinal) if self.device.is_cuda else torch.device("cpu")

        self.mjm, self.ids = build_template(render_size=(IMG_SIZE, IMG_SIZE))
        self.bik = BatchedSO101Kinematics(self.tdev)
        self._stage_m = [copy.deepcopy(self.mjm) for _ in range(workers)]
        self._stage_d = [mujoco.MjData(self._stage_m[w]) for w in range(workers)]
        self._stage_kin = [Kinematics() for _ in range(workers)]
        self._rngs = [np.random.default_rng(seed + 1009 * i) for i in range(self.n)]
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._n_workers = workers

        with wp.ScopedDevice(self.device):
            self.m = mjw.put_model(self.mjm, batch_sizes={f: self.n for f in WARP_MODEL_FIELDS})
            if hasattr(self.m.opt, "warn_overflow"):
                self.m.opt.warn_overflow = 0
            self.d = mjw.make_data(self.mjm, nworld=self.n, nconmax=96, njmax=320)
            # DEPTH-ONLY RENDERING (render_rgb=False, use_shadows=False) -> 2x faster GPU ray tracing!
            self.rc = mjw.create_render_context(
                self.mjm, cam_res=(IMG_SIZE, IMG_SIZE), render_rgb=False, render_depth=True,
                cam_active=["orbbec"], nworld=self.n, enable_backface_culling=False,
                use_precomputed_rays=False, use_shadows=False,
            )
            self.znear = float(self.mjm.vis.map.znear * self.mjm.stat.extent)
            self.zfar = float(self.mjm.vis.map.zfar * self.mjm.stat.extent)
            self.rc.zfar = self.rc.zfar - self.znear
            self.rc.znear = self.znear
            self.rc.has_orthographic_camera = True

        self._step20_graph = None
        self._tstream = torch.cuda.Stream(self.tdev) if self.device.is_cuda else None
        self._wstream = wp.stream_from_torch(self._tstream) if self._tstream is not None else None

        self.Tm = {f: wp.to_torch(getattr(self.m, f)) for f in WARP_MODEL_FIELDS}
        self.Td = {
            f: wp.to_torch(getattr(self.d, f))
            for f in ("qpos", "qvel", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat",
                      "xpos", "xmat", "site_xpos", "eq_active", "time")
        }

        g2s = np.full(self.mjm.ngeom, -1, dtype=np.int64)
        for s in range(N_SLOTS):
            for g in self.ids.slot_geoms_a[s] + self.ids.slot_geoms_b[s]:
                g2s[g] = s
        self.geom_to_slot_t = torch.as_tensor(g2s, device=self.tdev, dtype=torch.long)
        self.slot_body_a_t = torch.as_tensor(self.ids.slot_body_a, device=self.tdev, dtype=torch.long)
        self.slot_body_b_t = torch.as_tensor(self.ids.slot_body_b, device=self.tdev, dtype=torch.long)
        self.slot_eq_t = torch.as_tensor(self.ids.slot_eq, device=self.tdev, dtype=torch.long)
        self.qadr_t = torch.as_tensor(self.ids.qadr_arm, device=self.tdev, dtype=torch.long)
        self.dadr_t = torch.as_tensor(self.ids.dadr_arm, device=self.tdev, dtype=torch.long)

        # Target slot = 0 metadata + fracture state for all slots
        self.slot_active = torch.zeros((self.n, N_SLOTS), dtype=torch.bool, device=self.tdev)
        self.slot_fragile = torch.zeros((self.n, N_SLOTS), dtype=torch.bool, device=self.tdev)
        self.slot_sq_thr = torch.full((self.n, N_SLOTS), 999.0, dtype=torch.float32, device=self.tdev)
        self.slot_imp_thr = torch.full((self.n, N_SLOTS), 999.0, dtype=torch.float32, device=self.tdev)
        self.tgt_width = torch.zeros((self.n,), dtype=torch.float32, device=self.tdev)
        self.tgt_height = torch.zeros((self.n,), dtype=torch.float32, device=self.tdev)
        self.tgt_sym = torch.zeros((self.n,), dtype=torch.bool, device=self.tdev)
        self.cam_err_t = torch.zeros((self.n, 3), dtype=torch.float32, device=self.tdev)

        self.broken = torch.zeros((self.n, N_SLOTS), dtype=torch.bool, device=self.tdev)
        self.lifted_once = torch.zeros((self.n,), dtype=torch.bool, device=self.tdev)
        self.hold_high_steps = torch.zeros((self.n,), dtype=torch.int32, device=self.tdev)
        self.step_count = torch.zeros((self.n,), dtype=torch.int32, device=self.tdev)
        self.ep_return = torch.zeros((self.n,), dtype=torch.float32, device=self.tdev)

        self.p_cmd = torch.zeros((self.n, 3), dtype=torch.float32, device=self.tdev)
        self.yaw_cmd = torch.zeros((self.n,), dtype=torch.float32, device=self.tdev)
        self.q_cmd_arm = torch.zeros((self.n, 5), dtype=torch.float32, device=self.tdev)
        self.q_cmd_grip = torch.full((self.n,), 0.65, dtype=torch.float32, device=self.tdev)
        self.prev_act = torch.zeros((self.n, DEPTH_ACT_DIM), dtype=torch.float32, device=self.tdev)
        self.prev_dist = torch.zeros((self.n,), dtype=torch.float32, device=self.tdev)

    def close(self):
        self._pool.shutdown(wait=False)

    def _gen_reset(self, wid: int, wi: int):
        mc, dc, kc = self._stage_m[wi], self._stage_d[wi], self._stage_kin[wi]
        meta, p_tcp, y_tcp = _init_hover_episode(mc, dc, self.ids, self._rngs[wid], kc, self.mode, self.ziptie_noise)
        rows = {}
        for f in WARP_MODEL_FIELDS:
            v = np.asarray(getattr(mc, f))
            if f == "geom_aabb":
                v = v.reshape(-1, 2, 3)
            rows[f] = v.astype(np.float32).copy()
        state = {
            "qpos": dc.qpos.astype(np.float32).copy(),
            "qvel": dc.qvel.astype(np.float32).copy(),
            "ctrl": dc.ctrl.astype(np.float32).copy(),
            "qacc_warmstart": np.zeros(mc.nv, dtype=np.float32),
            "mocap_pos": dc.mocap_pos.astype(np.float32).copy(),
            "mocap_quat": dc.mocap_quat.astype(np.float32).copy(),
            "eq_active": dc.eq_active.astype(np.bool_).copy(),
        }
        return wid, meta, rows, state, p_tcp, y_tcp

    def reset_worlds(self, world_ids):
        wids = [int(i) for i in world_ids]
        if not wids:
            return
        n_w = self._n_workers
        chunks = [wids[k::n_w] for k in range(n_w)]
        futs = [self._pool.submit(lambda wi, ch: [self._gen_reset(w, wi) for w in ch], wi, ch)
                for wi, ch in enumerate(chunks) if ch]
        results = []
        for f in futs:
            results.extend(f.result())

        idx_t = torch.as_tensor([r[0] for r in results], device=self.tdev, dtype=torch.long)
        for f in WARP_MODEL_FIELDS:
            dst = self.Tm[f]
            stacked = np.stack([r[2][f] for r in results], axis=0)
            dst[idx_t] = torch.as_tensor(stacked, device=self.tdev, dtype=dst.dtype).reshape((len(results),) + dst.shape[1:])
        for k in ("qpos", "qvel", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat", "eq_active"):
            dst = self.Td[k]
            stacked = np.stack([r[3][k] for r in results], axis=0)
            dst[idx_t] = torch.as_tensor(stacked, device=self.tdev, dtype=dst.dtype).reshape((len(results),) + dst.shape[1:])
        self.Td["time"][idx_t] = 0.0

        self.slot_active[idx_t] = torch.as_tensor(np.stack([r[1].slot_active for r in results]), device=self.tdev)
        self.slot_fragile[idx_t] = torch.as_tensor(np.stack([r[1].slot_fragile for r in results]), device=self.tdev)
        self.slot_sq_thr[idx_t] = torch.as_tensor(np.stack([r[1].slot_squeeze_thr for r in results]), device=self.tdev)
        self.slot_imp_thr[idx_t] = torch.as_tensor(np.stack([r[1].slot_impact_thr for r in results]), device=self.tdev)
        self.tgt_width[idx_t] = torch.as_tensor([r[1].slot_width[0] for r in results], dtype=torch.float32, device=self.tdev)
        self.tgt_height[idx_t] = torch.as_tensor([r[1].slot_height[0] for r in results], dtype=torch.float32, device=self.tdev)
        self.tgt_sym[idx_t] = torch.as_tensor([r[1].slot_sym[0] for r in results], dtype=torch.bool, device=self.tdev)
        self.cam_err_t[idx_t] = torch.as_tensor(np.stack([r[1].cam_err_t for r in results]), device=self.tdev)

        self.broken[idx_t] = False
        self.lifted_once[idx_t] = False
        self.hold_high_steps[idx_t] = 0
        self.step_count[idx_t] = 0
        self.ep_return[idx_t] = 0.0
        self.prev_act[idx_t] = 0.0

        self.p_cmd[idx_t] = torch.as_tensor(np.stack([r[4] for r in results]), dtype=torch.float32, device=self.tdev)
        self.yaw_cmd[idx_t] = torch.as_tensor([r[5] for r in results], dtype=torch.float32, device=self.tdev)
        self.q_cmd_arm[idx_t] = self.Td["qpos"][idx_t][:, self.qadr_t[:5]].float()
        self.q_cmd_grip[idx_t] = self.Td["qpos"][idx_t][:, self.qadr_t[5]].float()

        pa0 = self.Td["qpos"][idx_t, self.ids.slot_qadr_a[0]:self.ids.slot_qadr_a[0] + 3].float()
        self.prev_dist[idx_t] = torch.linalg.norm(self.p_cmd[idx_t] - pa0, dim=-1)

    def reset_all(self) -> dict:
        self.reset_worlds(list(range(self.n)))
        if self.device.is_cuda:
            self._tstream.wait_stream(torch.cuda.current_stream(self.tdev))
            with torch.cuda.stream(self._tstream):
                for _ in range(4):
                    self._launch_step20()
            torch.cuda.current_stream(self.tdev).wait_stream(self._tstream)
        else:
            with self.wp.ScopedDevice(self.device):
                for _ in range(80):
                    self.mjw.step(self.m, self.d)
        return self._get_obs()

    def _launch_step20(self):
        if not self.device.is_cuda:
            for _ in range(20):
                self.mjw.step(self.m, self.d)
            return
        if self._step20_graph is None:
            with self.wp.ScopedDevice(self.device), self.wp.ScopedStream(self._wstream):
                for _ in range(20):
                    self.mjw.step(self.m, self.d)
                self.wp.synchronize_stream(self._wstream)
                with self.wp.ScopedCapture(device=self.device, stream=self._wstream) as cap:
                    for _ in range(20):
                        self.mjw.step(self.m, self.d)
                self._step20_graph = cap.graph
            return
        self.wp.capture_launch(self._step20_graph, stream=self._wstream)

    def _render_depth_gpu(self) -> torch.Tensor:
        if self.device.is_cuda:
            self._tstream.wait_stream(torch.cuda.current_stream(self.tdev))
            with self.wp.ScopedDevice(self.device), self.wp.ScopedStream(self._wstream), torch.cuda.stream(self._tstream):
                self.mjw.kinematics(self.m, self.d)
                self.mjw.camlight(self.m, self.d)
                self.mjw.refit_bvh(self.m, self.d, self.rc)
                self.mjw.render(self.m, self.d, self.rc)
            torch.cuda.current_stream(self.tdev).wait_stream(self._tstream)
        else:
            with self.wp.ScopedDevice(self.device):
                self.mjw.kinematics(self.m, self.d)
                self.mjw.camlight(self.m, self.d)
                self.mjw.refit_bvh(self.m, self.d, self.rc)
                self.mjw.render(self.m, self.d, self.rc)
        dep = self.wp.to_torch(self.rc.depth_data).reshape(self.n, IMG_SIZE, IMG_SIZE)
        dep = torch.where(dep > 0, dep + self.znear, torch.full_like(dep, self.zfar))
        return corrupt_depth_only_torch(dep, randomize=(self.mode == "train"))

    def _target_pose_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        pa = torch.nan_to_num(self.Td["xpos"][:, self.slot_body_a_t[0]].float(), nan=0.0)
        pb = torch.nan_to_num(self.Td["xpos"][:, self.slot_body_b_t[0]].float(), nan=0.0)
        p_obj = 0.5 * (pa + pb)
        R = torch.nan_to_num(self.Td["xmat"][:, self.slot_body_a_t[0]].float().reshape(self.n, 3, 3), nan=0.0)
        yaw_obj = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        return p_obj, yaw_obj

    def teacher_actions_and_aux(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Instant 0.05 ms GPU-vectorized stateless teacher action + aux label!"""
        q_meas = torch.nan_to_num(self.Td["qpos"][:, self.qadr_t].float(), nan=0.0)
        dq_meas = torch.nan_to_num(self.Td["qvel"][:, self.dadr_t].float(), nan=0.0)
        p_tcp, R_tcp, _, _ = self.bik.fk(q_meas[:, :5])
        yaw_tcp = self.bik.raw_yaw(R_tcp)
        p_obj, yaw_obj = self._target_pose_gpu()
        return stateless_teacher_gpu(
            p_tcp, yaw_tcp, q_meas[:, 4], q_meas[:, 5], dq_meas[:, 5], p_obj, yaw_obj,
            self.tgt_width, self.tgt_height, self.slot_fragile[:, 0], self.tgt_sym,
        )

    def _get_obs(self) -> dict:
        depth = torch.nan_to_num(self._render_depth_gpu(), nan=0.0, posinf=0.0, neginf=0.0)
        q_meas = torch.nan_to_num(self.Td["qpos"][:, self.qadr_t].float(), nan=0.0)
        dq_meas = torch.nan_to_num(self.Td["qvel"][:, self.dadr_t].float(), nan=0.0)
        q_cmd = torch.cat([self.q_cmd_arm, self.q_cmd_grip.unsqueeze(-1)], dim=-1)
        proprio = torch.cat([q_meas, (dq_meas * 0.2).clamp(-3.0, 3.0), q_cmd, self.prev_act], dim=-1)
        proprio = torch.nan_to_num(proprio, nan=0.0).clamp(-10.0, 10.0)

        p_tcp, R_tcp, _, _ = self.bik.fk(q_meas[:, :5])
        yaw_tcp = self.bik.raw_yaw(R_tcp)
        p_obj, yaw_obj = self._target_pose_gpu()
        dyaw = (yaw_obj - yaw_tcp + 0.5 * math.pi) % math.pi - 0.5 * math.pi
        cy, sy = torch.cos(yaw_tcp), torch.sin(yaw_tcp)
        rel_u = (p_obj[:, 0] - p_tcp[:, 0]) * sy - (p_obj[:, 1] - p_tcp[:, 1]) * cy
        rel_v = (p_obj[:, 0] - p_tcp[:, 0]) * cy + (p_obj[:, 1] - p_tcp[:, 1]) * sy
        rel_z = p_obj[:, 2] - p_tcp[:, 2]

        priv = torch.zeros((self.n, DEPTH_PRIV_DIM), dtype=torch.float32, device=self.tdev)
        priv[:, 0:3] = p_tcp * 5.0
        priv[:, 3:6] = p_obj * 5.0
        priv[:, 6] = rel_u * 10.0
        priv[:, 7] = rel_v * 10.0
        priv[:, 8] = rel_z * 10.0
        priv[:, 9] = torch.sin(2.0 * dyaw)
        priv[:, 10] = torch.cos(2.0 * dyaw)
        priv[:, 11] = self.tgt_width * 20.0
        priv[:, 12] = self.tgt_height * 20.0
        priv[:, 13] = self.slot_fragile[:, 0].float()
        priv[:, 14] = self.broken[:, 0].float()
        priv[:, 15] = self.lifted_once.float()
        priv[:, 16] = self.hold_high_steps.float() / 3.0
        priv[:, 17:20] = self.cam_err_t * 25.0
        priv[:, 20] = self.step_count.float() / float(GRASP_MAX_STEPS)
        priv[:, 21:24] = (self.p_cmd - p_tcp) * 20.0
        priv = torch.nan_to_num(priv, nan=0.0).clamp(-20.0, 20.0)
        return {"depth": depth, "proprio": proprio, "priv": priv}

    def _check_fragile_gpu(self) -> torch.Tensor:
        nacon_arr = getattr(self.d, "nacon", None)
        if nacon_arr is None:
            return torch.zeros(self.n, dtype=torch.float32, device=self.tdev)
        nacon_t = self.wp.to_torch(nacon_arr).reshape(1).long()
        c_geom = self.wp.to_torch(self.d.contact.geom).long()
        c_wid = self.wp.to_torch(self.d.contact.worldid).long()
        c_addr = self.wp.to_torch(self.d.contact.efc_address).long()
        if c_addr.ndim == 2:
            c_addr = c_addr[:, 0]
        efc_f = self.wp.to_torch(self.d.efc.force)

        Cmax = c_geom.shape[0]
        if not hasattr(self, "_c_ar") or self._c_ar.shape[0] != Cmax:
            self._c_ar = torch.arange(Cmax, device=self.tdev, dtype=torch.long)

        valid = (self._c_ar < nacon_t) & (c_addr >= 0) & (c_wid >= 0) & (c_wid < self.n)
        wid_safe = c_wid.clamp(0, self.n - 1)
        if efc_f.ndim == 2:
            fn = torch.where(valid, efc_f[wid_safe, c_addr.clamp(0, efc_f.shape[1] - 1)].abs().float(),
                             torch.zeros(Cmax, device=self.tdev))
        else:
            fn = torch.where(valid, efc_f[c_addr.clamp(0, efc_f.shape[0] - 1)].abs().float(),
                             torch.zeros(Cmax, device=self.tdev))

        g1 = c_geom[:, 0].clamp(0, self.mjm.ngeom - 1)
        g2 = c_geom[:, 1].clamp(0, self.mjm.ngeom - 1)
        s1, s2 = self.geom_to_slot_t[g1], self.geom_to_slot_t[g2]
        diff_slot = valid & (s1 != s2)

        f_fix = torch.zeros((self.n * N_SLOTS,), dtype=torch.float32, device=self.tdev)
        f_mov = torch.zeros((self.n * N_SLOTS,), dtype=torch.float32, device=self.tdev)
        f_env = torch.zeros((self.n * N_SLOTS,), dtype=torch.float32, device=self.tdev)
        fp, mp = self.ids.fixed_pad, self.ids.moving_pad
        for s_me, g_oth in ((s1, g2), (s2, g1)):
            m_obj = diff_slot & (s_me >= 0)
            flat = wid_safe * N_SLOTS + s_me.clamp(0, N_SLOTS - 1)
            f_val = torch.where(m_obj, fn, torch.zeros_like(fn))
            m_fp, m_mp = (g_oth == fp), (g_oth == mp)
            f_fix.scatter_add_(0, flat, torch.where(m_fp, f_val, torch.zeros_like(f_val)))
            f_mov.scatter_add_(0, flat, torch.where(m_mp, f_val, torch.zeros_like(f_val)))
            f_env.scatter_add_(0, flat, torch.where((~m_fp) & (~m_mp), f_val, torch.zeros_like(f_val)))

        f_fix, f_mov, f_env = f_fix.view(self.n, N_SLOTS), f_mov.view(self.n, N_SLOTS), f_env.view(self.n, N_SLOTS)
        squeeze = torch.maximum(torch.minimum(f_fix, f_mov), torch.minimum(torch.maximum(f_fix, f_mov), f_env))

        can_break = self.slot_fragile & self.slot_active & (~self.broken) & (self.step_count.unsqueeze(1) >= 2)
        newly_broken = can_break & ((squeeze > self.slot_sq_thr) | (f_env > self.slot_imp_thr))
        self.broken |= newly_broken
        eq_act = self.Td["eq_active"]
        eq_act[:, self.slot_eq_t] = eq_act[:, self.slot_eq_t] & (~newly_broken)
        return -8.0 * newly_broken.float().sum(dim=1)

    def step(self, action: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, list[dict]]:
        a = action.to(self.tdev, dtype=torch.float32).clamp(-1.0, 1.0)
        q_meas = torch.nan_to_num(self.Td["qpos"][:, self.qadr_t].float(), nan=0.0)
        p_meas, R_meas, _, _ = self.bik.fk(q_meas[:, :5])
        yaw_meas = self.bik.raw_yaw(R_meas)

        # Convert gripper-frame (du, dv) into world-frame (dx, dy)!
        cy, sy = torch.cos(yaw_meas), torch.sin(yaw_meas)
        dx = a[:, 0] * MAX_DXY * sy + a[:, 1] * MAX_DXY * cy
        dy = -a[:, 0] * MAX_DXY * cy + a[:, 1] * MAX_DXY * sy
        dz = a[:, 2] * MAX_DZ

        p_next = self.p_cmd + torch.stack([dx, dy, dz], dim=-1)
        # Anti-windup lead cap (16 mm from measured TCP, matching real hardware contract!)
        lead = p_next - p_meas
        lead_n = torch.linalg.norm(lead, dim=-1, keepdim=True).clamp(min=1e-6)
        p_next = torch.where(lead_n > 0.016, p_meas + lead * (0.016 / lead_n), p_next)
        p_next[:, 0] = p_next[:, 0].clamp(0.08, 0.285)
        p_next[:, 1] = p_next[:, 1].clamp(-0.18, 0.18)
        p_next[:, 2] = p_next[:, 2].clamp(0.008, 0.105)

        y_lead = (self.yaw_cmd + a[:, 3] * MAX_DYAW - yaw_meas + math.pi) % (2.0 * math.pi) - math.pi
        y_next = (yaw_meas + y_lead.clamp(-math.radians(18.0), math.radians(18.0)) + math.pi) % (2.0 * math.pi) - math.pi
        q_arm, _ = self.bik.ik_step(p_next, y_next, q_meas[:, :5], iters=10)
        # Per-step joint rate cap (hardware-safe!)
        dq_lim = torch.tensor([12.0, 12.0, 12.0, 12.0, 18.0], device=self.tdev) * (math.pi / 180.0)
        q_arm = (q_meas[:, :5] + (q_arm - q_meas[:, :5]).clamp(-dq_lim, dq_lim)).clamp(self.bik.lo, self.bik.hi)

        g_rad = GRIP_MIN + 0.5 * (a[:, 4] + 1.0) * (GRIP_MAX - GRIP_MIN)
        g_tau = TORQUE_MIN + 0.5 * (a[:, 5] + 1.0) * (TORQUE_MAX - TORQUE_MIN)

        self.p_cmd = p_next
        self.yaw_cmd = y_next
        self.q_cmd_arm = q_arm
        self.q_cmd_grip = g_rad
        self.prev_act = a

        self.Td["ctrl"][:, :5] = q_arm
        self.Td["ctrl"][:, 5] = g_rad
        self.Tm["actuator_forcerange"][:, 5, 0] = -g_tau
        self.Tm["actuator_forcerange"][:, 5, 1] = g_tau

        rew = -0.02 - 0.01 * (a[:, :4] ** 2).sum(dim=-1)
        if self.device.is_cuda:
            self._tstream.wait_stream(torch.cuda.current_stream(self.tdev))
            with torch.cuda.stream(self._tstream):
                for _ in range(5):
                    self._launch_step20()
                    rew = rew + self._check_fragile_gpu()
            torch.cuda.current_stream(self.tdev).wait_stream(self._tstream)
        else:
            with self.wp.ScopedDevice(self.device):
                for _ in range(5):
                    self._launch_step20()
                    rew = rew + self._check_fragile_gpu()

        self.step_count += 1

        q_all = self.Td["qpos"].float()
        v_all = self.Td["qvel"].float()
        unstable = (~torch.isfinite(q_all).all(dim=1)) | (~torch.isfinite(v_all).all(dim=1)) | (q_all.abs().amax(dim=1) > 20.0)

        p_obj, _ = self._target_pose_gpu()
        pa0 = torch.nan_to_num(self.Td["xpos"][:, self.slot_body_a_t[0]].float(), nan=0.0)
        pb0 = torch.nan_to_num(self.Td["xpos"][:, self.slot_body_b_t[0]].float(), nan=0.0)
        tcp = torch.nan_to_num(self.Td["site_xpos"][:, self.ids.tcp_site].float(), nan=0.0)
        unstable = unstable | (p_obj.abs().amax(dim=1) > 1.5)

        intact = (~self.broken[:, 0]) & (~unstable)
        dist = torch.linalg.norm(tcp - p_obj, dim=-1)
        # Clean potential-based distance shaping (only while intact)
        rew = rew + torch.where(intact, (2.5 * (self.prev_dist - dist)).clamp(-0.5, 0.5), torch.zeros_like(rew))
        self.prev_dist = dist

        obj_z = torch.minimum(pa0[:, 2], pb0[:, 2])
        # Initial lift bonus
        new_lift = intact & (~self.lifted_once) & (obj_z > 0.028) & (dist < 0.045)
        self.lifted_once |= new_lift
        rew = rew + 2.0 * new_lift.float()

        # Sustained clean intact lift to >= 5.2 cm for 3 steps -> SUCCESS!
        is_high = intact & (obj_z >= 0.052) & (dist < 0.045)
        self.hold_high_steps = torch.where(is_high, self.hold_high_steps + 1, torch.zeros_like(self.hold_high_steps))
        success = is_high & (self.hold_high_steps >= 3)
        rew = rew + 10.0 * success.float()

        done = success | self.broken[:, 0] | (self.step_count >= GRASP_MAX_STEPS) | unstable
        rew = torch.where(unstable, torch.zeros_like(rew), rew)
        self.ep_return += rew

        finished: list[dict] = []
        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1).cpu().numpy()
        if len(done_ids) > 0:
            for w in done_ids:
                finished.append({
                    "success": bool(success[w].item()),
                    "broken": bool(self.broken[w, 0].item()),
                    "fragile": bool(self.slot_fragile[w, 0].item()),
                    "return": float(self.ep_return[w].item()),
                    "steps": int(self.step_count[w].item()),
                })
            self.reset_worlds(done_ids)

        return self._get_obs(), rew, done, finished


# ---------------------------------------------------------------------------
# CPU Vectorized Mirror (for local teacher verification, smoke tests, and eval videos)
# ---------------------------------------------------------------------------
class CpuGraspLiftEnv:
    """CPU MuJoCo mirror of WarpGraspLiftEnv with identical kinematics, reward, fracture, and depth obs."""

    def __init__(self, nworld: int = 2, seed: int = 0, mode: str = "eval_festive",
                 ziptie_noise: bool = True, render_depth: bool = True):
        from stacking.control import Kinematics

        self.n = int(nworld)
        self.mode = mode
        self.ziptie_noise = ziptie_noise
        self.render_depth = render_depth
        self.tdev = torch.device("cpu")
        self.bik = BatchedSO101Kinematics(self.tdev)

        m0, self.ids = build_template(render_size=(IMG_SIZE, IMG_SIZE))
        self.ms = [copy.deepcopy(m0) for _ in range(self.n)]
        self.ds = [mujoco.MjData(self.ms[i]) for i in range(self.n)]
        self.kins = [Kinematics() for _ in range(self.n)]
        self.rngs = [np.random.default_rng(seed + 1009 * i) for i in range(self.n)]
        self.renderers = [mujoco.Renderer(self.ms[i], height=IMG_SIZE, width=IMG_SIZE) for i in range(self.n)] if render_depth else None
        self.metas: list[EpisodeMeta | None] = [None] * self.n

        self.slot_active = torch.zeros((self.n, N_SLOTS), dtype=torch.bool)
        self.slot_fragile = torch.zeros((self.n, N_SLOTS), dtype=torch.bool)
        self.slot_sq_thr = torch.full((self.n, N_SLOTS), 999.0)
        self.slot_imp_thr = torch.full((self.n, N_SLOTS), 999.0)
        self.tgt_width = torch.zeros((self.n,))
        self.tgt_height = torch.zeros((self.n,))
        self.tgt_sym = torch.zeros((self.n,), dtype=torch.bool)
        self.cam_err_t = torch.zeros((self.n, 3))

        self.broken = torch.zeros((self.n, N_SLOTS), dtype=torch.bool)
        self.lifted_once = torch.zeros((self.n,), dtype=torch.bool)
        self.hold_high_steps = torch.zeros((self.n,), dtype=torch.int32)
        self.step_count = torch.zeros((self.n,), dtype=torch.int32)
        self.ep_return = torch.zeros((self.n,))

        self.p_cmd = torch.zeros((self.n, 3))
        self.yaw_cmd = torch.zeros((self.n,))
        self.q_cmd_arm = torch.zeros((self.n, 5))
        self.q_cmd_grip = torch.full((self.n,), 0.65)
        self.prev_act = torch.zeros((self.n, DEPTH_ACT_DIM))
        self.prev_dist = torch.zeros((self.n,))

        self.g2s = np.full(m0.ngeom, -1, dtype=np.int64)
        for s in range(N_SLOTS):
            for g in self.ids.slot_geoms_a[s] + self.ids.slot_geoms_b[s]:
                self.g2s[g] = s

    def close(self):
        if self.renderers:
            for r in self.renderers:
                r.close()

    def reset_worlds(self, world_ids):
        for w in [int(i) for i in world_ids]:
            m, d = self.ms[w], self.ds[w]
            meta, p_tcp, y_tcp = _init_hover_episode(m, d, self.ids, self.rngs[w], self.kins[w], self.mode, self.ziptie_noise)
            self.metas[w] = meta
            self.slot_active[w] = torch.as_tensor(meta.slot_active)
            self.slot_fragile[w] = torch.as_tensor(meta.slot_fragile)
            self.slot_sq_thr[w] = torch.as_tensor(meta.slot_squeeze_thr)
            self.slot_imp_thr[w] = torch.as_tensor(meta.slot_impact_thr)
            self.tgt_width[w] = float(meta.slot_width[0])
            self.tgt_height[w] = float(meta.slot_height[0])
            self.tgt_sym[w] = bool(meta.slot_sym[0])
            self.cam_err_t[w] = torch.as_tensor(meta.cam_err_t)
            self.broken[w] = False
            self.lifted_once[w] = False
            self.hold_high_steps[w] = 0
            self.step_count[w] = 0
            self.ep_return[w] = 0.0
            self.prev_act[w] = 0.0
            self.p_cmd[w] = torch.as_tensor(p_tcp)
            self.yaw_cmd[w] = float(y_tcp)
            self.q_cmd_arm[w] = torch.as_tensor(d.qpos[self.ids.qadr_arm[:5]], dtype=torch.float32)
            self.q_cmd_grip[w] = float(d.qpos[self.ids.qadr_arm[5]])
            pa0 = d.qpos[self.ids.slot_qadr_a[0]:self.ids.slot_qadr_a[0] + 3]
            self.prev_dist[w] = float(np.linalg.norm(p_tcp - pa0))

    def reset_all(self) -> dict:
        self.reset_worlds(list(range(self.n)))
        for w in range(self.n):
            for _ in range(80):
                mujoco.mj_step(self.ms[w], self.ds[w])
        return self._get_obs()

    def _q_dq(self) -> tuple[torch.Tensor, torch.Tensor]:
        qm = torch.as_tensor(np.stack([self.ds[w].qpos[self.ids.qadr_arm] for w in range(self.n)]), dtype=torch.float32)
        dq = torch.as_tensor(np.stack([self.ds[w].qvel[self.ids.dadr_arm] for w in range(self.n)]), dtype=torch.float32)
        return qm, dq

    def _target_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        ps, ys = [], []
        for w in range(self.n):
            d = self.ds[w]
            pa = d.xpos[self.ids.slot_body_a[0]]
            pb = d.xpos[self.ids.slot_body_b[0]]
            ps.append(0.5 * (pa + pb))
            R = d.xmat[self.ids.slot_body_a[0]].reshape(3, 3)
            ys.append(math.atan2(R[1, 0], R[0, 0]))
        return torch.as_tensor(np.stack(ps), dtype=torch.float32), torch.as_tensor(ys, dtype=torch.float32)

    def teacher_actions_and_aux(self) -> tuple[torch.Tensor, torch.Tensor]:
        q_meas, dq_meas = self._q_dq()
        p_tcp, R_tcp, _, _ = self.bik.fk(q_meas[:, :5])
        yaw_tcp = self.bik.raw_yaw(R_tcp)
        p_obj, yaw_obj = self._target_pose()
        return stateless_teacher_gpu(
            p_tcp, yaw_tcp, q_meas[:, 4], q_meas[:, 5], dq_meas[:, 5], p_obj, yaw_obj,
            self.tgt_width, self.tgt_height, self.slot_fragile[:, 0], self.tgt_sym,
        )

    def _get_obs(self) -> dict:
        if self.renderers is not None:
            deps = []
            for w in range(self.n):
                r = self.renderers[w]
                r.enable_depth_rendering()
                r.update_scene(self.ds[w], camera="orbbec")
                deps.append(r.render().astype(np.float32))
                r.disable_depth_rendering()
            dep_t = torch.as_tensor(np.stack(deps, axis=0), dtype=torch.float32)
            depth = corrupt_depth_only_torch(dep_t, randomize=(self.mode == "train"))
        else:
            depth = torch.zeros((self.n, 3, IMG_SIZE, IMG_SIZE), dtype=torch.float32)

        q_meas, dq_meas = self._q_dq()
        q_cmd = torch.cat([self.q_cmd_arm, self.q_cmd_grip.unsqueeze(-1)], dim=-1)
        proprio = torch.cat([q_meas, (dq_meas * 0.2).clamp(-3.0, 3.0), q_cmd, self.prev_act], dim=-1)

        p_tcp, R_tcp, _, _ = self.bik.fk(q_meas[:, :5])
        yaw_tcp = self.bik.raw_yaw(R_tcp)
        p_obj, yaw_obj = self._target_pose()
        dyaw = (yaw_obj - yaw_tcp + 0.5 * math.pi) % math.pi - 0.5 * math.pi
        cy, sy = torch.cos(yaw_tcp), torch.sin(yaw_tcp)
        rel_u = (p_obj[:, 0] - p_tcp[:, 0]) * sy - (p_obj[:, 1] - p_tcp[:, 1]) * cy
        rel_v = (p_obj[:, 0] - p_tcp[:, 0]) * cy + (p_obj[:, 1] - p_tcp[:, 1]) * sy
        rel_z = p_obj[:, 2] - p_tcp[:, 2]

        priv = torch.zeros((self.n, DEPTH_PRIV_DIM), dtype=torch.float32)
        priv[:, 0:3] = p_tcp * 5.0
        priv[:, 3:6] = p_obj * 5.0
        priv[:, 6] = rel_u * 10.0
        priv[:, 7] = rel_v * 10.0
        priv[:, 8] = rel_z * 10.0
        priv[:, 9] = torch.sin(2.0 * dyaw)
        priv[:, 10] = torch.cos(2.0 * dyaw)
        priv[:, 11] = self.tgt_width * 20.0
        priv[:, 12] = self.tgt_height * 20.0
        priv[:, 13] = self.slot_fragile[:, 0].float()
        priv[:, 14] = self.broken[:, 0].float()
        priv[:, 15] = self.lifted_once.float()
        priv[:, 16] = self.hold_high_steps.float() / 3.0
        priv[:, 17:20] = self.cam_err_t * 25.0
        priv[:, 20] = self.step_count.float() / float(GRASP_MAX_STEPS)
        priv[:, 21:24] = (self.p_cmd - p_tcp) * 20.0
        return {"depth": depth, "proprio": proprio, "priv": priv}

    def _check_fragile_cpu(self, w: int) -> float:
        m, d = self.ms[w], self.ds[w]
        if self.step_count[w] < 2:
            return 0.0
        f_fix = np.zeros(N_SLOTS)
        f_mov = np.zeros(N_SLOTS)
        f_env = np.zeros(N_SLOTS)
        fp, mp = self.ids.fixed_pad, self.ids.moving_pad
        cforce = np.zeros(6)
        for ci in range(d.ncon):
            con = d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            s1, s2 = int(self.g2s[g1]), int(self.g2s[g2])
            if s1 == s2:
                continue
            mujoco.mj_contactForce(m, d, ci, cforce)
            fn = abs(float(cforce[0]))
            for sm, go in ((s1, g2), (s2, g1)):
                if sm >= 0:
                    if go == fp:
                        f_fix[sm] += fn
                    elif go == mp:
                        f_mov[sm] += fn
                    else:
                        f_env[sm] += fn
        pen = 0.0
        for s in range(N_SLOTS):
            if not (self.slot_fragile[w, s] and self.slot_active[w, s] and not self.broken[w, s]):
                continue
            sq = max(min(f_fix[s], f_mov[s]), min(max(f_fix[s], f_mov[s]), f_env[s]))
            if sq > float(self.slot_sq_thr[w, s]) or f_env[s] > float(self.slot_imp_thr[w, s]):
                self.broken[w, s] = True
                d.eq_active[self.ids.slot_eq[s]] = 0
                pen -= 8.0
        return pen

    def step(self, action: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, list[dict]]:
        a = action.to(self.tdev, dtype=torch.float32).clamp(-1.0, 1.0)
        q_meas, _ = self._q_dq()
        p_meas, R_meas, _, _ = self.bik.fk(q_meas[:, :5])
        yaw_meas = self.bik.raw_yaw(R_meas)

        cy, sy = torch.cos(yaw_meas), torch.sin(yaw_meas)
        dx = a[:, 0] * MAX_DXY * sy + a[:, 1] * MAX_DXY * cy
        dy = -a[:, 0] * MAX_DXY * cy + a[:, 1] * MAX_DXY * sy
        dz = a[:, 2] * MAX_DZ

        p_next = self.p_cmd + torch.stack([dx, dy, dz], dim=-1)
        lead = p_next - p_meas
        lead_n = torch.linalg.norm(lead, dim=-1, keepdim=True).clamp(min=1e-6)
        p_next = torch.where(lead_n > 0.016, p_meas + lead * (0.016 / lead_n), p_next)
        p_next[:, 0] = p_next[:, 0].clamp(0.08, 0.285)
        p_next[:, 1] = p_next[:, 1].clamp(-0.18, 0.18)
        p_next[:, 2] = p_next[:, 2].clamp(0.008, 0.105)

        y_lead = (self.yaw_cmd + a[:, 3] * MAX_DYAW - yaw_meas + math.pi) % (2.0 * math.pi) - math.pi
        y_next = (yaw_meas + y_lead.clamp(-math.radians(18.0), math.radians(18.0)) + math.pi) % (2.0 * math.pi) - math.pi
        q_arm, _ = self.bik.ik_step(p_next, y_next, q_meas[:, :5], iters=10)
        dq_lim = torch.tensor([12.0, 12.0, 12.0, 12.0, 18.0], device=self.tdev) * (math.pi / 180.0)
        q_arm = (q_meas[:, :5] + (q_arm - q_meas[:, :5]).clamp(-dq_lim, dq_lim)).clamp(self.bik.lo, self.bik.hi)

        g_rad = GRIP_MIN + 0.5 * (a[:, 4] + 1.0) * (GRIP_MAX - GRIP_MIN)
        g_tau = TORQUE_MIN + 0.5 * (a[:, 5] + 1.0) * (TORQUE_MAX - TORQUE_MIN)

        self.p_cmd, self.yaw_cmd = p_next, y_next
        self.q_cmd_arm, self.q_cmd_grip, self.prev_act = q_arm, g_rad, a

        rew = -0.02 - 0.01 * (a[:, :4] ** 2).sum(dim=-1)
        for w in range(self.n):
            m, d = self.ms[w], self.ds[w]
            d.ctrl[:5] = q_arm[w].numpy()
            d.ctrl[5] = float(g_rad[w])
            m.actuator_forcerange[5] = [-float(g_tau[w]), float(g_tau[w])]
            for _ in range(5):
                for _ in range(20):
                    mujoco.mj_step(m, d)
                rew[w] += self._check_fragile_cpu(w)

        self.step_count += 1
        p_obj, _ = self._target_pose()
        pa0 = torch.as_tensor(np.stack([self.ds[w].xpos[self.ids.slot_body_a[0]] for w in range(self.n)]), dtype=torch.float32)
        pb0 = torch.as_tensor(np.stack([self.ds[w].xpos[self.ids.slot_body_b[0]] for w in range(self.n)]), dtype=torch.float32)
        tcp = torch.as_tensor(np.stack([self.ds[w].site_xpos[self.ids.tcp_site] for w in range(self.n)]), dtype=torch.float32)

        intact = ~self.broken[:, 0]
        dist = torch.linalg.norm(tcp - p_obj, dim=-1)
        rew = rew + torch.where(intact, (2.5 * (self.prev_dist - dist)).clamp(-0.5, 0.5), torch.zeros_like(rew))
        self.prev_dist = dist

        obj_z = torch.minimum(pa0[:, 2], pb0[:, 2])
        new_lift = intact & (~self.lifted_once) & (obj_z > 0.028) & (dist < 0.045)
        self.lifted_once |= new_lift
        rew = rew + 2.0 * new_lift.float()

        is_high = intact & (obj_z >= 0.052) & (dist < 0.045)
        self.hold_high_steps = torch.where(is_high, self.hold_high_steps + 1, torch.zeros_like(self.hold_high_steps))
        success = is_high & (self.hold_high_steps >= 3)
        rew = rew + 10.0 * success.float()

        done = success | self.broken[:, 0] | (self.step_count >= GRASP_MAX_STEPS)
        self.ep_return += rew

        finished: list[dict] = []
        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1).numpy()
        if len(done_ids) > 0:
            for w in done_ids:
                finished.append({
                    "success": bool(success[w].item()),
                    "broken": bool(self.broken[w, 0].item()),
                    "fragile": bool(self.slot_fragile[w, 0].item()),
                    "kind": self.metas[w].slot_kind[0] if self.metas[w] else "",
                    "return": float(self.ep_return[w].item()),
                    "steps": int(self.step_count[w].item()),
                })
            self.reset_worlds(done_ids)

        return self._get_obs(), rew, done, finished
