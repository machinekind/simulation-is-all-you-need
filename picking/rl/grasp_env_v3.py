"""v3 Pure Depth-Only Clutter & Part-Level Grasp+Lift Environments (512-world H100 Warp + CPU mirror).

Upgrades over v2 (`grasp_env.py`):
  - 38 zero-overlap real scanned GSO household meshes + 4 procedural non-convex slots (4-10 cluttered items/env).
  - Part-level (rim, handle, tab, neck) multi-affordance teacher tracking the exact moving local grasp feature.
  - Wider zip-tie camera noise (+-22 mm, +-9 deg, +-4 deg FOV) & hover error (+-3.2 cm XY, +-75 deg yaw).
  - Per-episode STS3215 arm/jaw lag randomization (`arm_alpha`, `grip_alpha`) so policy natively centers before
    descending and seats jaws before lifting.
  - Single 100-substep CUDA Graph per 10 Hz control step for maximum H100 throughput.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from .depth_policy import DEPTH_ACT_DIM, DEPTH_PRIV_DIM
from .gpu_ik import BatchedSO101Kinematics
from .grasp_env import (
    GRIP_CLOSED_RAD,
    GRIP_MAX,
    GRIP_MIN,
    IMG_SIZE,
    MAX_DXY,
    MAX_DYAW,
    MAX_DZ,
    corrupt_depth_only_torch,
    grip_rad_to_width_torch,
    width_to_grip_rad_torch,
)
from .template import WARP_MODEL_FIELDS
from .template_v3 import (
    ClutterEpisodeMeta,
    ClutterTemplateIds,
    build_clutter_template,
    randomize_clutter_episode,
)

GRASP_V3_MAX_STEPS = 72
TORQUE_V3_MIN = 0.090
TORQUE_V3_MAX = 0.550
TORQUE_V3_HOLD = 0.440  # firm stiff-PLA hold for slippery 20-65 g toys, curved bodies & off-CoM rim grasps
DQ_LIM_V3_DEG = (8.0, 8.0, 8.0, 8.0, 14.0)
YAW_LEAD_V3_DEG = 15.0
Z_MIN_V3 = 0.0115
HOLD_STEPS_V3 = 5  # 0.5 s sustained lift (rejects marginal tip-pinches that slip out right after liftoff!)


def _init_clutter_hover_episode(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ids: ClutterTemplateIds,
    rng: np.random.Generator,
    kin_cpu,
    mode: str,
    ziptie_noise: bool,
    min_active: int = 4,
    max_active: int = 10,
) -> tuple[ClutterEpisodeMeta, np.ndarray, float]:
    """Randomize 4-10 cluttered objects + initialize arm in noisy hover over target local grasp feature."""
    meta = randomize_clutter_episode(
        m, d, ids, rng, mode=mode, ziptie_noise=ziptie_noise,
        min_active=min_active, max_active=max_active,
    )
    gw = meta.grasp_p_world0

    # Wider hover noise (+-3.5 cm XY, +-72 deg yaw) covering real High-Scan + uncalibrated zip-tie offset!
    h_err = 0.035 if ziptie_noise else 0.015
    hx = float(np.clip(gw[0] + rng.uniform(-h_err, h_err), 0.120, 0.258))
    hy = float(np.clip(gw[1] + rng.uniform(-h_err, h_err), -0.155, 0.155))
    r_h = math.hypot(hx, hy)
    if r_h < 0.142:
        sc = 0.142 / max(r_h, 1e-6)
        hx, hy = hx * sc, hy * sc
    hz = float(rng.uniform(0.082, 0.096))
    pan_world = math.atan2(hy, hx)
    hyaw = float((pan_world + 0.5 * math.pi + rng.uniform(-math.radians(72.0), math.radians(72.0)) + math.pi) % (2.0 * math.pi) - math.pi)

    # SO-101 shoulder_pan rotates around -Z -> q_pan = -atan2(hy, hx)!
    seed = np.array([-pan_world, -0.3, 0.4, 1.3, 0.0], dtype=np.float64)
    q_hov, err = kin_cpu.ik([hx, hy, hz], hyaw, seed)
    if err > 0.014:
        hz = 0.072
        q_hov, _ = kin_cpu.ik([hx, hy, hz], hyaw, seed)

    g_open = float(rng.uniform(0.58, 0.82))
    q_init = np.append(q_hov, g_open)
    d.qpos[ids.qadr_arm] = q_init
    d.qvel[:] = 0.0
    d.ctrl[:] = q_init
    m.actuator_forcerange[5] = [-TORQUE_V3_MAX, TORQUE_V3_MAX]
    mujoco.mj_forward(m, d)
    p_tcp, R_tcp = kin_cpu.fk(q_hov)
    return meta, p_tcp.astype(np.float32), float(kin_cpu.raw_yaw(R_tcp))


def stateless_part_teacher_gpu(
    p_tcp: torch.Tensor,
    yaw_tcp: torch.Tensor,
    wrist_roll: torch.Tensor,
    jaw_rad: torch.Tensor,
    jaw_vel: torch.Tensor,
    q_cmd_grip: torch.Tensor,
    p_grasp: torch.Tensor,
    yaw_grasp: torch.Tensor,
    grasp_w: torch.Tensor,
    grasp_h: torch.Tensor,
    obj_dz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-vectorized stateless part-level (rim/handle/tab) reactive teacher.

    Returns:
      - action: (B, 6) in [-1, 1]^6 [du_grip, dv_grip, dz, dyaw, grip_cmd, torque_cmd]
      - aux   : (B, 6) [rel_xyz_grip * 10 (3), sin(2*dyaw), cos(2*dyaw), grasp_w * 20]
    """
    cy, sy = torch.cos(yaw_tcp), torch.sin(yaw_tcp)
    dyaw = (yaw_grasp - yaw_tcp + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    near_90 = dyaw.abs() > math.radians(78.0)
    dyaw = torch.where(near_90, torch.where(wrist_roll >= 0.0, -dyaw.abs(), dyaw.abs()), dyaw)
    roll_lim = math.radians(155.0)
    dyaw = torch.where((wrist_roll + dyaw) > roll_lim, dyaw - math.pi, dyaw)
    dyaw = torch.where((wrist_roll + dyaw) < -roll_lim, dyaw + math.pi, dyaw)

    # Asymmetric SO-101 TCP target for local pinch width `grasp_w`
    shift = 0.0115 - (0.5 * grasp_w + 0.003)
    target_x = p_grasp[:, 0] + shift * sy
    target_y = p_grasp[:, 1] - shift * cy
    # Seat low objects slightly deeper (12.0 mm vs 13.5 mm) so upper parallel jaw face engages above tapered tip!
    z_grasp = torch.where(grasp_h <= 0.022, torch.full_like(p_grasp[:, 2], 0.0122), p_grasp[:, 2]).clamp(Z_MIN_V3, 0.042)

    ex = target_x - p_tcp[:, 0]
    ey = target_y - p_tcp[:, 1]
    ez_grasp = z_grasp - p_tcp[:, 2]
    err_xy = torch.hypot(ex, ey)

    du = ex * sy - ey * cy
    dv = ex * cy + ey * sy
    jaw_gap = grip_rad_to_width_torch(jaw_rad)

    # 1. Universal physical jaw-stall detection: gripper commanded closed, physically blocked by object, stopped moving!
    near_for_hold = (err_xy < 0.055) & (p_tcp[:, 2] <= z_grasp + 0.030)
    # Empty-closed = jaw reached the hard -0.15 rad stop with zero object resistance (works even on 3-6 mm thin rims!)
    empty_closed = (q_cmd_grip < 0.02) & (jaw_rad < GRIP_CLOSED_RAD + 0.012) & (jaw_vel.abs() < 0.14)
    jaw_stalled = (q_cmd_grip < 0.05) & ((jaw_rad - q_cmd_grip) > 0.025) & (jaw_vel.abs() < 0.16) & (~empty_closed)
    is_pinched = (jaw_stalled & near_for_hold) | (obj_dz >= 0.010)
    # 2. Tight antipodal alignment required under slippery PLA friction (mu=0.22-0.40) before closing!
    at_grasp = (err_xy < 0.009) & (dyaw.abs() < math.radians(12.0)) & (ez_grasp.abs() < 0.012) & (~empty_closed)
    do_close = at_grasp & (~is_pinched)
    # 3. Aligned horizontally above feature -> descend (strict center-and-align-before-descend!)
    aligned_xy = (err_xy < 0.011) & (dyaw.abs() < math.radians(13.0)) & (~empty_closed)
    need_rehover = ((~aligned_xy) | empty_closed) & (~is_pinched) & (p_tcp[:, 2] < grasp_h + 0.028)

    ez_hover = (torch.clamp(grasp_h + 0.042, min=0.072, max=0.095)) - p_tcp[:, 2]
    des_du = torch.where(is_pinched, torch.zeros_like(du), du)
    des_dv = torch.where(is_pinched, torch.zeros_like(dv), dv)
    des_dz = torch.where(
        is_pinched,
        torch.full_like(ez_grasp, MAX_DZ),
        torch.where(
            do_close,
            ez_grasp.clamp(-0.006, 0.003),
            torch.where(aligned_xy, ez_grasp, torch.where(need_rehover, ez_hover.clamp(min=0.008), ez_hover * 0.4)),
        ),
    )
    des_dyaw = torch.where(is_pinched | do_close, torch.zeros_like(dyaw), dyaw)

    a_u = (des_du / MAX_DXY).clamp(-1.0, 1.0)
    a_v = (des_dv / MAX_DXY).clamp(-1.0, 1.0)
    a_z = (des_dz / MAX_DZ).clamp(-1.0, 1.0)
    a_yaw = (des_dyaw / MAX_DYAW).clamp(-1.0, 1.0)

    open_w = (grasp_w + 0.026).clamp(0.036, 0.068)
    open_rad = width_to_grip_rad_torch(open_w)
    keep_closed = is_pinched | do_close | (near_for_hold & (~empty_closed) & (q_cmd_grip < 0.05) & (p_tcp[:, 2] < 0.065))
    grip_rad_cmd = torch.where(keep_closed, torch.full_like(open_rad, GRIP_CLOSED_RAD), open_rad)
    a_grip = (2.0 * (grip_rad_cmd - GRIP_MIN) / (GRIP_MAX - GRIP_MIN) - 1.0).clamp(-1.0, 1.0)

    tau_cmd = torch.where(keep_closed, torch.full_like(grasp_w, TORQUE_V3_HOLD), torch.full_like(grasp_w, 0.50))
    a_tau = (2.0 * (tau_cmd - TORQUE_V3_MIN) / (TORQUE_V3_MAX - TORQUE_V3_MIN) - 1.0).clamp(-1.0, 1.0)

    action = torch.stack([a_u, a_v, a_z, a_yaw, a_grip, a_tau], dim=-1)

    rel_x = ((p_grasp[:, 0] - p_tcp[:, 0]) * sy - (p_grasp[:, 1] - p_tcp[:, 1]) * cy) * 10.0
    rel_y = ((p_grasp[:, 0] - p_tcp[:, 0]) * cy + (p_grasp[:, 1] - p_tcp[:, 1]) * sy) * 10.0
    rel_z = (p_grasp[:, 2] - p_tcp[:, 2]) * 10.0
    aux = torch.stack([
        rel_x.clamp(-3.0, 3.0), rel_y.clamp(-3.0, 3.0), rel_z.clamp(-3.0, 3.0),
        torch.sin(2.0 * dyaw), torch.cos(2.0 * dyaw), (grasp_w * 20.0).clamp(0.0, 2.0),
    ], dim=-1)
    return action, aux


class WarpGraspLiftEnvV3:
    """512-world H100 MuJoCo Warp Pure-Depth Clutter & Part-Level Grasp+Lift Environment."""

    def __init__(
        self,
        nworld: int = 512,
        seed: int = 0,
        mode: str = "train",
        ziptie_noise: bool = True,
        workers: int = 12,
        min_active: int = 4,
        max_active: int = 10,
    ):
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
        self.min_active = int(min_active)
        self.max_active = int(max_active)
        self.device = wp.get_preferred_device()
        self.tdev = torch.device("cuda", self.device.ordinal) if self.device.is_cuda else torch.device("cpu")

        self.mjm, self.ids = build_clutter_template(render_size=(IMG_SIZE, IMG_SIZE))
        self.n_all_objs = len(self.ids.all_bodies)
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
            self.d = mjw.make_data(self.mjm, nworld=self.n, nconmax=160, njmax=480)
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

        self._step100_graph = None
        self._tstream = torch.cuda.Stream(self.tdev) if self.device.is_cuda else None
        self._wstream = wp.stream_from_torch(self._tstream) if self._tstream is not None else None

        self.Tm = {f: wp.to_torch(getattr(self.m, f)) for f in WARP_MODEL_FIELDS}
        self.Td = {
            f: wp.to_torch(getattr(self.d, f))
            for f in ("qpos", "qvel", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat",
                      "xpos", "xmat", "site_xpos", "time")
        }

        self.qadr_t = torch.as_tensor(self.ids.qadr_arm, device=self.tdev, dtype=torch.long)
        self.dadr_t = torch.as_tensor(self.ids.dadr_arm, device=self.tdev, dtype=torch.long)
        self.all_bodies_t = torch.as_tensor(self.ids.all_bodies, device=self.tdev, dtype=torch.long)
        self._ar = torch.arange(self.n, device=self.tdev, dtype=torch.long)

        self.active_mask = torch.zeros((self.n, self.n_all_objs), dtype=torch.bool, device=self.tdev)
        self.init_obj_z = torch.zeros((self.n, self.n_all_objs), dtype=torch.float32, device=self.tdev)
        self.target_obj_idx = torch.zeros((self.n,), dtype=torch.long, device=self.tdev)
        self.target_body_t = torch.full((self.n,), self.ids.all_bodies[0], dtype=torch.long, device=self.tdev)
        self.grasp_p_loc = torch.zeros((self.n, 3), dtype=torch.float32, device=self.tdev)
        self.grasp_yaw_loc = torch.zeros((self.n,), dtype=torch.float32, device=self.tdev)
        self.grasp_width = torch.full((self.n,), 0.024, dtype=torch.float32, device=self.tdev)
        self.grasp_h_loc = torch.full((self.n,), 0.025, dtype=torch.float32, device=self.tdev)
        self.cam_err_t = torch.zeros((self.n, 3), dtype=torch.float32, device=self.tdev)
        self.arm_alpha = torch.ones((self.n, 1), dtype=torch.float32, device=self.tdev)
        self.grip_alpha = torch.ones((self.n,), dtype=torch.float32, device=self.tdev)

        self.lifted_once = torch.zeros((self.n,), dtype=torch.bool, device=self.tdev)
        self.hold_high_steps = torch.zeros((self.n,), dtype=torch.int32, device=self.tdev)
        self.step_count = torch.zeros((self.n,), dtype=torch.int32, device=self.tdev)
        self.ep_return = torch.zeros((self.n,), dtype=torch.float32, device=self.tdev)

        self.p_cmd = torch.zeros((self.n, 3), dtype=torch.float32, device=self.tdev)
        self.yaw_cmd = torch.zeros((self.n,), dtype=torch.float32, device=self.tdev)
        self.q_cmd_arm = torch.zeros((self.n, 5), dtype=torch.float32, device=self.tdev)
        self.q_cmd_grip = torch.full((self.n,), 0.68, dtype=torch.float32, device=self.tdev)
        self.prev_act = torch.zeros((self.n, DEPTH_ACT_DIM), dtype=torch.float32, device=self.tdev)
        self.prev_dist = torch.zeros((self.n,), dtype=torch.float32, device=self.tdev)

    def close(self):
        self._pool.shutdown(wait=False)

    def _gen_reset(self, wid: int, wi: int):
        mc, dc, kc = self._stage_m[wi], self._stage_d[wi], self._stage_kin[wi]
        meta, p_tcp, y_tcp = _init_clutter_hover_episode(
            mc, dc, self.ids, self._rngs[wid], kc, self.mode, self.ziptie_noise,
            min_active=self.min_active, max_active=self.max_active,
        )
        # Settle this newly reset world on its CPU worker thread (avoids double-stepping the other 511 Warp worlds!)
        for _ in range(60):
            mujoco.mj_step(mc, dc)
        settled_z = np.array([float(dc.xpos[bid, 2]) for bid in self.ids.all_bodies], dtype=np.float32)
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
        }
        act_mask = np.zeros(self.n_all_objs, dtype=np.bool_)
        for oid in meta.active_obj_ids:
            act_mask[oid] = True
        return wid, meta, rows, state, p_tcp, y_tcp, act_mask, settled_z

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
        for k in ("qpos", "qvel", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat"):
            dst = self.Td[k]
            stacked = np.stack([r[3][k] for r in results], axis=0)
            dst[idx_t] = torch.as_tensor(stacked, device=self.tdev, dtype=dst.dtype).reshape((len(results),) + dst.shape[1:])
        self.Td["time"][idx_t] = 0.0

        self.active_mask[idx_t] = torch.as_tensor(np.stack([r[6] for r in results]), device=self.tdev)
        self.target_obj_idx[idx_t] = torch.as_tensor([r[1].target_obj_idx for r in results], dtype=torch.long, device=self.tdev)
        self.target_body_t[idx_t] = torch.as_tensor([r[1].target_body_id for r in results], dtype=torch.long, device=self.tdev)
        self.grasp_p_loc[idx_t] = torch.as_tensor(np.stack([r[1].grasp_p_loc for r in results]), dtype=torch.float32, device=self.tdev)
        self.grasp_yaw_loc[idx_t] = torch.as_tensor([r[1].grasp_yaw_loc for r in results], dtype=torch.float32, device=self.tdev)
        self.grasp_width[idx_t] = torch.as_tensor([r[1].grasp_width for r in results], dtype=torch.float32, device=self.tdev)
        self.grasp_h_loc[idx_t] = torch.as_tensor([r[1].grasp_h_loc for r in results], dtype=torch.float32, device=self.tdev)
        self.cam_err_t[idx_t] = torch.as_tensor(np.stack([r[1].cam_err_t for r in results]), dtype=torch.float32, device=self.tdev)
        self.arm_alpha[idx_t] = torch.as_tensor([[r[1].arm_alpha] for r in results], dtype=torch.float32, device=self.tdev)
        self.grip_alpha[idx_t] = torch.as_tensor([r[1].grip_alpha for r in results], dtype=torch.float32, device=self.tdev)

        self.lifted_once[idx_t] = False
        self.hold_high_steps[idx_t] = 0
        self.step_count[idx_t] = 0
        self.ep_return[idx_t] = 0.0
        self.prev_act[idx_t] = 0.0

        self.p_cmd[idx_t] = torch.as_tensor(np.stack([r[4] for r in results]), dtype=torch.float32, device=self.tdev)
        self.yaw_cmd[idx_t] = torch.as_tensor([r[5] for r in results], dtype=torch.float32, device=self.tdev)
        self.q_cmd_arm[idx_t] = self.Td["qpos"][idx_t][:, self.qadr_t[:5]].float()
        self.q_cmd_grip[idx_t] = self.Td["qpos"][idx_t][:, self.qadr_t[5]].float()
        self.init_obj_z[idx_t] = torch.as_tensor(np.stack([r[7] for r in results]), dtype=torch.float32, device=self.tdev)

        g0 = torch.as_tensor(np.stack([r[1].grasp_p_world0 for r in results]), dtype=torch.float32, device=self.tdev)
        self.prev_dist[idx_t] = torch.linalg.norm(self.p_cmd[idx_t] - g0, dim=-1)

    def _launch_step100(self):
        if not self.device.is_cuda:
            for _ in range(100):
                self.mjw.step(self.m, self.d)
            return
        if self._step100_graph is None:
            with self.wp.ScopedDevice(self.device), self.wp.ScopedStream(self._wstream):
                for _ in range(10):
                    self.mjw.step(self.m, self.d)
                self.wp.synchronize_stream(self._wstream)
                with self.wp.ScopedCapture(device=self.device, stream=self._wstream) as cap:
                    for _ in range(100):
                        self.mjw.step(self.m, self.d)
                self._step100_graph = cap.graph
            return
        self.wp.capture_launch(self._step100_graph, stream=self._wstream)

    def reset_all(self) -> dict:
        self.reset_worlds(list(range(self.n)))
        return self._get_obs()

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

    def _target_grasp_world_gpu(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Current world pose of the target object's local rim/handle/tab grasp feature + vertical lift dz."""
        p_body = torch.nan_to_num(self.Td["xpos"][self._ar, self.target_body_t].float(), nan=0.0)
        R_body = torch.nan_to_num(self.Td["xmat"][self._ar, self.target_body_t].float().reshape(self.n, 3, 3), nan=0.0)
        p_grasp = p_body + torch.bmm(R_body, self.grasp_p_loc.unsqueeze(-1)).squeeze(-1)
        yaw_body = torch.atan2(R_body[:, 1, 0], R_body[:, 0, 0])
        yaw_grasp = yaw_body + self.grasp_yaw_loc
        tgt_dz = p_body[:, 2] - self.init_obj_z[self._ar, self.target_obj_idx]
        return p_grasp, yaw_grasp, tgt_dz

    def teacher_actions_and_aux(self) -> tuple[torch.Tensor, torch.Tensor]:
        q_meas = torch.nan_to_num(self.Td["qpos"][:, self.qadr_t].float(), nan=0.0)
        dq_meas = torch.nan_to_num(self.Td["qvel"][:, self.dadr_t].float(), nan=0.0)
        p_tcp, R_tcp, _, _ = self.bik.fk(q_meas[:, :5])
        yaw_tcp = self.bik.raw_yaw(R_tcp)
        p_grasp, yaw_grasp, tgt_dz = self._target_grasp_world_gpu()
        return stateless_part_teacher_gpu(
            p_tcp, yaw_tcp, q_meas[:, 4], q_meas[:, 5], dq_meas[:, 5], self.q_cmd_grip,
            p_grasp, yaw_grasp, self.grasp_width, self.grasp_h_loc, tgt_dz,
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
        p_grasp, yaw_grasp, tgt_dz = self._target_grasp_world_gpu()
        dyaw = (yaw_grasp - yaw_tcp + 0.5 * math.pi) % math.pi - 0.5 * math.pi
        cy, sy = torch.cos(yaw_tcp), torch.sin(yaw_tcp)
        rel_u = (p_grasp[:, 0] - p_tcp[:, 0]) * sy - (p_grasp[:, 1] - p_tcp[:, 1]) * cy
        rel_v = (p_grasp[:, 0] - p_tcp[:, 0]) * cy + (p_grasp[:, 1] - p_tcp[:, 1]) * sy
        rel_z = p_grasp[:, 2] - p_tcp[:, 2]

        priv = torch.zeros((self.n, DEPTH_PRIV_DIM), dtype=torch.float32, device=self.tdev)
        priv[:, 0:3] = p_tcp * 5.0
        priv[:, 3:6] = p_grasp * 5.0
        priv[:, 6] = rel_u * 10.0
        priv[:, 7] = rel_v * 10.0
        priv[:, 8] = rel_z * 10.0
        priv[:, 9] = torch.sin(2.0 * dyaw)
        priv[:, 10] = torch.cos(2.0 * dyaw)
        priv[:, 11] = self.grasp_width * 20.0
        priv[:, 12] = self.grasp_h_loc * 20.0
        priv[:, 13] = tgt_dz * 10.0
        priv[:, 14] = self.arm_alpha[:, 0]
        priv[:, 15] = self.lifted_once.float()
        priv[:, 16] = self.hold_high_steps.float() / float(HOLD_STEPS_V3)
        priv[:, 17:20] = self.cam_err_t * 25.0
        priv[:, 20] = self.step_count.float() / float(GRASP_V3_MAX_STEPS)
        priv[:, 21:24] = (self.p_cmd - p_tcp) * 20.0
        priv = torch.nan_to_num(priv, nan=0.0).clamp(-20.0, 20.0)
        return {"depth": depth, "proprio": proprio, "priv": priv}

    def step(self, action: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, list[dict]]:
        a = action.to(self.tdev, dtype=torch.float32).clamp(-1.0, 1.0)
        q_meas = torch.nan_to_num(self.Td["qpos"][:, self.qadr_t].float(), nan=0.0)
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
        p_next[:, 0] = p_next[:, 0].clamp(0.11, 0.280)
        p_next[:, 1] = p_next[:, 1].clamp(-0.175, 0.175)
        p_next[:, 2] = p_next[:, 2].clamp(Z_MIN_V3, 0.105)
        r_xy = torch.hypot(p_next[:, 0], p_next[:, 1]).clamp(min=1e-6)
        too_close = r_xy < 0.138
        p_next[:, 0] = torch.where(too_close, p_next[:, 0] * (0.138 / r_xy), p_next[:, 0])
        p_next[:, 1] = torch.where(too_close, p_next[:, 1] * (0.138 / r_xy), p_next[:, 1])

        y_lead = (self.yaw_cmd + a[:, 3] * MAX_DYAW - yaw_meas + math.pi) % (2.0 * math.pi) - math.pi
        y_next = (yaw_meas + y_lead.clamp(-math.radians(YAW_LEAD_V3_DEG), math.radians(YAW_LEAD_V3_DEG)) + math.pi) % (2.0 * math.pi) - math.pi
        q_arm_raw, _ = self.bik.ik_step(p_next, y_next, q_meas[:, :5], iters=10)
        # Apply per-episode STS3215 servo lag randomization + unified sim/real per-step rate cap!
        q_arm = q_meas[:, :5] + self.arm_alpha * (q_arm_raw - q_meas[:, :5])
        dq_lim = torch.tensor(DQ_LIM_V3_DEG, device=self.tdev) * (math.pi / 180.0)
        q_arm = (q_meas[:, :5] + (q_arm - q_meas[:, :5]).clamp(-dq_lim, dq_lim)).clamp(self.bik.lo, self.bik.hi)

        g_rad_raw = GRIP_MIN + 0.5 * (a[:, 4] + 1.0) * (GRIP_MAX - GRIP_MIN)
        # Rate-limit jaw closing speed without reducing P-gain holding force once in contact!
        max_dg = self.grip_alpha * 0.10
        g_rad = (self.q_cmd_grip + (g_rad_raw - self.q_cmd_grip).clamp(-max_dg, max_dg)).clamp(GRIP_MIN, GRIP_MAX)
        g_tau = TORQUE_V3_MIN + 0.5 * (a[:, 5] + 1.0) * (TORQUE_V3_MAX - TORQUE_V3_MIN)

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
                self._launch_step100()
            torch.cuda.current_stream(self.tdev).wait_stream(self._tstream)
        else:
            with self.wp.ScopedDevice(self.device):
                self._launch_step100()

        self.step_count += 1

        q_all = self.Td["qpos"].float()
        v_all = self.Td["qvel"].float()
        unstable = (~torch.isfinite(q_all).all(dim=1)) | (~torch.isfinite(v_all).all(dim=1)) | (q_all.abs().amax(dim=1) > 20.0)

        p_grasp, _, tgt_dz = self._target_grasp_world_gpu()
        tcp = torch.nan_to_num(self.Td["site_xpos"][:, self.ids.tcp_site].float(), nan=0.0)
        q_now = torch.nan_to_num(self.Td["qpos"][:, self.qadr_t].float(), nan=0.0)
        gap_now = grip_rad_to_width_torch(q_now[:, 5])

        # Check lift on ANY active cluttered tabletop object (target OR touching neighbor cleanly lifted!)
        all_pos = torch.nan_to_num(self.Td["xpos"][:, self.all_bodies_t].float(), nan=0.0)  # (N, M, 3)
        all_dz = all_pos[:, :, 2] - self.init_obj_z
        dist_xy_all = torch.hypot(all_pos[:, :, 0] - tcp[:, 0:1], all_pos[:, :, 1] - tcp[:, 1:2])
        # Wide rims/handles can sit up to 8.5 cm from body center!
        # Require jaw stopped before hard -0.15 stop (jaw_rad > -0.145 -> handles thin 2-6 mm rims while blocking empty jaws!)
        held_any_mat = self.active_mask & (all_dz >= 0.015) & (dist_xy_all <= 0.088)
        best_dz = torch.where(self.active_mask & (dist_xy_all <= 0.088), all_dz, torch.full_like(all_dz, -1.0)).amax(dim=1).clamp(min=0.0)
        held_any = held_any_mat.any(dim=1) & (q_now[:, 5] > GRIP_CLOSED_RAD + 0.005)

        dist = torch.linalg.norm(tcp - p_grasp, dim=-1)
        rew = rew + 8.0 * (self.prev_dist - dist).clamp(-0.04, 0.04)
        self.prev_dist = dist

        # Dense lift shaping
        rew = rew + torch.where(held_any, 6.0 * best_dz.clamp(0.0, 0.065), torch.zeros_like(rew))
        first_lift = held_any & (best_dz >= 0.028) & (~self.lifted_once)
        rew = rew + torch.where(first_lift, torch.full_like(rew, 2.5), torch.zeros_like(rew))
        self.lifted_once |= first_lift

        # Success: any active object cleanly lifted >= 4.4 cm above table & held for 5 consecutive ticks (0.5 s)!
        high_ok = held_any & (best_dz >= 0.044) & (tcp[:, 2] >= 0.064)
        self.hold_high_steps = torch.where(high_ok, self.hold_high_steps + 1, torch.zeros_like(self.hold_high_steps))
        success = (self.hold_high_steps >= HOLD_STEPS_V3) & (~unstable)
        rew = rew + torch.where(success, torch.full_like(rew, 8.0), torch.zeros_like(rew))
        rew = torch.where(unstable, torch.full_like(rew, -2.0), rew)
        rew = torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=-2.0)

        self.ep_return += rew
        done = success | (self.step_count >= GRASP_V3_MAX_STEPS) | unstable

        infos: list[dict] = []
        done_ids = torch.where(done)[0].tolist()
        if done_ids:
            for wid in done_ids:
                infos.append({
                    "world": wid,
                    "success": bool(success[wid].item()),
                    "broken": False,
                    "fragile": False,
                    "unstable": bool(unstable[wid].item()),
                    "steps": int(self.step_count[wid].item()),
                    "return": float(self.ep_return[wid].item()),
                })
            # Reset only finished worlds (already settled on CPU worker threads — zero double-stepping active worlds!)
            self.reset_worlds(done_ids)

        return self._get_obs(), rew, done, infos


class CpuGraspLiftEnvV3:
    """Exact CPU MuJoCo mirror of WarpGraspLiftEnvV3 for Mac verification and teacher parity testing."""

    def __init__(
        self,
        nworld: int = 2,
        seed: int = 0,
        mode: str = "train",
        ziptie_noise: bool = True,
        min_active: int = 4,
        max_active: int = 10,
        render_depth: bool = True,
    ):
        from stacking.control import Kinematics

        self.n = int(nworld)
        self.mode = mode
        self.ziptie_noise = ziptie_noise
        self.min_active = int(min_active)
        self.max_active = int(max_active)
        self.render_depth = bool(render_depth)
        self.tdev = torch.device("cpu")
        self.bik = BatchedSO101Kinematics(self.tdev)
        self.kin = Kinematics()

        base_m, self.ids = build_clutter_template(render_size=(IMG_SIZE, IMG_SIZE))
        self.n_all_objs = len(self.ids.all_bodies)
        self.ms = [copy.deepcopy(base_m) for _ in range(self.n)]
        self.ds = [mujoco.MjData(m) for m in self.ms]
        self.rens = []
        if self.render_depth:
            for m in self.ms:
                r = mujoco.Renderer(m, height=IMG_SIZE, width=IMG_SIZE)
                r.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
                r.enable_depth_rendering()
                self.rens.append(r)
        self.rngs = [np.random.default_rng(seed + 1009 * i) for i in range(self.n)]
        self.metas: list[ClutterEpisodeMeta | None] = [None] * self.n
        self.init_obj_z = np.zeros((self.n, self.n_all_objs), dtype=np.float32)

        self.lifted_once = np.zeros(self.n, dtype=bool)
        self.pinched_once = np.zeros(self.n, dtype=bool)
        self.hold_high_steps = np.zeros(self.n, dtype=np.int32)
        self.step_count = np.zeros(self.n, dtype=np.int32)
        self.ep_return = np.zeros(self.n, dtype=np.float32)
        self.p_cmd = np.zeros((self.n, 3), dtype=np.float32)
        self.yaw_cmd = np.zeros(self.n, dtype=np.float32)
        self.q_cmd_arm = np.zeros((self.n, 5), dtype=np.float32)
        self.q_cmd_grip = np.full(self.n, 0.68, dtype=np.float32)
        self.prev_act = np.zeros((self.n, DEPTH_ACT_DIM), dtype=np.float32)
        self.prev_dist = np.zeros(self.n, dtype=np.float32)

    def close(self):
        for r in self.rens:
            r.close()

    def _reset_one(self, i: int):
        meta, p_tcp, y_tcp = _init_clutter_hover_episode(
            self.ms[i], self.ds[i], self.ids, self.rngs[i], self.kin, self.mode, self.ziptie_noise,
            min_active=self.min_active, max_active=self.max_active,
        )
        for _ in range(100):
            mujoco.mj_step(self.ms[i], self.ds[i])
        self.metas[i] = meta
        self.init_obj_z[i] = [float(self.ds[i].xpos[bid, 2]) for bid in self.ids.all_bodies]
        self.lifted_once[i] = False
        self.pinched_once[i] = False
        self.hold_high_steps[i] = 0
        self.step_count[i] = 0
        self.ep_return[i] = 0.0
        self.p_cmd[i] = p_tcp
        self.yaw_cmd[i] = y_tcp
        self.q_cmd_arm[i] = self.ds[i].qpos[self.ids.qadr_arm[:5]].astype(np.float32)
        self.q_cmd_grip[i] = float(self.ds[i].qpos[self.ids.qadr_arm[5]])
        self.prev_act[i] = 0.0
        self.prev_dist[i] = float(np.linalg.norm(p_tcp - meta.grasp_p_world0))

    def reset_all(self) -> dict:
        for i in range(self.n):
            self._reset_one(i)
        return self._get_obs()

    def _target_grasp_world_cpu(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pg_l, yg_l, dz_l = [], [], []
        for i in range(self.n):
            meta = self.metas[i]
            d = self.ds[i]
            pb = d.xpos[meta.target_body_id].astype(np.float64)
            Rb = d.xmat[meta.target_body_id].reshape(3, 3).astype(np.float64)
            pg_l.append(pb + Rb @ meta.grasp_p_loc.astype(np.float64))
            yg_l.append(math.atan2(Rb[1, 0], Rb[0, 0]) + meta.grasp_yaw_loc)
            dz_l.append(float(pb[2] - self.init_obj_z[i, meta.target_obj_idx]))
        return (
            torch.as_tensor(np.stack(pg_l), dtype=torch.float32),
            torch.as_tensor(yg_l, dtype=torch.float32),
            torch.as_tensor(dz_l, dtype=torch.float32),
        )

    def teacher_actions_and_aux(self) -> tuple[torch.Tensor, torch.Tensor]:
        q_m = torch.as_tensor(np.stack([self.ds[i].qpos[self.ids.qadr_arm] for i in range(self.n)]), dtype=torch.float32)
        dq_m = torch.as_tensor(np.stack([self.ds[i].qvel[self.ids.dadr_arm] for i in range(self.n)]), dtype=torch.float32)
        p_tcp, R_tcp, _, _ = self.bik.fk(q_m[:, :5])
        yaw_tcp = self.bik.raw_yaw(R_tcp)
        p_grasp, yaw_grasp, tgt_dz = self._target_grasp_world_cpu()
        gw = torch.tensor([self.metas[i].grasp_width for i in range(self.n)], dtype=torch.float32)
        gh = torch.tensor([self.metas[i].grasp_h_loc for i in range(self.n)], dtype=torch.float32)
        return stateless_part_teacher_gpu(
            p_tcp, yaw_tcp, q_m[:, 4], q_m[:, 5], dq_m[:, 5], torch.as_tensor(self.q_cmd_grip),
            p_grasp, yaw_grasp, gw, gh, tgt_dz,
        )

    def _get_obs(self) -> dict:
        if self.render_depth:
            deps = []
            for i in range(self.n):
                mujoco.mj_forward(self.ms[i], self.ds[i])
                self.rens[i].update_scene(self.ds[i], camera="orbbec")
                deps.append(self.rens[i].render().copy().astype(np.float32))
            dep_t = corrupt_depth_only_torch(torch.as_tensor(np.stack(deps)), randomize=(self.mode == "train"))
        else:
            dep_t = torch.zeros((self.n, 3, IMG_SIZE, IMG_SIZE), dtype=torch.float32)

        q_m = torch.as_tensor(np.stack([self.ds[i].qpos[self.ids.qadr_arm] for i in range(self.n)]), dtype=torch.float32)
        dq_m = torch.as_tensor(np.stack([self.ds[i].qvel[self.ids.dadr_arm] for i in range(self.n)]), dtype=torch.float32)
        q_c = torch.cat([torch.as_tensor(self.q_cmd_arm), torch.as_tensor(self.q_cmd_grip)[:, None]], dim=-1)
        proprio = torch.cat([q_m, (dq_m * 0.2).clamp(-3.0, 3.0), q_c, torch.as_tensor(self.prev_act)], dim=-1)
        proprio = torch.nan_to_num(proprio, nan=0.0).clamp(-10.0, 10.0)

        p_tcp, R_tcp, _, _ = self.bik.fk(q_m[:, :5])
        yaw_tcp = self.bik.raw_yaw(R_tcp)
        p_grasp, yaw_grasp, tgt_dz = self._target_grasp_world_cpu()
        dyaw = (yaw_grasp - yaw_tcp + 0.5 * math.pi) % math.pi - 0.5 * math.pi
        cy, sy = torch.cos(yaw_tcp), torch.sin(yaw_tcp)
        rel_u = (p_grasp[:, 0] - p_tcp[:, 0]) * sy - (p_grasp[:, 1] - p_tcp[:, 1]) * cy
        rel_v = (p_grasp[:, 0] - p_tcp[:, 0]) * cy + (p_grasp[:, 1] - p_tcp[:, 1]) * sy
        rel_z = p_grasp[:, 2] - p_tcp[:, 2]

        priv = torch.zeros((self.n, DEPTH_PRIV_DIM), dtype=torch.float32)
        priv[:, 0:3] = p_tcp * 5.0
        priv[:, 3:6] = p_grasp * 5.0
        priv[:, 6] = rel_u * 10.0
        priv[:, 7] = rel_v * 10.0
        priv[:, 8] = rel_z * 10.0
        priv[:, 9] = torch.sin(2.0 * dyaw)
        priv[:, 10] = torch.cos(2.0 * dyaw)
        priv[:, 11] = torch.tensor([self.metas[i].grasp_width * 20.0 for i in range(self.n)], dtype=torch.float32)
        priv[:, 12] = torch.tensor([self.metas[i].grasp_h_loc * 20.0 for i in range(self.n)], dtype=torch.float32)
        priv[:, 13] = tgt_dz * 10.0
        priv[:, 14] = torch.tensor([self.metas[i].arm_alpha for i in range(self.n)], dtype=torch.float32)
        priv[:, 15] = torch.as_tensor(self.lifted_once, dtype=torch.float32)
        priv[:, 16] = torch.as_tensor(self.hold_high_steps, dtype=torch.float32) / float(HOLD_STEPS_V3)
        priv[:, 17:20] = torch.as_tensor(np.stack([self.metas[i].cam_err_t for i in range(self.n)]), dtype=torch.float32) * 25.0
        priv[:, 20] = torch.as_tensor(self.step_count, dtype=torch.float32) / float(GRASP_V3_MAX_STEPS)
        priv[:, 21:24] = (torch.as_tensor(self.p_cmd, dtype=torch.float32) - p_tcp) * 20.0
        priv = torch.nan_to_num(priv, nan=0.0).clamp(-20.0, 20.0)
        return {"depth": dep_t, "proprio": proprio, "priv": priv}

    def step(self, action: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, list[dict]]:
        a = action.detach().cpu().clamp(-1.0, 1.0)
        q_m = torch.as_tensor(np.stack([self.ds[i].qpos[self.ids.qadr_arm] for i in range(self.n)]), dtype=torch.float32)
        p_m, R_m, _, _ = self.bik.fk(q_m[:, :5])
        y_m = self.bik.raw_yaw(R_m)
        cy, sy = torch.cos(y_m), torch.sin(y_m)
        dx = a[:, 0] * MAX_DXY * sy + a[:, 1] * MAX_DXY * cy
        dy = -a[:, 0] * MAX_DXY * cy + a[:, 1] * MAX_DXY * sy
        dz = a[:, 2] * MAX_DZ

        p_next = torch.as_tensor(self.p_cmd) + torch.stack([dx, dy, dz], dim=-1)
        lead = p_next - p_m
        ln = torch.linalg.norm(lead, dim=-1, keepdim=True).clamp(min=1e-6)
        p_next = torch.where(ln > 0.016, p_m + lead * (0.016 / ln), p_next)
        p_next[:, 0] = p_next[:, 0].clamp(0.11, 0.280)
        p_next[:, 1] = p_next[:, 1].clamp(-0.175, 0.175)
        p_next[:, 2] = p_next[:, 2].clamp(Z_MIN_V3, 0.105)
        r_xy = torch.hypot(p_next[:, 0], p_next[:, 1]).clamp(min=1e-6)
        tc = r_xy < 0.138
        p_next[:, 0] = torch.where(tc, p_next[:, 0] * (0.138 / r_xy), p_next[:, 0])
        p_next[:, 1] = torch.where(tc, p_next[:, 1] * (0.138 / r_xy), p_next[:, 1])

        yl = (torch.as_tensor(self.yaw_cmd) + a[:, 3] * MAX_DYAW - y_m + math.pi) % (2.0 * math.pi) - math.pi
        y_next = (y_m + yl.clamp(-math.radians(YAW_LEAD_V3_DEG), math.radians(YAW_LEAD_V3_DEG)) + math.pi) % (2.0 * math.pi) - math.pi
        q_arm_raw, _ = self.bik.ik_step(p_next, y_next, q_m[:, :5], iters=10)

        arm_a = torch.tensor([[self.metas[i].arm_alpha] for i in range(self.n)], dtype=torch.float32)
        grip_a = torch.tensor([self.metas[i].grip_alpha for i in range(self.n)], dtype=torch.float32)
        q_arm = q_m[:, :5] + arm_a * (q_arm_raw - q_m[:, :5])
        dq_lim = torch.tensor(DQ_LIM_V3_DEG) * (math.pi / 180.0)
        q_arm = (q_m[:, :5] + (q_arm - q_m[:, :5]).clamp(-dq_lim, dq_lim)).clamp(self.bik.lo, self.bik.hi)

        g_rad_raw = GRIP_MIN + 0.5 * (a[:, 4] + 1.0) * (GRIP_MAX - GRIP_MIN)
        max_dg = grip_a * 0.10
        prev_g = torch.as_tensor(self.q_cmd_grip)
        g_rad = (prev_g + (g_rad_raw - prev_g).clamp(-max_dg, max_dg)).clamp(GRIP_MIN, GRIP_MAX)
        g_tau = TORQUE_V3_MIN + 0.5 * (a[:, 5] + 1.0) * (TORQUE_V3_MAX - TORQUE_V3_MIN)

        self.p_cmd = p_next.numpy()
        self.yaw_cmd = y_next.numpy()
        self.q_cmd_arm = q_arm.numpy()
        self.q_cmd_grip = g_rad.numpy()
        self.prev_act = a.numpy()

        rews = np.zeros(self.n, dtype=np.float32)
        dones = np.zeros(self.n, dtype=bool)
        infos: list[dict] = []
        for i in range(self.n):
            m, d, meta = self.ms[i], self.ds[i], self.metas[i]
            d.ctrl[:5] = self.q_cmd_arm[i]
            d.ctrl[5] = float(g_rad[i])
            m.actuator_forcerange[5] = [-float(g_tau[i]), float(g_tau[i])]
            # 10-substep bilateral contact window (prevents 1 ms contact flicker from zeroing out real lifts!)
            fp_set = set(self.ids.fixed_pads) | {self.ids.palm_geom}
            mp_set = set(self.ids.moving_pads)
            fix_bodies: set[int] = set()
            mov_bodies: set[int] = set()
            for sub in range(100):
                mujoco.mj_step(m, d)
                if sub >= 90:
                    for ci in range(d.ncon):
                        c = d.contact[ci]
                        g1, g2 = int(c.geom1), int(c.geom2)
                        if g1 in fp_set:
                            fix_bodies.add(int(m.geom_bodyid[g2]))
                        elif g2 in fp_set:
                            fix_bodies.add(int(m.geom_bodyid[g1]))
                        if g1 in mp_set:
                            mov_bodies.add(int(m.geom_bodyid[g2]))
                        elif g2 in mp_set:
                            mov_bodies.add(int(m.geom_bodyid[g1]))
            self.step_count[i] += 1

            unstable = (
                (not np.isfinite(d.qpos).all())
                or (not np.isfinite(d.qvel).all())
                or (float(np.abs(d.qpos).max()) > 20.0)
            )
            if unstable:
                rews[i] = -2.0
                self.ep_return[i] -= 2.0
                dones[i] = True
                infos.append({
                    "world": i, "success": False, "broken": False, "fragile": False,
                    "unstable": True,
                    "steps": int(self.step_count[i]), "return": float(self.ep_return[i]),
                    "target_name": meta.target_name, "n_active": len(meta.active_obj_ids),
                    "grasp_w_mm": round(meta.grasp_width * 1000.0, 1),
                })
                self._reset_one(i)
                continue

            tcp = d.site_xpos[self.ids.tcp_site]
            q_grip_now = float(d.qpos[self.ids.qadr_arm[5]])
            pb = d.xpos[meta.target_body_id]
            Rb = d.xmat[meta.target_body_id].reshape(3, 3)
            pg = pb + Rb @ meta.grasp_p_loc

            bilateral_bodies = fix_bodies & mov_bodies
            active_bid_set = {self.ids.all_bodies[oid] for oid in meta.active_obj_ids}
            has_bilateral_pinch = bool(bilateral_bodies & active_bid_set)

            best_dz = 0.0
            bilateral_lifted = False
            for oid in meta.active_obj_ids:
                bid = self.ids.all_bodies[oid]
                op = d.xpos[bid]
                if math.hypot(op[0] - tcp[0], op[1] - tcp[1]) <= 0.088:
                    dz_i = float(op[2] - self.init_obj_z[i, oid])
                    if bid in bilateral_bodies and dz_i >= 0.015:
                        bilateral_lifted = True
                        best_dz = max(best_dz, dz_i)
            # Bilateral physical contact between fixed_pads/palm AND moving_pads across last 10 substeps!
            held = bilateral_lifted

            dist = float(np.linalg.norm(tcp - pg))
            dist_xy = math.hypot(float(tcp[0] - pg[0]), float(tcp[1] - pg[1]))
            act_pen = 0.01 * float((a[i, :4] ** 2).sum().item())
            r = -0.02 - act_pen + 8.0 * float(np.clip(self.prev_dist[i] - dist, -0.04, 0.04))
            self.prev_dist[i] = dist

            # Strictly non-farmable slippery-PLA shaping:
            # 1) ONE-TIME bilateral pinch bonus (+0.80 once per episode -> zero table-stalling hack!)
            if has_bilateral_pinch and not self.pinched_once[i]:
                r += 0.80
                self.pinched_once[i] = True
            # 2) Penalize closing jaws EMPTY and stalling closed (kills 50-step empty-jaw stalls!)
            if float(g_rad[i]) < 0.05 and q_grip_now < GRIP_CLOSED_RAD + 0.014 and (not has_bilateral_pinch):
                r -= 0.06

            if held:
                r += 6.0 * min(best_dz, 0.065)
                if best_dz >= 0.028 and not self.lifted_once[i]:
                    r += 2.5
                    self.lifted_once[i] = True
            if held and best_dz >= 0.044 and tcp[2] >= 0.064:
                self.hold_high_steps[i] += 1
            else:
                self.hold_high_steps[i] = 0
            succ = self.hold_high_steps[i] >= HOLD_STEPS_V3
            if succ:
                r += 12.0 + 0.03 * float(max(0, GRASP_V3_MAX_STEPS - int(self.step_count[i])))
            rews[i] = r
            self.ep_return[i] += r
            if succ or self.step_count[i] >= GRASP_V3_MAX_STEPS:
                dones[i] = True
                infos.append({
                    "world": i, "success": bool(succ), "broken": False, "fragile": False,
                    "steps": int(self.step_count[i]), "return": float(self.ep_return[i]),
                    "target_name": meta.target_name, "n_active": len(meta.active_obj_ids),
                    "grasp_w_mm": round(meta.grasp_width * 1000.0, 1),
                })
                self._reset_one(i)
        return self._get_obs(), torch.as_tensor(rews), torch.as_tensor(dones), infos


def _subproc_v3_worker(conn, n_local: int, seed: int, mode: str, ziptie_noise: bool,
                       min_active: int, max_active: int, render_depth: bool):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    env = CpuGraspLiftEnvV3(
        nworld=n_local, seed=seed, mode=mode, ziptie_noise=ziptie_noise,
        min_active=min_active, max_active=max_active, render_depth=render_depth,
    )
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs = env.reset_all()
                tact, aux = env.teacher_actions_and_aux()
                conn.send((
                    obs["depth"].numpy(),
                    obs["proprio"].numpy(),
                    obs["priv"].numpy(),
                    tact.numpy(),
                    aux.numpy(),
                ))
            elif cmd == "step":
                obs, rew, done, infos = env.step(torch.from_numpy(payload))
                tact, aux = env.teacher_actions_and_aux()
                conn.send((
                    obs["depth"].numpy(),
                    obs["proprio"].numpy(),
                    obs["priv"].numpy(),
                    rew.numpy(),
                    done.numpy(),
                    infos,
                    tact.numpy(),
                    aux.numpy(),
                ))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class SubprocCpuGraspEnvV3:
    """Multi-process vectorized CPU+GL MuJoCo wrapper for fast Apple Silicon / multi-core training."""

    def __init__(
        self,
        nworld: int = 32,
        workers: int = 8,
        seed: int = 0,
        mode: str = "train",
        ziptie_noise: bool = True,
        min_active: int = 4,
        max_active: int = 10,
        render_depth: bool = True,
        device: str | torch.device = "auto",
    ):
        import multiprocessing as mp

        self.n = int(nworld)
        self.mode = mode
        if device == "auto":
            if torch.cuda.is_available():
                self.tdev = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.tdev = torch.device("mps")
            else:
                self.tdev = torch.device("cpu")
        else:
            self.tdev = torch.device(device)

        n_workers = max(1, min(int(workers), self.n))
        base = self.n // n_workers
        rem = self.n % n_workers
        self.counts = [base + (1 if w < rem else 0) for w in range(n_workers)]
        self.slices = []
        off = 0
        for c in self.counts:
            self.slices.append((off, off + c))
            off += c

        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for w, c in enumerate(self.counts):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(
                target=_subproc_v3_worker,
                args=(child_c, c, seed + 10007 * w, mode, ziptie_noise, min_active, max_active, render_depth),
                daemon=True,
            )
            p.start()
            child_c.close()
            self.conns.append(parent_c)
            self.procs.append(p)

        self._last_tact = torch.zeros((self.n, DEPTH_ACT_DIM), dtype=torch.float32, device=self.tdev)
        self._last_aux = torch.zeros((self.n, 6), dtype=torch.float32, device=self.tdev)

    def reset_all(self) -> dict:
        for c in self.conns:
            c.send(("reset", None))
        deps, props, privs, tacts, auxs = [], [], [], [], []
        for c in self.conns:
            d, p, pr, ta, au = c.recv()
            deps.append(d)
            props.append(p)
            privs.append(pr)
            tacts.append(ta)
            auxs.append(au)
        self._last_tact = torch.as_tensor(np.concatenate(tacts, axis=0), dtype=torch.float32, device=self.tdev)
        self._last_aux = torch.as_tensor(np.concatenate(auxs, axis=0), dtype=torch.float32, device=self.tdev)
        return {
            "depth": torch.as_tensor(np.concatenate(deps, axis=0), dtype=torch.float32, device=self.tdev),
            "proprio": torch.as_tensor(np.concatenate(props, axis=0), dtype=torch.float32, device=self.tdev),
            "priv": torch.as_tensor(np.concatenate(privs, axis=0), dtype=torch.float32, device=self.tdev),
        }

    def teacher_actions_and_aux(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._last_tact, self._last_aux

    def step(self, action: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, list[dict]]:
        a_np = np.ascontiguousarray(action.detach().cpu().numpy(), dtype=np.float32)
        for c, (s, e) in zip(self.conns, self.slices):
            c.send(("step", a_np[s:e]))
        deps, props, privs, rews, dones, tacts, auxs = [], [], [], [], [], [], []
        infos: list[dict] = []
        for (s, _), c in zip(self.slices, self.conns):
            d, p, pr, r, dn, inf, ta, au = c.recv()
            deps.append(d)
            props.append(p)
            privs.append(pr)
            rews.append(r)
            dones.append(dn)
            tacts.append(ta)
            auxs.append(au)
            for item in inf:
                item["world"] = int(item["world"]) + s
                infos.append(item)
        self._last_tact = torch.as_tensor(np.concatenate(tacts, axis=0), dtype=torch.float32, device=self.tdev)
        self._last_aux = torch.as_tensor(np.concatenate(auxs, axis=0), dtype=torch.float32, device=self.tdev)
        obs = {
            "depth": torch.as_tensor(np.concatenate(deps, axis=0), dtype=torch.float32, device=self.tdev),
            "proprio": torch.as_tensor(np.concatenate(props, axis=0), dtype=torch.float32, device=self.tdev),
            "priv": torch.as_tensor(np.concatenate(privs, axis=0), dtype=torch.float32, device=self.tdev),
        }
        return (
            obs,
            torch.as_tensor(np.concatenate(rews, axis=0), dtype=torch.float32, device=self.tdev),
            torch.as_tensor(np.concatenate(dones, axis=0), dtype=torch.bool, device=self.tdev),
            infos,
        )

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        for c in self.conns:
            try:
                c.close()
            except Exception:
                pass
