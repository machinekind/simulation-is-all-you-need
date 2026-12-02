"""Batched physics + depth rendering of the stacking scene on MuJoCo Warp.

Design (milestone 1 of the port, docs/GPU_PORT.md):
  * ONE compiled scene (stacking.scene.build), uploaded with per-world batched fields for everything the
    CPU env randomizes (sizes, friction, poses, colours, masses, inertias, servo gains, camera).
  * Scene generation stays on the CPU: a small pool of StackingEnv instances runs its normal randomized
    reset, and the resulting model fields + state are copied into the world being reset. Randomization
    semantics are therefore identical to the validated CPU env, and resets are rare enough
    (~1 per 100-700 control steps per world) that the CPU pool keeps up.
  * Physics: mjw.step for all worlds. Rendering: mjw ray tracer (back-face culling OFF, BVH refit
    before each render), depth in metres for the Kinect ROI camera.
Parity with the CPU env is checked by scripts/gpu_parity.py (physics and depth).
"""
from __future__ import annotations

import os

import numpy as np
import warp as wp

from .. import ROOT

wp.config.quiet = True
wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", str(ROOT / ".cache" / "warp"))

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402

from ..env import StackingEnv  # noqa: E402

# Model fields the CPU env randomizes per episode -> batched per world on the device.
BATCHED = ["geom_size", "geom_rbound", "geom_aabb", "geom_friction", "geom_pos", "geom_quat", "geom_rgba",
           "body_mass", "body_inertia", "body_ipos", "actuator_gainprm", "actuator_biasprm",
           "actuator_forcerange", "cam_pos", "cam_quat", "cam_intrinsic"]


class WarpBatch:
    def __init__(self, nworld: int, env_kwargs: dict | None = None, pool: int = 4, seed: int = 0,
                 nconmax: int | None = None, njmax: int | None = None):
        kw = dict(stage=3, obs_mode="depth", rand="full")
        kw.update(env_kwargs or {})
        self.n = nworld
        self.gens = [StackingEnv(seed=seed * 1000 + k, **kw) for k in range(pool)]
        self.mjm = self.gens[0].model                      # same compiled structure for all generators
        self.device = wp.get_preferred_device()
        self.m = mjw.put_model(self.mjm, batch_sizes={f: nworld for f in BATCHED})
        self.d = mjw.make_data(self.mjm, nworld=nworld, nconmax=nconmax or 64 * 6, njmax=njmax or 1600)
        x0, y0, w, h = self.gens[0].cam_nom.roi
        self.hw = (h, w)
        self.cam = self.mjm.camera("kinect").id
        self.rc = mjw.create_render_context(self.mjm, nworld=nworld, cam_res=(w, h), render_rgb=False,
                                            render_depth=True, enable_backface_culling=False,
                                            cam_active=["kinect"], use_precomputed_rays=False)
        self._depth = wp.zeros((nworld, h, w), dtype=wp.float32, device=self.device)
        self._host = {f: getattr(self.m, f).numpy() for f in BATCHED}
        self.scene = [None] * nworld                       # per-world CPU-side episode bookkeeping
        self._rr = 0

    # ------------------------------------------------------------------ resets
    def reset_worlds(self, ids, options: dict | None = None):
        """Generate a randomized scene for each world in `ids` on the CPU pool and upload it."""
        qpos, qvel, ctrl = self.d.qpos.numpy(), self.d.qvel.numpy(), self.d.ctrl.numpy()
        for i in ids:
            g = self.gens[self._rr % len(self.gens)]
            self._rr += 1
            g.reset(seed=int(np.random.randint(2 ** 31)), options=options)
            for f in BATCHED:
                self._host[f][i] = np.asarray(getattr(g.model, f)).reshape(self._host[f][i].shape)
            qpos[i], qvel[i], ctrl[i] = g.data.qpos, g.data.qvel, g.data.ctrl
            self.scene[i] = self._snapshot(g)
        for f in BATCHED:
            getattr(self.m, f).assign(self._host[f])
        self.d.qpos.assign(qpos)
        self.d.qvel.assign(qvel)
        self.d.ctrl.assign(ctrl)
        mjw.forward(self.m, self.d)

    @staticmethod
    def _snapshot(g: StackingEnv) -> dict:
        """Episode state the reward/termination port will need (kept on the CPU for now)."""
        return {"stack": list(g.stack), "stack_pose": [(p.copy(), y) for p, y in g.stack_pose],
                "free_idx": list(g.free_idx), "n_total": g.n_total, "stack_c": g.stack_c.copy(),
                "stack_yaw": g.stack_yaw, "bsize": g.bsize.copy(), "table_dz": g.table_dz,
                "T_est": g.T_est.copy(), "stage": g.stage, "deadband": g.deadband,
                "speed_scale": g.speed_scale, "grip_delay": g.grip_delay, "act_latency": g.act_latency,
                "frame_lat": g.frame_lat, "q_ctrl0": g.data.ctrl.copy()}

    # ------------------------------------------------------------------ physics / rendering
    def set_ctrl(self, ctrl: np.ndarray):
        self.d.ctrl.assign(np.asarray(ctrl, np.float32))

    def step(self, nsub: int = 1):
        for _ in range(nsub):
            mjw.step(self.m, self.d)

    def render_depth(self) -> np.ndarray:
        """Clean z-depth (metres) of the Kinect ROI for every world: (n, h, w)."""
        mjw.refit_bvh(self.m, self.d, self.rc)
        mjw.render(self.m, self.d, self.rc)
        mjw.get_depth(self.rc, 0, 1.0, self._depth)
        return self._depth

    def qpos(self) -> np.ndarray:
        return self.d.qpos.numpy()
