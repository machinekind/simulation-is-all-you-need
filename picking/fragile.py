"""Fragile / brittle ("kruche") object physics and breakage reward monitor for MuJoCo.

Models breakable gingerbread cookies ("pierniki") as two mating rigid halves joined by a MuJoCo `mjEQ_WELD`
equality constraint. Monitors real physical contact forces every substep:
  - Opposing gripper squeeze force (min of fixed_pad and moving_pad normal forces on the cookie)
  - Hard impact / drop normal force (cookie vs table, storage box, or other objects)
When either force exceeds the cookie's fracture threshold, `data.eq_active[eq_id]` flips to 0 and a small
separation impulse snaps the cookie into two physical pieces in real time, applying a breakage reward penalty.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import mujoco
import numpy as np

from stacking.scene import CONTACT_SOLIMP, CONTACT_SOLREF


@dataclass
class FragileSpec:
    name: str
    kind: str
    body_a: str
    body_b: str
    eq_name: str
    fracture_squeeze_n: float = 2.2   # N opposing pad pinch force that snaps the piernik
    fracture_impact_n: float = 4.0    # N hard drop/slam impact force that cracks the piernik
    break_penalty: float = 6.0        # reward deduction when broken


@dataclass
class FragileState:
    spec: FragileSpec
    body_a_id: int
    body_b_id: int
    eq_id: int
    geom_ids: set[int]
    broken: bool = False
    break_reason: str = ""
    break_time_s: float = -1.0
    max_squeeze_n: float = 0.0
    max_impact_n: float = 0.0


@dataclass
class RewardTracker:
    pick_reward: float = 2.0
    place_intact_reward: float = 5.0
    break_penalty: float = 6.0
    failed_attempt_penalty: float = 0.5

    total: float = 0.0
    events: list[tuple[float, str, float]] = field(default_factory=list)

    def add(self, sim_time: float, reason: str, delta: float):
        self.total += float(delta)
        self.events.append((float(sim_time), reason, float(delta)))


def _quat_axis_angle(axis, angle_rad):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(angle_rad / 2.0)
    return [math.cos(angle_rad / 2.0), axis[0] * s, axis[1] * s, axis[2] * s]


def _col_geom(body, name, gtype, size, pos, quat=(1, 0, 0, 0), rgba=(0.56, 0.31, 0.14, 1.0)):
    g = body.add_geom()
    g.name = name
    g.type = gtype
    g.size = list(size)
    g.pos = list(pos)
    g.quat = list(quat)
    g.rgba = list(rgba)
    g.density = 520.0
    g.contype = 1
    g.conaffinity = 1
    g.condim = 4
    g.friction = [0.65, 0.012, 0.0004]
    g.solref = CONTACT_SOLREF
    g.solimp = CONTACT_SOLIMP
    g.group = 0
    return g


def _vis_geom(body, name, gtype, size, pos, quat=(1, 0, 0, 0), rgba=(0.96, 0.96, 0.94, 1.0)):
    g = body.add_geom()
    g.name = name
    g.type = gtype
    g.size = list(size)
    g.pos = list(pos)
    g.quat = list(quat)
    g.rgba = list(rgba)
    g.density = 0.0
    g.mass = 0.0
    g.contype = 0
    g.conaffinity = 0
    g.group = 0
    return g


def add_piernik(spec: mujoco.MjSpec, name: str, kind: str,
                pos_xy: tuple[float, float], yaw: float = 0.0,
                fracture_squeeze_n: float = 2.2,
                fracture_impact_n: float = 4.0) -> tuple[FragileSpec, float, float]:
    """Add a brittle two-piece weld-joined Polish gingerbread cookie ("piernik") to `spec`.

    Returns (FragileSpec, approx_radius, approx_height).
    The fracture seam runs along local x = 0 so pinching hard across y OR dropping flat/edge-on can snap it.
    """
    wb = spec.worldbody
    hz = 0.0052  # 10.4 mm thick baked piernik (robust enough to perceive cleanly at 2.5 mm heightmap, still thin!)
    spawn_z = hz + 0.001
    q_yaw = _quat_axis_angle([0, 0, 1], yaw)
    ginger = [0.54, 0.29, 0.12, 1.0]
    ginger_dark = [0.46, 0.24, 0.09, 1.0]
    icing = [0.97, 0.96, 0.93, 1.0]
    red_dot = [0.85, 0.12, 0.14, 1.0]

    ba_name = f"{name}_a"
    bb_name = f"{name}_b"
    ba = wb.add_body()
    ba.name = ba_name
    ba.pos = [pos_xy[0], pos_xy[1], spawn_z]
    ba.quat = q_yaw
    ba.add_freejoint().name = f"{ba_name}_free"

    bb = wb.add_body()
    bb.name = bb_name
    bb.pos = [pos_xy[0], pos_xy[1], spawn_z]
    bb.quat = q_yaw
    bb.add_freejoint().name = f"{bb_name}_free"

    if kind == "piernik_heart":
        # Piernik serce (classic Toruń gingerbread heart, ~34 x 28 x 10.4 mm, snaps vertically down center)
        _col_geom(ba, f"{name}_a_body", mujoco.mjtGeom.mjGEOM_BOX, [0.0085, 0.0125, hz], pos=[-0.0086, 0.0, 0.0], rgba=ginger)
        _col_geom(ba, f"{name}_a_lobe", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0082, hz, 0], pos=[-0.0085, 0.0075, 0.0], rgba=ginger)
        _vis_geom(ba, f"{name}_a_ice", mujoco.mjtGeom.mjGEOM_BOX, [0.0062, 0.0095, 0.0008], pos=[-0.0086, 0.0, hz + 0.0004], rgba=icing)

        _col_geom(bb, f"{name}_b_body", mujoco.mjtGeom.mjGEOM_BOX, [0.0085, 0.0125, hz], pos=[+0.0086, 0.0, 0.0], rgba=ginger)
        _col_geom(bb, f"{name}_b_lobe", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0082, hz, 0], pos=[+0.0085, 0.0075, 0.0], rgba=ginger)
        _vis_geom(bb, f"{name}_b_ice", mujoco.mjtGeom.mjGEOM_BOX, [0.0062, 0.0095, 0.0008], pos=[+0.0086, 0.0, hz + 0.0004], rgba=icing)
        approx_r = 0.022

    elif kind == "piernik_katarzynka":
        # Classic Toruń "Katarzynka" (6-lobed flower biscuit, ~36 x 24 x 10.4 mm, snaps down the waist)
        for dy in (-0.006, 0.006):
            _col_geom(ba, f"{name}_a_l{dy:+.3f}", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0082, hz, 0],
                      pos=[-0.0085, dy, 0.0], rgba=ginger_dark)
            _col_geom(bb, f"{name}_b_l{dy:+.3f}", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0082, hz, 0],
                      pos=[+0.0085, dy, 0.0], rgba=ginger_dark)
        _vis_geom(ba, f"{name}_a_dot", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0030, 0.0008, 0], pos=[-0.0085, 0.0, hz + 0.0004], rgba=icing)
        _vis_geom(bb, f"{name}_b_dot", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0030, 0.0008, 0], pos=[+0.0085, 0.0, hz + 0.0004], rgba=icing)
        approx_r = 0.022

    else:
        # Piernik ludzik (gingerbread man, ~40 x 24 x 10.4 mm, snaps cleanly at the waist!)
        # Top half: torso + head + arms
        _col_geom(ba, f"{name}_a_torso", mujoco.mjtGeom.mjGEOM_BOX, [0.0085, 0.0110, hz], pos=[-0.0086, 0.0, 0.0], rgba=ginger)
        _col_geom(ba, f"{name}_a_head", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0075, hz, 0], pos=[-0.0185, 0.0, 0.0], rgba=ginger)
        _vis_geom(ba, f"{name}_a_btn", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0022, 0.0009, 0], pos=[-0.007, 0.0, hz + 0.0004], rgba=red_dot)
        _vis_geom(ba, f"{name}_a_eye1", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0012, 0.0009, 0], pos=[-0.0195, -0.0028, hz + 0.0004], rgba=icing)
        _vis_geom(ba, f"{name}_a_eye2", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0012, 0.0009, 0], pos=[-0.0195, +0.0028, hz + 0.0004], rgba=icing)

        # Bottom half: waist + two legs
        _col_geom(bb, f"{name}_b_hips", mujoco.mjtGeom.mjGEOM_BOX, [0.0075, 0.0105, hz], pos=[+0.0076, 0.0, 0.0], rgba=ginger)
        _col_geom(bb, f"{name}_b_leg1", mujoco.mjtGeom.mjGEOM_BOX, [0.0055, 0.0038, hz], pos=[+0.0175, -0.0055, 0.0], rgba=ginger)
        _col_geom(bb, f"{name}_b_leg2", mujoco.mjtGeom.mjGEOM_BOX, [0.0055, 0.0038, hz], pos=[+0.0175, +0.0055, 0.0], rgba=ginger)
        _vis_geom(bb, f"{name}_b_btn", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0022, 0.0009, 0], pos=[+0.006, 0.0, hz + 0.0004], rgba=red_dot)
        approx_r = 0.025

    # Weld constraint holding the two halves rigidly together until fracture!
    eq_name = f"{name}_weld"
    eq = spec.add_equality()
    eq.name = eq_name
    eq.type = mujoco.mjtEq.mjEQ_WELD
    eq.objtype = mujoco.mjtObj.mjOBJ_BODY
    eq.name1 = ba_name
    eq.name2 = bb_name
    eq.active = True
    # Relative pose = identity (both bodies share the same initial frame), stiff solref
    eq.data[0:11] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    eq.solref = [0.006, 1.0]
    eq.solimp = [0.95, 0.995, 0.001, 0.5, 2.0]

    fspec = FragileSpec(
        name=name,
        kind=kind,
        body_a=ba_name,
        body_b=bb_name,
        eq_name=eq_name,
        fracture_squeeze_n=float(fracture_squeeze_n),
        fracture_impact_n=float(fracture_impact_n),
    )
    return fspec, approx_r, 2.0 * hz


class FragileMonitor:
    """Checks real MuJoCo contact forces on all brittle pierniki every step and snaps welds on overload."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 fragile_specs: list[FragileSpec], fixed_pad_id: int, moving_pad_id: int,
                 rewards: RewardTracker | None = None, on_break=None):
        self.m = model
        self.d = data
        self.fixed_pad = int(fixed_pad_id)
        self.moving_pad = int(moving_pad_id)
        self.rewards = rewards
        self.on_break = on_break
        self._cf = np.zeros(6, dtype=np.float64)

        self.states: list[FragileState] = []
        self._geom_to_idx: dict[int, int] = {}
        for idx, fs in enumerate(fragile_specs):
            ba = model.body(fs.body_a).id
            bb = model.body(fs.body_b).id
            eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, fs.eq_name)
            gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] in (ba, bb)}
            self.states.append(FragileState(spec=fs, body_a_id=ba, body_b_id=bb, eq_id=eq_id, geom_ids=gids))
            for g in gids:
                self._geom_to_idx[g] = idx

        self._over_squeeze = [0] * len(self.states)
        self._over_impact = [0] * len(self.states)

    def step_check(self, settle_grace_s: float = 0.8) -> list[FragileState]:
        """Inspect active contacts this substep; return any pierniki that broke right now."""
        if not self.states or self.d.time < settle_grace_s:
            return []

        n_frag = len(self.states)
        f_fixed = [0.0] * n_frag
        f_moving = [0.0] * n_frag
        f_env = [0.0] * n_frag

        for ci in range(self.d.ncon):
            con = self.d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            i1 = self._geom_to_idx.get(g1, -1)
            i2 = self._geom_to_idx.get(g2, -1)
            if i1 == i2:
                continue  # ignore non-fragile contacts and internal half-to-half contacts

            mujoco.mj_contactForce(self.m, self.d, ci, self._cf)
            fn = float(abs(self._cf[0]))
            if fn <= 1e-6:
                continue

            if i1 >= 0 and not self.states[i1].broken:
                if g2 == self.fixed_pad:
                    f_fixed[i1] += fn
                elif g2 == self.moving_pad:
                    f_moving[i1] += fn
                else:
                    f_env[i1] += fn

            if i2 >= 0 and not self.states[i2].broken:
                if g1 == self.fixed_pad:
                    f_fixed[i2] += fn
                elif g1 == self.moving_pad:
                    f_moving[i2] += fn
                else:
                    f_env[i2] += fn

        newly_broken: list[FragileState] = []
        for idx, st in enumerate(self.states):
            if st.broken:
                continue
            # Opposing squeeze force between both pads (min so resting against 1 pad doesn't falsely trigger)
            pinch = min(f_fixed[idx], f_moving[idx])
            # Also catch crushing down against the table with one pad
            crush_table = min(max(f_fixed[idx], f_moving[idx]), f_env[idx])
            squeeze = max(pinch, crush_table)
            impact = f_env[idx]

            if squeeze > st.max_squeeze_n:
                st.max_squeeze_n = squeeze
            if impact > st.max_impact_n:
                st.max_impact_n = impact

            # Require 3 consecutive substeps (3 ms) over threshold to ignore 1-step solver transients
            if squeeze >= st.spec.fracture_squeeze_n:
                self._over_squeeze[idx] += 1
            else:
                self._over_squeeze[idx] = 0

            if impact >= st.spec.fracture_impact_n:
                self._over_impact[idx] += 1
            else:
                self._over_impact[idx] = 0

            reason = ""
            if self._over_squeeze[idx] >= 3:
                reason = f"squeezed ({squeeze:.2f}N > {st.spec.fracture_squeeze_n:.2f}N)"
            elif self._over_impact[idx] >= 3:
                reason = f"impact ({impact:.2f}N > {st.spec.fracture_impact_n:.2f}N)"

            if reason:
                st.broken = True
                st.break_reason = reason
                st.break_time_s = float(self.d.time)
                # SNAP THE WELD!
                self.d.eq_active[st.eq_id] = 0
                # Tiny fracture separation impulse along local x axis so the break is physically visible
                Ra = self.d.xmat[st.body_a_id].reshape(3, 3)
                sep_dir = Ra[:, 0]
                ja = self.m.body_jntadr[st.body_a_id]
                jb = self.m.body_jntadr[st.body_b_id]
                da = self.m.jnt_dofadr[ja]
                db = self.m.jnt_dofadr[jb]
                self.d.qvel[da:da + 3] -= 0.04 * sep_dir
                self.d.qvel[db:db + 3] += 0.04 * sep_dir
                self.d.qvel[da + 3:da + 6] += np.array([0.0, -1.5, 0.5])
                self.d.qvel[db + 3:db + 6] += np.array([0.0, +1.5, -0.5])
                if self.rewards is not None:
                    self.rewards.add(self.d.time, f"BREAK {st.spec.name}: {reason}", -st.spec.break_penalty)
                if self.on_break is not None:
                    self.on_break(st)
                newly_broken.append(st)

        return newly_broken
