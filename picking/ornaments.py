"""Procedural physically-calibrated Christmas ornaments ("ozdoby choinkowe") and arbitrary objects for MuJoCo.

Every object is built from analytic collision primitives (preserving concavities like stars, candy canes, and bells),
scaled to fit the SO-101 parallel-jaw gripper (~55-60 mm max usable pad opening), with realistic mass and friction.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import mujoco
import numpy as np

from stacking.scene import CONTACT_SOLIMP, CONTACT_SOLREF


@dataclass
class OrnamentSpec:
    name: str
    kind: str
    spawn_z: float          # resting height of body origin above table_z
    approx_radius: float    # horizontal footprint radius (m) for collision-free spawning
    approx_height: float    # overall height (m)


def _quat_axis_angle(axis, angle_rad):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(angle_rad / 2.0)
    return [math.cos(angle_rad / 2.0), axis[0] * s, axis[1] * s, axis[2] * s]


def _add_col_geom(body, name, gtype, size, pos=(0, 0, 0), quat=(1, 0, 0, 0),
                  rgba=(0.8, 0.2, 0.2, 1.0), density=400.0, friction=(0.5, 0.008, 0.0002),
                  fromto=None):
    g = body.add_geom()
    g.name = name
    g.type = gtype
    g.size = list(size)
    if fromto is not None:
        g.fromto = list(fromto)
    else:
        g.pos = list(pos)
        g.quat = list(quat)
    g.rgba = list(rgba)
    g.density = float(density)
    g.contype = 1
    g.conaffinity = 1
    g.condim = 4
    g.friction = list(friction)
    g.solref = CONTACT_SOLREF
    g.solimp = CONTACT_SOLIMP
    g.group = 0
    return g


def _add_vis_geom(body, name, gtype, size, pos=(0, 0, 0), quat=(1, 0, 0, 0),
                  rgba=(0.95, 0.85, 0.2, 1.0), fromto=None):
    g = body.add_geom()
    g.name = name
    g.type = gtype
    g.size = list(size)
    if fromto is not None:
        g.fromto = list(fromto)
    else:
        g.pos = list(pos)
        g.quat = list(quat)
    g.rgba = list(rgba)
    g.density = 0.0
    g.mass = 0.0
    g.contype = 0
    g.conaffinity = 0
    g.group = 0
    return g


def add_ornament(worldbody, name: str, kind: str, pos_xy: tuple[float, float],
                 yaw: float = 0.0, rng: np.random.Generator | None = None) -> OrnamentSpec:
    """Add a free-floating ornament (or arbitrary object) body to `worldbody`."""
    rng = rng or np.random.default_rng(0)
    b = worldbody.add_body()
    b.name = name
    q_yaw = _quat_axis_angle([0, 0, 1], yaw)

    if kind.startswith("bauble"):
        # Bombka: sphere + metallic crown cap + hanging loop + subtle flat resting facet (thin bottom ring)
        # Real glossy baubles sit on the table with slightly lower friction (0.42) and ~12-16 g mass.
        palette = {
            "bauble_red": [0.85, 0.08, 0.10, 1.0],
            "bauble_gold": [0.92, 0.72, 0.14, 1.0],
            "bauble_blue": [0.12, 0.32, 0.85, 1.0],
        }
        rgba = palette.get(kind, [0.85, 0.1, 0.12, 1.0])
        r = float(rng.uniform(0.0155, 0.0175))   # 31-35 mm diameter (fits comfortably in 55 mm jaw)
        spawn_z = r + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        # Slight high-friction elastomer-like rolling damping via spin/roll friction so it doesn't skate forever
        _add_col_geom(b, f"{name}_sphere", mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0],
                      rgba=rgba, density=550.0, friction=(0.45, 0.015, 0.001))
        # Metallic crown cap on top
        cap_r, cap_h = 0.0055, 0.004
        _add_col_geom(b, f"{name}_cap", mujoco.mjtGeom.mjGEOM_CYLINDER, [cap_r, cap_h, 0],
                      pos=[0, 0, r + cap_h * 0.6], rgba=[0.85, 0.75, 0.30, 1.0],
                      density=900.0, friction=(0.5, 0.01, 0.0005))
        # Tiny visual stripe & loop
        _add_vis_geom(b, f"{name}_band", mujoco.mjtGeom.mjGEOM_CYLINDER, [r * 1.005, 0.0022, 0],
                      rgba=[0.96, 0.85, 0.35, 1.0])
        _add_vis_geom(b, f"{name}_loop", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.0012, 0, 0],
                      fromto=[-0.003, 0, r + 0.007, 0.003, 0, r + 0.007], rgba=[0.9, 0.8, 0.3, 1.0])
        return OrnamentSpec(name, kind, spawn_z, r + 0.005, 2 * r + 0.009)

    if kind == "star":
        # Gwiazdka: 5-pointed star (non-convex composite of 5 rotated box arms lying flat)
        hz = 0.0075          # 15 mm thick
        arm_len = 0.022      # half-length from center to tip (~44 mm tip-to-tip)
        arm_w = 0.0055       # arm half-width (11 mm)
        spawn_z = hz + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        gold = [0.95, 0.78, 0.16, 1.0]
        # Central hub
        _add_col_geom(b, f"{name}_hub", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.010, hz, 0],
                      rgba=gold, density=550.0, friction=(0.55, 0.008, 0.0002))
        for k in range(5):
            ang = 2.0 * math.pi * k / 5.0
            cx = 0.012 * math.cos(ang)
            cy = 0.012 * math.sin(ang)
            _add_col_geom(b, f"{name}_arm{k}", mujoco.mjtGeom.mjGEOM_BOX, [0.011, arm_w, hz],
                          pos=[cx, cy, 0], quat=_quat_axis_angle([0, 0, 1], ang),
                          rgba=gold, density=550.0, friction=(0.55, 0.008, 0.0002))
        return OrnamentSpec(name, kind, spawn_z, arm_len + 0.004, 2 * hz)

    if kind == "bell":
        # Dzwonek: tapered golden bell (3 stacked cylinders + clapper + loop)
        h1, h2, h3 = 0.006, 0.008, 0.006
        r1, r2, r3 = 0.0155, 0.012, 0.0085
        spawn_z = h1 + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        brass = [0.90, 0.72, 0.20, 1.0]
        _add_col_geom(b, f"{name}_skirt", mujoco.mjtGeom.mjGEOM_CYLINDER, [r1, h1, 0],
                      pos=[0, 0, 0], rgba=brass, density=650.0, friction=(0.50, 0.008, 0.0002))
        _add_col_geom(b, f"{name}_body", mujoco.mjtGeom.mjGEOM_CYLINDER, [r2, h2, 0],
                      pos=[0, 0, h1 + h2], rgba=brass, density=600.0, friction=(0.50, 0.008, 0.0002))
        _add_col_geom(b, f"{name}_crown", mujoco.mjtGeom.mjGEOM_CYLINDER, [r3, h3, 0],
                      pos=[0, 0, h1 + 2 * h2 + h3], rgba=brass, density=500.0, friction=(0.50, 0.008, 0.0002))
        _add_vis_geom(b, f"{name}_ribbon", mujoco.mjtGeom.mjGEOM_CYLINDER, [r3 + 0.002, 0.002, 0],
                      pos=[0, 0, h1 + 2 * h2 + 2 * h3], rgba=[0.85, 0.10, 0.12, 1.0])
        total_h = 2 * (h1 + h2 + h3)
        return OrnamentSpec(name, kind, spawn_z, r1 + 0.004, total_h)

    if kind == "tree":
        # Choinka: miniature Christmas tree (trunk + 3 tapered green tiers + star topper)
        h_tr = 0.005
        spawn_z = h_tr + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        brown = [0.45, 0.26, 0.12, 1.0]
        green1 = [0.10, 0.45, 0.16, 1.0]
        green2 = [0.12, 0.54, 0.18, 1.0]
        green3 = [0.16, 0.62, 0.22, 1.0]
        _add_col_geom(b, f"{name}_trunk", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.009, h_tr, 0],
                      pos=[0, 0, 0], rgba=brown, density=750.0, friction=(0.6, 0.008, 0.0002))
        _add_col_geom(b, f"{name}_tier1", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.015, 0.006, 0],
                      pos=[0, 0, h_tr + 0.006], rgba=green1, density=550.0, friction=(0.6, 0.008, 0.0002))
        _add_col_geom(b, f"{name}_tier2", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0115, 0.006, 0],
                      pos=[0, 0, h_tr + 0.018], rgba=green2, density=500.0, friction=(0.6, 0.008, 0.0002))
        _add_col_geom(b, f"{name}_tier3", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0075, 0.0055, 0],
                      pos=[0, 0, h_tr + 0.0295], rgba=green3, density=450.0, friction=(0.6, 0.008, 0.0002))
        _add_vis_geom(b, f"{name}_topper", mujoco.mjtGeom.mjGEOM_SPHERE, [0.0038, 0, 0],
                      pos=[0, 0, h_tr + 0.037], rgba=[0.98, 0.84, 0.18, 1.0])
        return OrnamentSpec(name, kind, spawn_z, 0.018, 0.044)

    if kind == "gift":
        # Prezencik: wrapped mini present box with ribbon cross & bow
        hx, hy, hz = 0.0135, 0.0135, 0.0125   # 27 x 27 x 25 mm
        spawn_z = hz + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        _add_col_geom(b, f"{name}_box", mujoco.mjtGeom.mjGEOM_BOX, [hx, hy, hz],
                      rgba=[0.78, 0.10, 0.18, 1.0], density=520.0, friction=(0.55, 0.008, 0.0002))
        gold = [0.96, 0.82, 0.22, 1.0]
        _add_vis_geom(b, f"{name}_ribx", mujoco.mjtGeom.mjGEOM_BOX, [hx + 0.0005, 0.0025, hz + 0.0005], rgba=gold)
        _add_vis_geom(b, f"{name}_riby", mujoco.mjtGeom.mjGEOM_BOX, [0.0025, hy + 0.0005, hz + 0.0005], rgba=gold)
        _add_vis_geom(b, f"{name}_bow", mujoco.mjtGeom.mjGEOM_SPHERE, [0.004, 0, 0], pos=[0, 0, hz + 0.0025], rgba=gold)
        return OrnamentSpec(name, kind, spawn_z, 0.021, 2 * hz + 0.005)

    if kind == "candy_cane":
        # Laska cukrowa: non-convex J-shaped candy cane lying flat on the table (4 capsules)
        r = 0.0068   # 13.6 mm thick
        spawn_z = r + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        red = [0.88, 0.10, 0.12, 1.0]
        white = [0.96, 0.96, 0.95, 1.0]
        _add_col_geom(b, f"{name}_s1", mujoco.mjtGeom.mjGEOM_CAPSULE, [r, 0, 0],
                      fromto=[-0.028, 0.0, 0.0, 0.002, 0.0, 0.0], rgba=white, density=600.0, friction=(0.55, 0.01, 0.0003))
        _add_col_geom(b, f"{name}_s2", mujoco.mjtGeom.mjGEOM_CAPSULE, [r, 0, 0],
                      fromto=[0.002, 0.0, 0.0, 0.022, 0.0, 0.0], rgba=red, density=600.0, friction=(0.55, 0.01, 0.0003))
        _add_col_geom(b, f"{name}_h1", mujoco.mjtGeom.mjGEOM_CAPSULE, [r, 0, 0],
                      fromto=[0.022, 0.0, 0.0, 0.028, 0.013, 0.0], rgba=white, density=600.0, friction=(0.55, 0.01, 0.0003))
        _add_col_geom(b, f"{name}_h2", mujoco.mjtGeom.mjGEOM_CAPSULE, [r, 0, 0],
                      fromto=[0.028, 0.013, 0.0, 0.017, 0.020, 0.0], rgba=red, density=600.0, friction=(0.55, 0.01, 0.0003))
        return OrnamentSpec(name, kind, spawn_z, 0.036, 2 * r)

    if kind == "pinecone":
        # Szyszka: matte brown pinecone (analytic capsule + tiered cylinders — avoids MuJoCo ellipsoid GJK spikes!)
        r_mid = 0.0120
        spawn_z = r_mid + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        brown1 = [0.46, 0.28, 0.14, 1.0]
        brown2 = [0.36, 0.20, 0.09, 1.0]
        _add_col_geom(b, f"{name}_core", mujoco.mjtGeom.mjGEOM_CAPSULE, [r_mid, 0, 0],
                      fromto=[-0.007, 0.0, 0.0, 0.007, 0.0, 0.0],
                      rgba=brown1, density=520.0, friction=(0.72, 0.025, 0.004))
        _add_vis_geom(b, f"{name}_ring1", mujoco.mjtGeom.mjGEOM_CYLINDER, [r_mid * 0.98, 0.003, 0],
                      pos=[-0.006, 0, 0], quat=_quat_axis_angle([0, 1, 0], math.pi / 2), rgba=brown2)
        _add_vis_geom(b, f"{name}_ring2", mujoco.mjtGeom.mjGEOM_CYLINDER, [r_mid * 0.98, 0.003, 0],
                      pos=[0.006, 0, 0], quat=_quat_axis_angle([0, 1, 0], math.pi / 2), rgba=brown2)
        return OrnamentSpec(name, kind, spawn_z, 0.022, 2 * r_mid)

    if kind == "snowman":
        # Bałwanek: stacked snow spheres + flat base + tiny top hat
        r_bot, r_top = 0.0135, 0.0095
        spawn_z = r_bot + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        snow = [0.95, 0.96, 0.98, 1.0]
        # Flat base disk so snowman stands upright cleanly
        _add_col_geom(b, f"{name}_base", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.011, 0.003, 0],
                      pos=[0, 0, -r_bot + 0.003], rgba=snow, density=950.0, friction=(0.6, 0.01, 0.0003))
        _add_col_geom(b, f"{name}_belly", mujoco.mjtGeom.mjGEOM_SPHERE, [r_bot, 0, 0],
                      pos=[0, 0, 0], rgba=snow, density=550.0, friction=(0.55, 0.01, 0.0003))
        _add_col_geom(b, f"{name}_head", mujoco.mjtGeom.mjGEOM_SPHERE, [r_top, 0, 0],
                      pos=[0, 0, r_bot + r_top * 0.72], rgba=snow, density=450.0, friction=(0.55, 0.01, 0.0003))
        _add_col_geom(b, f"{name}_hat", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0065, 0.0045, 0],
                      pos=[0, 0, r_bot + r_top * 1.55], rgba=[0.12, 0.12, 0.15, 1.0],
                      density=400.0, friction=(0.55, 0.01, 0.0003))
        _add_vis_geom(b, f"{name}_scarf", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.009, 0.002, 0],
                      pos=[0, 0, r_bot * 0.92], rgba=[0.85, 0.10, 0.12, 1.0])
        _add_vis_geom(b, f"{name}_nose", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.0014, 0, 0],
                      fromto=[r_top * 0.85, 0, r_bot + r_top * 0.72, r_top * 1.35, 0, r_bot + r_top * 0.72],
                      rgba=[0.95, 0.45, 0.05, 1.0])
        return OrnamentSpec(name, kind, spawn_z, r_bot + 0.004, 0.044)

    if kind == "random_l":
        # Arbitrary non-convex L-shaped object (generalization test)
        w = float(rng.uniform(0.007, 0.010))
        hz = float(rng.uniform(0.007, 0.011))
        l1 = float(rng.uniform(0.018, 0.026))
        l2 = float(rng.uniform(0.014, 0.022))
        rgba = [float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.2, 0.9)), 1.0]
        spawn_z = hz + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        _add_col_geom(b, f"{name}_leg1", mujoco.mjtGeom.mjGEOM_BOX, [l1, w, hz],
                      pos=[0, 0, 0], rgba=rgba, density=550.0, friction=(0.55, 0.008, 0.0002))
        _add_col_geom(b, f"{name}_leg2", mujoco.mjtGeom.mjGEOM_BOX, [w, l2, hz],
                      pos=[l1 - w, l2, 0], rgba=rgba, density=550.0, friction=(0.55, 0.008, 0.0002))
        return OrnamentSpec(name, kind, spawn_z, max(l1, l2) + 0.01, 2 * hz)

    # Default: arbitrary procedural cylinder/box
    if kind == "random_cyl":
        r = float(rng.uniform(0.009, 0.016))
        hz = float(rng.uniform(0.010, 0.018))
        rgba = [float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.2, 0.9)), 1.0]
        spawn_z = hz + 0.001
        b.pos = [pos_xy[0], pos_xy[1], spawn_z]
        b.quat = q_yaw
        b.add_freejoint().name = f"{name}_free"
        _add_col_geom(b, f"{name}_cyl", mujoco.mjtGeom.mjGEOM_CYLINDER, [r, hz, 0],
                      rgba=rgba, density=550.0, friction=(0.55, 0.008, 0.0002))
        return OrnamentSpec(name, kind, spawn_z, r + 0.004, 2 * hz)

    # Fallback: arbitrary box
    hx = float(rng.uniform(0.014, 0.028))
    hy = float(rng.uniform(0.009, 0.016))
    hz = float(rng.uniform(0.007, 0.014))
    rgba = [float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.2, 0.9)), float(rng.uniform(0.2, 0.9)), 1.0]
    spawn_z = hz + 0.001
    b.pos = [pos_xy[0], pos_xy[1], spawn_z]
    b.quat = q_yaw
    b.add_freejoint().name = f"{name}_free"
    _add_col_geom(b, f"{name}_box", mujoco.mjtGeom.mjGEOM_BOX, [hx, hy, hz],
                  rgba=rgba, density=550.0, friction=(0.55, 0.008, 0.0002))
    return OrnamentSpec(name, kind, spawn_z, math.hypot(hx, hy) + 0.004, 2 * hz)


ORNAMENT_CATALOG = [
    "bauble_red",
    "star",
    "tree",
    "gift",
    "bell",
    "candy_cane",
    "pinecone",
    "snowman",
    "bauble_gold",
    "bauble_blue",
]

GENERAL_CATALOG = [
    "random_l",
    "random_cyl",
    "random_box",
]


def add_storage_box(worldbody, center_xy=(0.185, 0.115), inner_xy=(0.105, 0.105),
                    wall_h=0.036, wall_t=0.006, floor_t=0.004):
    """Add an open-top festive storage box (5 separate collision boxes — hollow interior!)."""
    cx, cy = center_xy
    ix, iy = inner_xy
    box_body = worldbody.add_body()
    box_body.name = "storage_box"
    box_body.mocap = True
    box_body.pos = [cx, cy, 0.0]

    cardboard = [0.62, 0.44, 0.28, 1.0]
    rim_accent = [0.76, 0.16, 0.18, 1.0]

    def wall(wname, pos, half_size, rgba=cardboard):
        g = box_body.add_geom()
        g.name = wname
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = list(pos)
        g.size = list(half_size)
        g.rgba = list(rgba)
        g.contype = 1
        g.conaffinity = 1 | 2  # collides with ornaments (1) and arm links (2)
        g.condim = 4
        g.friction = [0.6, 0.008, 0.0002]
        g.solref = CONTACT_SOLREF
        g.solimp = CONTACT_SOLIMP
        g.group = 0

    ox = ix / 2.0 + wall_t / 2.0
    oy = iy / 2.0 + wall_t / 2.0
    # Floor
    wall("box_floor", [0.0, 0.0, floor_t / 2.0], [ix / 2.0 + wall_t, iy / 2.0 + wall_t, floor_t / 2.0],
         rgba=[0.52, 0.36, 0.22, 1.0])
    # +X / -X walls
    wall("box_wall_px", [ox, 0.0, floor_t + wall_h / 2.0], [wall_t / 2.0, iy / 2.0 + wall_t, wall_h / 2.0])
    wall("box_wall_nx", [-ox, 0.0, floor_t + wall_h / 2.0], [wall_t / 2.0, iy / 2.0 + wall_t, wall_h / 2.0])
    # +Y / -Y walls
    wall("box_wall_py", [0.0, oy, floor_t + wall_h / 2.0], [ix / 2.0, wall_t / 2.0, wall_h / 2.0])
    wall("box_wall_ny", [0.0, -oy, floor_t + wall_h / 2.0], [ix / 2.0, wall_t / 2.0, wall_h / 2.0])
    # Subtle red festive rim strips (visual only, flush on top of walls)
    for rname, pos, hs in [
        ("box_rim_px", [ox, 0.0, floor_t + wall_h + 0.0006], [wall_t / 2.0, iy / 2.0 + wall_t, 0.0006]),
        ("box_rim_nx", [-ox, 0.0, floor_t + wall_h + 0.0006], [wall_t / 2.0, iy / 2.0 + wall_t, 0.0006]),
        ("box_rim_py", [0.0, oy, floor_t + wall_h + 0.0006], [ix / 2.0, wall_t / 2.0, 0.0006]),
        ("box_rim_ny", [0.0, -oy, floor_t + wall_h + 0.0006], [ix / 2.0, wall_t / 2.0, 0.0006]),
    ]:
        _add_vis_geom(box_body, rname, mujoco.mjtGeom.mjGEOM_BOX, hs, pos=pos, rgba=rim_accent)

    return dict(
        center_xy=np.array(center_xy, float),
        inner_xy=np.array(inner_xy, float),
        outer_xy=np.array([ix + 2 * wall_t, iy + 2 * wall_t], float),
        wall_h=float(wall_h),
        floor_z=float(floor_t),
        rim_z=float(floor_t + wall_h),
    )
