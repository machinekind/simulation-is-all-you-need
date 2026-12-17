"""Zero-recompile v3 MuJoCo Clutter Template: 38 zero-overlap GSO 3D household scans + 4 procedural non-convex slots.

Designed for 512-world H100 MuJoCo Warp training of part-level (rim, handle, tab, neck) grasping in dense
4-10 object clutter with wider zip-tie camera mount randomization (+-22 mm, +-9 deg, +-4 deg FOV) and
randomized storage boxes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np

from stacking.scene import (
    ARMATURE,
    CONTACT_SOLIMP,
    CONTACT_SOLREF,
    FIXED_PAD,
    JOINTS,
    JOINT_DAMPING,
    MOVING_PAD,
    PALM,
    SERVO_KP,
    SERVO_KV,
    SERVO_TORQUE,
    GRIP_KP,
    GRIP_TORQUE,
    TCP_IN_GRIPPER,
    WRIST_MOUNT_IN_GRIPPER,
    _box,
    _jaw_frame_in_gripper,
    calibrated_limits,
    mj_camera_quat,
    wrist_camera_nominal,
)
from .. import URDF
from .assets_v3 import GSO_POOL_DIR, load_gso_manifest
from .template import (
    BOX_WALL_NAMES,
    WARP_MODEL_FIELDS,
    _geom_bounds,
    _hide_geom,
    _quat_mul,
    _quat_z,
    _rotvec_quat,
    _set_geom,
)


def _set_inertia_box(m: mujoco.MjModel, bid: int, mass: float, half_xyz, ipos=(0.0, 0.0, 0.0)):
    hx, hy, hz = [max(0.008, float(v)) for v in half_xyz]
    mass = float(mass)
    iner = np.maximum(np.array([
        (mass / 3.0) * (hy * hy + hz * hz),
        (mass / 3.0) * (hx * hx + hz * hz),
        (mass / 3.0) * (hx * hx + hy * hy),
    ], dtype=np.float64), 8.0e-6)
    m.body_mass[bid] = mass
    m.body_ipos[bid] = np.asarray(ipos, dtype=np.float64)
    m.body_inertia[bid] = iner
    m.body_invweight0[bid, 0] = 1.0 / mass
    m.body_invweight0[bid, 1] = float(np.mean(1.0 / iner))
    j0 = int(m.body_jntadr[bid])
    if j0 >= 0:
        da = int(m.jnt_dofadr[j0])
        m.dof_invweight0[da:da + 3] = 1.0 / mass
        m.dof_invweight0[da + 3:da + 6] = 1.0 / iner

N_PROC_SLOTS = 4
N_PROC_PARTS = 4  # up to 4 primitive geoms per procedural non-convex object (hollow frame, U/L/T, tabbed plate)


@dataclass
class ClutterTemplateIds:
    n_gso: int
    gso_bodies: list[int]
    gso_jnts: list[int]
    gso_qadrs: list[int]
    gso_dadrs: list[int]
    gso_vis_geoms: list[int]
    gso_col_geoms: list[list[int]]
    gso_train_idx: list[int]
    gso_eval_idx: list[int]
    gso_manifest: list[dict]

    n_proc: int
    proc_bodies: list[int]
    proc_jnts: list[int]
    proc_qadrs: list[int]
    proc_dadrs: list[int]
    proc_geoms: list[list[list[int]]]  # [slot][part][0:box, 1:cyl]

    all_bodies: list[int]              # gso_bodies + proc_bodies
    all_qadrs: list[int]
    all_dadrs: list[int]

    box_body: int
    box_mocap: int
    box_floor: int
    box_walls: list[int]
    table_geom: int
    fixed_pad: int
    moving_pad: int
    fixed_pads: list[int]
    moving_pads: list[int]
    palm_geom: int
    gripper_body: int
    tcp_site: int
    orbbec_cam: int
    overview_cam: int
    qadr_arm: np.ndarray
    dadr_arm: np.ndarray


@dataclass
class ClutterEpisodeMeta:
    active_obj_ids: list[int]          # indices into ids.all_bodies (len 4..10)
    target_obj_idx: int                # index into ids.all_bodies
    target_body_id: int                # MuJoCo body id
    target_qadr: int
    target_name: str
    # Target local grasp affordance in target body's local frame (tracks object motion dynamically!)
    grasp_p_loc: np.ndarray            # (3,) local grasp point (xy + z_tcp)
    grasp_yaw_loc: float               # local tool yaw (rad)
    grasp_width: float                 # pinch width (m)
    grasp_h_loc: float                 # local surface height at pinch (m)
    grasp_sym: bool                    # True if rotationally symmetric pinch
    grasp_p_world0: np.ndarray         # (3,) initial world grasp point
    grasp_yaw_world0: float            # initial world tool yaw
    # Box & camera metadata
    box_center_xy: np.ndarray
    box_yaw: float
    box_inner_xy: np.ndarray
    box_rim_z: float
    box_shape: str
    cam_err_t: np.ndarray
    cam_err_rot_deg: np.ndarray
    # Per-episode real-hardware dynamics randomization
    arm_alpha: float                   # EMA servo responsiveness [0.58, 1.0]
    grip_alpha: float                  # EMA jaw closing responsiveness [0.50, 1.0]


def _set_proc_part(m: mujoco.MjModel, pair_gids: list[int], kind: str, size, pos, quat=(1, 0, 0, 0),
                   rgba=(0.5, 0.5, 0.5, 1.0), friction=(0.55, 0.012, 0.0005)):
    """Configure one procedural part (pair of [box_gid, cyl_gid]), tucking unused primitive safely inside body."""
    b_gid, c_gid = pair_gids[0], pair_gids[1]
    if kind == "box":
        _set_geom(m, b_gid, size, pos=pos, quat=quat, rgba=rgba, friction=friction)
        _hide_geom(m, c_gid, pos=(0.0, 0.0, 0.012))
    elif kind == "cyl":
        _set_geom(m, c_gid, size, pos=pos, quat=quat, rgba=rgba, friction=friction)
        _hide_geom(m, b_gid, pos=(0.0, 0.0, 0.012))
    else:
        _hide_geom(m, b_gid, pos=(0.0, 0.0, 0.012))
        _hide_geom(m, c_gid, pos=(0.0, 0.0, 0.012))


def _configure_procedural_shape(
    m: mujoco.MjModel,
    ids: ClutterTemplateIds,
    pslot: int,
    rng: np.random.Generator,
    mode: str = "train",
) -> tuple[str, float, list[dict]]:
    """Mutate procedural slot `pslot` into a non-convex multi-part shape & return (kind, radius_xy, grasps)."""
    bid = ids.proc_bodies[pslot]
    pairs = ids.proc_geoms[pslot]
    # Realistic smooth plastic/wood tabletop object friction (never sticky Velcro!)
    fric_slide = float(rng.uniform(0.22, 0.48))
    fric = (fric_slide, float(rng.uniform(0.0010, 0.0035)), 0.00015)
    rgba = tuple(rng.uniform(0.20, 0.88, 3).tolist()) + (1.0,)

    # All procedural shapes are abstract geometric primitives (NO specific toy copies!)
    # Includes flat/low 9-15 mm geometries & asymmetric wedges so the policy learns opposite-side antipodal grasping!
    families = [
        "hollow_frame",    # 4 walls enclosing a hollow hole -> rim grasping!
        "tabbed_plate",    # wide flat base + raised central/offset tab -> tab grasping!
        "u_channel",       # 3-wall U-shape -> rim/bar grasping!
        "l_bracket",       # asymmetric L-bar -> corner/limb grasping!
        "t_bar",           # T-shaped bar -> stem/crossbar grasping!
        "stepped_block",   # wide base + narrower upper tier -> top-ridge grasping!
        "rolling_bar",     # horizontal smooth cylinder -> rolling grasp!
        "compact_prism",   # irregular asymmetric compact block
        "flat_bar",        # low 9-15 mm flat elongated prism (tests deep accurate descent!)
        "flat_step_disc",  # wide flat 9-14 mm base with central narrow ridge (tests low-profile tab grasp!)
    ]
    kind = str(rng.choice(families))
    grasps: list[dict] = []

    for p in range(N_PROC_PARTS):
        _set_proc_part(m, pairs[p], "none", [1e-4, 1e-4, 1e-4], [0, 0, 0])

    if kind == "hollow_frame":
        # Square/rect hollow frame: outer 6.4-8.8 cm, wall thickness 1.0-1.9 cm, height 1.6-3.2 cm
        ox = float(rng.uniform(0.032, 0.044))
        oy = float(rng.uniform(0.030, 0.042))
        wt = float(rng.uniform(0.0055, 0.0095))  # half-thickness -> wall width 11-19 mm
        hz = float(rng.uniform(0.008, 0.016))
        _set_proc_part(m, pairs[0], "box", [ox, wt, hz], [0.0, oy - wt, hz], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[1], "box", [ox, wt, hz], [0.0, -(oy - wt), hz], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[2], "box", [wt, oy - 2 * wt, hz], [ox - wt, 0.0, hz], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[3], "box", [wt, oy - 2 * wt, hz], [-(ox - wt), 0.0, hz], rgba=rgba, friction=fric)
        _set_inertia_box(m, bid, float(rng.uniform(0.022, 0.048)), [ox, oy, hz], ipos=[0, 0, hz])
        w_wall = 2.0 * wt
        h_tot = 2.0 * hz
        z_g = 0.014 if h_tot <= 0.024 else float(np.clip(h_tot - 0.010, 0.014, 0.028))
        grasps = [
            {"xy": [0.0, oy - wt], "z_tcp": z_g, "yaw": 0.0, "width": w_wall, "h_local": h_tot},
            {"xy": [0.0, -(oy - wt)], "z_tcp": z_g, "yaw": 0.0, "width": w_wall, "h_local": h_tot},
            {"xy": [ox - wt, 0.0], "z_tcp": z_g, "yaw": 0.5 * math.pi, "width": w_wall, "h_local": h_tot},
            {"xy": [-(ox - wt), 0.0], "z_tcp": z_g, "yaw": 0.5 * math.pi, "width": w_wall, "h_local": h_tot},
        ]
        rad = math.hypot(ox, oy)

    elif kind == "tabbed_plate":
        # Wide thin base (6.2-8.2 cm, 6-9 mm thick) with raised graspable central/offset tab (12-26 mm wide, 18-34 mm tall!)
        bx = float(rng.uniform(0.031, 0.041))
        by = float(rng.uniform(0.028, 0.038))
        bh = float(rng.uniform(0.003, 0.0045))
        tx = float(rng.uniform(0.012, 0.022))
        ty = float(rng.uniform(0.006, 0.013))  # tab width 12-26 mm
        th = float(rng.uniform(0.009, 0.016))
        off_x = float(rng.uniform(-0.008, 0.008))
        off_y = float(rng.uniform(-0.006, 0.006))
        _set_proc_part(m, pairs[0], "box", [bx, by, bh], [0.0, 0.0, bh], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[1], "box", [tx, ty, th], [off_x, off_y, 2.0 * bh + th], rgba=rgba, friction=fric)
        _set_inertia_box(m, bid, float(rng.uniform(0.024, 0.052)), [bx, by, bh + th], ipos=[off_x * 0.3, off_y * 0.3, bh + 0.4 * th])
        h_tot = 2.0 * (bh + th)
        # Keep pads ABOVE the wide thin base (pad bottom >= 2*bh + 2 mm -> z_tcp >= 2*bh + 11.5 mm)!
        z_g = float(np.clip(2.0 * bh + th + 0.005, 2.0 * bh + 0.0115, h_tot - 0.004))
        grasps = [
            {"xy": [off_x, off_y], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * ty, "h_local": h_tot},
        ]
        if 2.0 * tx <= 0.042:
            grasps.append({"xy": [off_x, off_y], "z_tcp": z_g, "yaw": 0.5 * math.pi, "width": 2.0 * tx, "h_local": h_tot})
        rad = math.hypot(bx, by)

    elif kind == "u_channel":
        ox = float(rng.uniform(0.030, 0.042))
        oy = float(rng.uniform(0.028, 0.040))
        wt = float(rng.uniform(0.006, 0.010))
        hz = float(rng.uniform(0.009, 0.018))
        _set_proc_part(m, pairs[0], "box", [ox, wt, hz], [0.0, oy - wt, hz], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[1], "box", [ox, wt, hz], [0.0, -(oy - wt), hz], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[2], "box", [wt, oy - 2 * wt, hz], [-(ox - wt), 0.0, hz], rgba=rgba, friction=fric)
        _set_inertia_box(m, bid, float(rng.uniform(0.022, 0.048)), [ox, oy, hz], ipos=[-0.15 * ox, 0.0, hz])
        h_tot = 2.0 * hz
        z_g = 0.014 if h_tot <= 0.024 else float(np.clip(h_tot - 0.010, 0.014, 0.028))
        grasps = [
            {"xy": [0.0, oy - wt], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * wt, "h_local": h_tot},
            {"xy": [0.0, -(oy - wt)], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * wt, "h_local": h_tot},
            {"xy": [-(ox - wt), 0.0], "z_tcp": z_g, "yaw": 0.5 * math.pi, "width": 2.0 * wt, "h_local": h_tot},
        ]
        rad = math.hypot(ox, oy)

    elif kind == "l_bracket":
        la = float(rng.uniform(0.028, 0.045))
        lb = float(rng.uniform(0.022, 0.036))
        wt = float(rng.uniform(0.0065, 0.0115))
        hz = float(rng.uniform(0.008, 0.016))
        _set_proc_part(m, pairs[0], "box", [la, wt, hz], [0.0, -lb * 0.4, hz], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[1], "box", [wt, lb, hz], [-(la - wt), lb * 0.4 - wt, hz], rgba=rgba, friction=fric)
        _set_inertia_box(m, bid, float(rng.uniform(0.020, 0.044)), [la, lb, hz], ipos=[-0.25 * la, 0.0, hz])
        h_tot = 2.0 * hz
        z_g = 0.014 if h_tot <= 0.024 else float(np.clip(h_tot - 0.010, 0.014, 0.026))
        grasps = [
            {"xy": [0.15 * la, -lb * 0.4], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * wt, "h_local": h_tot},
            {"xy": [-(la - wt), 0.35 * lb], "z_tcp": z_g, "yaw": 0.5 * math.pi, "width": 2.0 * wt, "h_local": h_tot},
        ]
        rad = math.hypot(la, lb)

    elif kind == "t_bar":
        stem_l = float(rng.uniform(0.026, 0.042))
        cross_l = float(rng.uniform(0.024, 0.038))
        wt = float(rng.uniform(0.0065, 0.012))
        hz = float(rng.uniform(0.008, 0.016))
        _set_proc_part(m, pairs[0], "box", [stem_l, wt, hz], [0.0, 0.0, hz], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[1], "box", [wt, cross_l, hz], [stem_l - wt, 0.0, hz], rgba=rgba, friction=fric)
        _set_inertia_box(m, bid, float(rng.uniform(0.020, 0.045)), [stem_l, cross_l, hz], ipos=[0.2 * stem_l, 0.0, hz])
        h_tot = 2.0 * hz
        z_g = 0.014 if h_tot <= 0.024 else float(np.clip(h_tot - 0.010, 0.014, 0.026))
        grasps = [
            {"xy": [-0.15 * stem_l, 0.0], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * wt, "h_local": h_tot},
            {"xy": [stem_l - wt, 0.5 * cross_l], "z_tcp": z_g, "yaw": 0.5 * math.pi, "width": 2.0 * wt, "h_local": h_tot},
            {"xy": [stem_l - wt, -0.5 * cross_l], "z_tcp": z_g, "yaw": 0.5 * math.pi, "width": 2.0 * wt, "h_local": h_tot},
        ]
        rad = math.hypot(stem_l, cross_l)

    elif kind == "stepped_block":
        bx = float(rng.uniform(0.022, 0.034))
        by = float(rng.uniform(0.016, 0.022))  # graspable lower tier OR upper ridge!
        bh = float(rng.uniform(0.007, 0.012))
        ux = float(rng.uniform(0.012, 0.022))
        uy = float(rng.uniform(0.007, 0.013))
        uh = float(rng.uniform(0.008, 0.014))
        _set_proc_part(m, pairs[0], "box", [bx, by, bh], [0.0, 0.0, bh], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[1], "box", [ux, uy, uh], [0.0, 0.0, 2.0 * bh + uh], rgba=rgba, friction=fric)
        _set_inertia_box(m, bid, float(rng.uniform(0.022, 0.050)), [bx, by, bh + uh], ipos=[0, 0, bh + 0.4 * uh])
        h_tot = 2.0 * (bh + uh)
        grasps = [
            {"xy": [0.0, 0.0], "z_tcp": float(2.0 * bh + uh), "yaw": 0.0, "width": 2.0 * uy, "h_local": h_tot},
            {"xy": [0.0, 0.0], "z_tcp": 0.0145, "yaw": 0.0, "width": 2.0 * by, "h_local": h_tot},
        ]
        rad = math.hypot(bx, by)

    elif kind == "rolling_bar":
        # Smooth horizontal cylinder (teaches trapping rolling shapes without knocking them away!)
        r_c = float(rng.uniform(0.011, 0.019))  # diameter 22-38 mm
        hl = float(rng.uniform(0.028, 0.048))   # length 5.6-9.6 cm
        q_lay = np.array([math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0])  # axis along X
        fric_roll = (float(rng.uniform(0.22, 0.42)), 0.0012, 0.00008)
        _set_proc_part(m, pairs[0], "cyl", [r_c, hl, 0.0], [0.0, 0.0, r_c], quat=q_lay, rgba=rgba, friction=fric_roll)
        _set_inertia_box(m, bid, float(rng.uniform(0.020, 0.050)), [hl, r_c, r_c], ipos=[0, 0, r_c])
        h_tot = 2.0 * r_c
        z_g = float(np.clip(r_c, 0.014, 0.022))
        grasps = [
            {"xy": [0.0, 0.0], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * r_c, "h_local": h_tot},
            {"xy": [0.35 * hl, 0.0], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * r_c, "h_local": h_tot},
            {"xy": [-0.35 * hl, 0.0], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * r_c, "h_local": h_tot},
        ]
        rad = math.hypot(hl, r_c)

    elif kind == "flat_bar":
        # Low 9-15 mm flat elongated prism (requires accurate z descent & flush opposite-side alignment!)
        hx = float(rng.uniform(0.024, 0.044))
        hy = float(rng.uniform(0.007, 0.016))
        hz = float(rng.uniform(0.0046, 0.0076))  # total height 9.2-15.2 mm!
        _set_proc_part(m, pairs[0], "box", [hx, hy, hz], [0.0, 0.0, hz], rgba=rgba, friction=fric)
        _set_inertia_box(m, bid, float(rng.uniform(0.015, 0.040)), [hx, hy, max(0.008, hz)], ipos=[0, 0, hz])
        h_tot = 2.0 * hz
        z_g = 0.0135
        grasps = [
            {"xy": [0.0, 0.0], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * hy, "h_local": h_tot},
            {"xy": [0.30 * hx, 0.0], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * hy, "h_local": h_tot},
            {"xy": [-0.30 * hx, 0.0], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * hy, "h_local": h_tot},
        ]
        rad = math.hypot(hx, hy)

    elif kind == "flat_step_disc":
        # Wide low 10-15 mm base with narrow upper ridge (teaches low-profile opposite-side ridge grasping!)
        r_b = float(rng.uniform(0.025, 0.036))
        bh = float(rng.uniform(0.0030, 0.0045))
        rx = float(rng.uniform(0.012, 0.022))
        ry = float(rng.uniform(0.0055, 0.0110))
        rh = float(rng.uniform(0.0035, 0.0065))  # total height 13-22 mm
        _set_proc_part(m, pairs[0], "cyl", [r_b, bh, 0.0], [0.0, 0.0, bh], rgba=rgba, friction=fric)
        _set_proc_part(m, pairs[1], "box", [rx, ry, rh], [0.0, 0.0, 2.0 * bh + rh], rgba=rgba, friction=fric)
        _set_inertia_box(m, bid, float(rng.uniform(0.020, 0.048)), [r_b, r_b, bh + rh], ipos=[0, 0, bh + 0.35 * rh])
        h_tot = 2.0 * (bh + rh)
        z_g = float(np.clip(2.0 * bh + rh + 0.004, 2.0 * bh + 0.0105, max(0.014, h_tot - 0.002)))
        grasps = [
            {"xy": [0.0, 0.0], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * ry, "h_local": h_tot},
        ]
        if 2.0 * rx <= 0.040:
            grasps.append({"xy": [0.0, 0.0], "z_tcp": z_g, "yaw": 0.5 * math.pi, "width": 2.0 * rx, "h_local": h_tot})
        rad = r_b

    else:  # compact_prism
        hx = float(rng.uniform(0.016, 0.036))
        hy = float(rng.uniform(0.008, 0.019))
        hz = float(rng.uniform(0.009, 0.022))
        _set_proc_part(m, pairs[0], "box", [hx, hy, hz], [0.0, 0.0, hz], rgba=rgba, friction=fric)
        _set_inertia_box(m, bid, float(rng.uniform(0.018, 0.048)), [hx, hy, hz], ipos=[0, 0, hz])
        h_tot = 2.0 * hz
        z_g = 0.014 if h_tot <= 0.024 else float(np.clip(0.45 * h_tot, 0.014, 0.026))
        grasps = [
            {"xy": [0.0, 0.0], "z_tcp": z_g, "yaw": 0.0, "width": 2.0 * hy, "h_local": h_tot},
        ]
        if 2.0 * hx <= 0.042:
            grasps.append({"xy": [0.0, 0.0], "z_tcp": z_g, "yaw": 0.5 * math.pi, "width": 2.0 * hx, "h_local": h_tot})
        rad = math.hypot(hx, hy)

    return kind, rad, grasps


def build_clutter_template(
    pool_dir: Path = GSO_POOL_DIR,
    timestep: float = 0.001,
    render_size: tuple[int, int] = (96, 96),
) -> tuple[mujoco.MjModel, ClutterTemplateIds]:
    """Compile the fixed-topology v3 MuJoCo template with 38 GSO scans + 4 procedural non-convex slots."""
    manifest = load_gso_manifest(pool_dir)
    gso_objs = manifest["objects"]
    n_gso = len(gso_objs)

    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.compiler.discardvisual = False
    spec.option.timestep = timestep
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    # impratio=3 (was 10): realistic Coulomb slip under stiff PLA friction instead of hyper-stiff Velcro!
    spec.option.impratio = 3
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.map.znear = 0.02
    spec.visual.map.zfar = 2.0
    spec.stat.extent = 1.0

    R_jg, p_jg = _jaw_frame_in_gripper()
    for b in spec.bodies:
        for g in b.geoms:
            if g.type != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if b.name in ("gripper_link", "moving_jaw_so101_v1_link"):
                g.contype, g.conaffinity = 4, 0
            elif b.name == "shoulder_link":
                g.contype, g.conaffinity = 0, 0
            else:
                g.contype, g.conaffinity = 2, 1
                g.solref, g.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
            g.group = 1
            if b.name == "base_link":
                g.conaffinity = 1 | 4

    lim = calibrated_limits()
    for j in spec.joints:
        if j.name in lim:
            j.range = list(lim[j.name])
        j.armature = ARMATURE
        # Real SO-101 gripper closes rapidly (~3 rad/s); lower viscous damping prevents molasses closing under torque limit!
        j.damping = [0.05, 0.0, 0.0] if j.name == "gripper" else [JOINT_DAMPING, 0.0, 0.0]

    gb = spec.body("gripper_link")
    jb = spec.body("moving_jaw_so101_v1_link")
    # Realistic stiff PLA jaw friction (NO sticky 0.95 rubber! MuJoCo combines via max(g1, g2)!)
    pad_kw = dict(contype=1, conaffinity=1, condim=4, friction=[0.30, 0.0020, 0.00015], group=3,
                  rgba=[0.9, 0.5, 0.1, 1], solref=CONTACT_SOLREF, solimp=CONTACT_SOLIMP)
    # Tapered 2-tier PLA jaw pads matching real SO-101 jaw geometry:
    # upper parallel grip face (y in [-7.5, +7.5] mm, z in [-97, -76] mm) + narrower tapered lower tip
    # (y in [-4.6, +4.6] mm, z in [-104/-105, -97] mm) keeping the exact inner face at x = +-7.9 mm!
    f_lo, f_hi = np.array(FIXED_PAD["lo"]), np.array(FIXED_PAD["hi"])
    _box(gb, "fixed_pad", [f_lo[0], -0.0075, -0.0970], [f_hi[0], 0.0075, f_hi[2]], **pad_kw)
    _box(gb, "fixed_pad_tip", [f_lo[0] + 0.0020, -0.0046, f_lo[2]], [f_hi[0], 0.0046, -0.0970], **pad_kw)
    _box(gb, "palm", PALM["lo"], PALM["hi"], **pad_kw)

    m_lo, m_hi = np.array(MOVING_PAD["lo"]), np.array(MOVING_PAD["hi"])
    q_jg = np.zeros(4)
    mujoco.mju_mat2Quat(q_jg, R_jg.T.reshape(-1))
    for pname, lo_p, hi_p in (
        ("moving_pad", np.array([m_lo[0], -0.0075, -0.0970]), np.array([m_hi[0], 0.0075, m_hi[2]])),
        ("moving_pad_tip", np.array([m_lo[0], -0.0046, m_lo[2]]), np.array([m_hi[0] - 0.0020, 0.0046, -0.0970])),
    ):
        g = jb.add_geom()
        g.name, g.type = pname, mujoco.mjtGeom.mjGEOM_BOX
        g.size = (hi_p - lo_p) / 2
        g.pos = R_jg.T @ ((hi_p + lo_p) / 2 - p_jg)
        g.quat = q_jg
        for k, v in pad_kw.items():
            setattr(g, k, v)

    s = gb.add_site()
    s.name, s.pos, s.group = "tcp", TCP_IN_GRIPPER, 3

    assets = URDF.parent / "assets"
    me = spec.add_mesh()
    me.name, me.file, me.scale = "wrist_cam_mount", str(assets / "wrist_camera_mount_so101_v1.stl"), [0.001] * 3
    gm = gb.add_geom()
    gm.name, gm.type, gm.meshname = "wrist_cam_mount", mujoco.mjtGeom.mjGEOM_MESH, "wrist_cam_mount"
    gm.pos = WRIST_MOUNT_IN_GRIPPER[:3, 3]
    qm = np.zeros(4)
    mujoco.mju_mat2Quat(qm, WRIST_MOUNT_IN_GRIPPER[:3, :3].reshape(-1))
    gm.quat = qm
    gm.contype, gm.conaffinity, gm.group = 4, 0, 1
    gm.rgba = [0.92, 0.92, 0.90, 1.0]

    Tw = wrist_camera_nominal()
    oc = gb.add_camera()
    oc.name = "orbbec"
    oc.pos = Tw[:3, 3]
    oc.quat = mj_camera_quat(Tw)
    oc.fovy = 55.0
    oc.resolution = [int(render_size[0]), int(render_size[1])]

    wb = spec.worldbody
    t = wb.add_geom()
    t.name, t.type = "table", mujoco.mjtGeom.mjGEOM_BOX
    t.size, t.pos = [0.55, 0.55, 0.02], [0.2, 0.0, -0.02]
    t.contype, t.conaffinity, t.condim = 1, 1, 4
    # Smooth white laminate table (was 0.55!): toys slide realistically when grazed by a jaw!
    t.friction = [0.24, 0.0015, 0.0001]
    t.rgba = [0.90, 0.89, 0.87, 1.0]
    t.solref, t.solimp = CONTACT_SOLREF, CONTACT_SOLIMP

    li1 = wb.add_light()
    li1.pos, li1.dir = [0.25, -0.25, 1.2], [-0.05, 0.2, -1.0]
    li1.diffuse = [0.75, 0.75, 0.72]
    li1.ambient = [0.25, 0.25, 0.25]
    li2 = wb.add_light()
    li2.pos, li2.dir = [0.10, 0.40, 1.0], [0.1, -0.3, -1.0]
    li2.diffuse = [0.40, 0.40, 0.42]
    li2.ambient = [0.10, 0.10, 0.10]

    ov = wb.add_camera()
    ov.name = "overview"
    ov.pos = [0.56, -0.34, 0.40]
    target = np.array([0.16, 0.01, 0.09])
    fwd = target - np.array(ov.pos); fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R_ov = np.stack([right, up, -fwd], axis=1)
    qov = np.zeros(4); mujoco.mju_mat2Quat(qov, R_ov.reshape(-1))
    ov.quat = qov
    ov.fovy = 44.0

    # Randomized storage box (mocap body)
    bb = wb.add_body()
    bb.name = "storage_box"
    bb.mocap = True
    bb.pos = [0.20, -0.14, 0.0]

    def _add_bgeom(name, pos, size, quat=(1, 0, 0, 0)):
        bg = bb.add_geom()
        bg.name, bg.type = name, mujoco.mjtGeom.mjGEOM_BOX
        bg.pos, bg.size, bg.quat = list(pos), list(size), list(quat)
        bg.contype, bg.conaffinity, bg.condim = 1, 3, 4
        bg.friction = [0.6, 0.008, 0.0002]
        bg.solref, bg.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
        bg.rgba = [0.62, 0.44, 0.28, 1.0]
        bg.group = 0

    _add_bgeom("box_floor", [0, 0, 0.002], [0.08, 0.08, 0.002])
    for wname in BOX_WALL_NAMES:
        _add_bgeom(wname, [0.075, 0, 0.03], [0.003, 0.075, 0.028])

    # Add 38 preloaded real GSO household objects (parked safely below table at z=-2.5 m when inactive)
    rng_col = np.random.default_rng(7)
    for gi, entry in enumerate(gso_objs):
        v_mname = f"gso_{gi}_vis"
        vm = spec.add_mesh()
        vm.name = v_mname
        vm.file = str(pool_dir / entry["vis"])

        ob = wb.add_body()
        ob.name = f"gso_{gi}"
        # Park inactive bodies in a clean grid below table (zero contact, zero BVH overlap)
        ob.pos = [-1.5 + 0.25 * (gi % 8), -1.5 + 0.25 * (gi // 8), -2.5]
        ob.gravcomp = 1.0  # Ensures m.ngravcomp > 0 so runtime body_gravcomp=1.0 freezes parked bodies!
        fj = ob.add_joint()
        fj.name = f"gso_{gi}_jnt"
        fj.type = mujoco.mjtJoint.mjJNT_FREE
        fj.damping = [0.002] * 3

        # Visual mesh (rendered in camera depth, zero collision)
        vg = ob.add_geom()
        vg.name = f"gso_{gi}_vgeom"
        vg.type = mujoco.mjtGeom.mjGEOM_MESH
        vg.meshname = v_mname
        vg.contype, vg.conaffinity = 0, 0
        vg.group = 1
        vg.rgba = rng_col.uniform(0.25, 0.88, 3).tolist() + [1.0]

        # Compact convex collision submeshes (volume-proportional hull mass for true CoM!)
        n_c = len(entry["cols"])
        mass_fracs = entry.get("col_mass_fracs")
        if not mass_fracs or len(mass_fracs) != n_c:
            mass_fracs = [1.0 / max(1, n_c)] * n_c
        for ci, cpath in enumerate(entry["cols"]):
            c_mname = f"gso_{gi}_col_{ci}"
            cm = spec.add_mesh()
            cm.name = c_mname
            cm.file = str(pool_dir / cpath)
            cg = ob.add_geom()
            cg.name = f"gso_{gi}_cgeom_{ci}"
            cg.type = mujoco.mjtGeom.mjGEOM_MESH
            cg.meshname = c_mname
            cg.contype, cg.conaffinity, cg.condim = 1, 1, 4
            cg.friction = [0.30, 0.0020, 0.00015]
            cg.solref, cg.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
            cg.mass = max(0.001, float(entry["mass_kg"]) * float(mass_fracs[ci]))
            cg.group = 3
            cg.rgba = [0.8, 0.2, 0.2, 0.2]

    # Add 4 dynamic procedural multi-part non-convex slots (hollow frames, tabbed plates, U/L/T bars, rollers!)
    for pi in range(N_PROC_SLOTS):
        ob = wb.add_body()
        ob.name = f"proc_{pi}"
        ob.pos = [-1.5 + 0.25 * pi, 1.5, -2.5]
        ob.gravcomp = 1.0  # Ensures m.ngravcomp > 0 so runtime body_gravcomp=1.0 freezes parked bodies!
        fj = ob.add_joint()
        fj.name = f"proc_{pi}_jnt"
        fj.type = mujoco.mjtJoint.mjJNT_FREE
        fj.damping = [0.002] * 3
        for part in range(N_PROC_PARTS):
            for gname, gtype, gsz in (
                ("box", mujoco.mjtGeom.mjGEOM_BOX, [0.015, 0.015, 0.010]),
                ("cyl", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.012, 0.025, 0.0]),
            ):
                pg = ob.add_geom()
                pg.name = f"proc_{pi}_p{part}_{gname}"
                pg.type = gtype
                pg.size = gsz
                # Non-zero compile-time pos/quat guarantees geom_sameframe=NONE so dynamic geom_pos/quat work!
                pg.pos = [0.001, -0.001, 0.010]
                pg.quat = [0.9998, 0.01, 0.01, 0.01]
                pg.contype, pg.conaffinity, pg.condim = 1, 1, 4
                pg.friction = [0.60, 0.012, 0.0005]
                pg.solref, pg.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
                pg.mass = 0.004
                pg.group = 0

    for j in JOINTS:
        a = spec.add_actuator()
        a.name = f"{j}_pos"
        a.target = j
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.dyntype = mujoco.mjtDyn.mjDYN_NONE
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        kp = 6.0 if j == "gripper" else SERVO_KP
        kv = 0.05 if j == "gripper" else SERVO_KV
        torq = GRIP_TORQUE if j == "gripper" else SERVO_TORQUE
        a.gainprm[0] = kp
        a.biasprm[1] = -kp
        a.biasprm[2] = -kv
        a.forcerange = [-torq, torq]
        a.ctrlrange = list(lim[j])

    m = spec.compile()

    # Explicitly disable sameframe optimization on all dynamically mutated procedural & box geoms/bodies!
    for pi in range(N_PROC_SLOTS):
        bid = m.body(f"proc_{pi}").id
        m.body_sameframe[bid] = 0
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == bid:
                m.geom_sameframe[g] = 0
    for wname in ["box_floor"] + BOX_WALL_NAMES:
        m.geom_sameframe[m.geom(wname).id] = 0

    # CRITICAL: Expand body BVH AABBs on dynamically resized procedural bodies + storage_box so neither
    # CPU MuJoCo nor H100 mujoco_warp midphase ever clips resized geoms!
    if m.nbvh > 0:
        for bname, half in [("storage_box", 0.26)] + [(f"proc_{pi}", 0.14) for pi in range(N_PROC_SLOTS)]:
            bid = m.body(bname).id
            adr, num = int(m.body_bvhadr[bid]), int(m.body_bvhnum[bid])
            if adr >= 0 and num > 0:
                m.bvh_aabb[adr:adr + num, :3] = 0.0
                m.bvh_aabb[adr:adr + num, 3:] = half

    gso_bodies = [m.body(f"gso_{i}").id for i in range(n_gso)]
    gso_jnts = [m.joint(f"gso_{i}_jnt").id for i in range(n_gso)]
    gso_qadrs = [int(m.jnt_qposadr[j]) for j in gso_jnts]
    gso_dadrs = [int(m.jnt_dofadr[j]) for j in gso_jnts]
    gso_vis = [m.geom(f"gso_{i}_vgeom").id for i in range(n_gso)]
    gso_cols = [[m.geom(f"gso_{i}_cgeom_{ci}").id for ci in range(len(gso_objs[i]["cols"]))] for i in range(n_gso)]
    gso_train = [i for i, e in enumerate(gso_objs) if e["split"] == "train"]
    gso_eval = [i for i, e in enumerate(gso_objs) if e["split"] == "eval"]

    proc_bodies = [m.body(f"proc_{pi}").id for pi in range(N_PROC_SLOTS)]
    proc_jnts = [m.joint(f"proc_{pi}_jnt").id for pi in range(N_PROC_SLOTS)]
    proc_qadrs = [int(m.jnt_qposadr[j]) for j in proc_jnts]
    proc_dadrs = [int(m.jnt_dofadr[j]) for j in proc_jnts]
    proc_geoms = [
        [[m.geom(f"proc_{pi}_p{p}_box").id, m.geom(f"proc_{pi}_p{p}_cyl").id] for p in range(N_PROC_PARTS)]
        for pi in range(N_PROC_SLOTS)
    ]

    ids = ClutterTemplateIds(
        n_gso=n_gso,
        gso_bodies=gso_bodies, gso_jnts=gso_jnts, gso_qadrs=gso_qadrs, gso_dadrs=gso_dadrs,
        gso_vis_geoms=gso_vis, gso_col_geoms=gso_cols,
        gso_train_idx=gso_train, gso_eval_idx=gso_eval, gso_manifest=gso_objs,
        n_proc=N_PROC_SLOTS,
        proc_bodies=proc_bodies, proc_jnts=proc_jnts, proc_qadrs=proc_qadrs, proc_dadrs=proc_dadrs,
        proc_geoms=proc_geoms,
        all_bodies=gso_bodies + proc_bodies,
        all_qadrs=gso_qadrs + proc_qadrs,
        all_dadrs=gso_dadrs + proc_dadrs,
        box_body=m.body("storage_box").id,
        box_mocap=int(m.body_mocapid[m.body("storage_box").id]),
        box_floor=m.geom("box_floor").id,
        box_walls=[m.geom(n).id for n in BOX_WALL_NAMES],
        table_geom=m.geom("table").id,
        fixed_pad=m.geom("fixed_pad").id,
        moving_pad=m.geom("moving_pad").id,
        fixed_pads=[m.geom("fixed_pad").id, m.geom("fixed_pad_tip").id],
        moving_pads=[m.geom("moving_pad").id, m.geom("moving_pad_tip").id],
        palm_geom=m.geom("palm").id,
        gripper_body=m.body("gripper_link").id,
        tcp_site=m.site("tcp").id,
        orbbec_cam=m.camera("orbbec").id,
        overview_cam=m.camera("overview").id,
        qadr_arm=np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS]),
        dadr_arm=np.array([m.jnt_dofadr[m.joint(j).id] for j in JOINTS]),
    )
    return m, ids


def randomize_clutter_episode(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ids: ClutterTemplateIds,
    rng: np.random.Generator,
    mode: str = "train",
    ziptie_noise: bool = True,
    min_active: int = 4,
    max_active: int = 10,
) -> ClutterEpisodeMeta:
    """Randomize a 4-10 item cluttered tabletop scene with zero-overlap GSO scans + procedural shapes."""
    d.qvel[:] = 0.0
    d.qacc[:] = 0.0
    d.ctrl[:] = 0.0

    # 1. Park ALL objects cleanly below the table with gravcomp=1.0 so inactive bodies stay motionless forever!
    for i in range(ids.n_gso):
        qa = ids.gso_qadrs[i]
        d.qpos[qa:qa + 3] = [-1.5 + 0.25 * (i % 8), -1.5 + 0.25 * (i // 8), -2.5]
        d.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]
        m.body_gravcomp[ids.gso_bodies[i]] = 1.0
    for pi in range(ids.n_proc):
        qa = ids.proc_qadrs[pi]
        d.qpos[qa:qa + 3] = [-1.5 + 0.25 * pi, 1.5, -2.5]
        d.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]
        m.body_gravcomp[ids.proc_bodies[pi]] = 1.0
        for p in range(N_PROC_PARTS):
            _set_proc_part(m, ids.proc_geoms[pi][p], "none", [1e-4, 1e-4, 1e-4], [0, 0, 0])

    # 2. Randomize storage box (rect or octagon, placed on left or right side, sized for 10 items!)
    box_shape = "octagon" if rng.random() < 0.25 else "rect"
    if box_shape == "octagon":
        ix = float(rng.uniform(0.115, 0.165))
        iy = ix * float(rng.uniform(0.92, 1.08))
    else:
        ix = float(rng.uniform(0.115, 0.185))
        iy = float(rng.uniform(0.110, 0.165))
    wt = float(rng.uniform(0.004, 0.008))
    wh = float(rng.uniform(0.028, 0.072))
    side = 1.0 if rng.random() < 0.5 else -1.0
    bx = float(rng.uniform(0.165, 0.240))
    by = side * float(rng.uniform(0.125, 0.175))
    byaw = float(rng.uniform(-math.radians(30.0), math.radians(30.0)))
    box_rgba = tuple(rng.uniform(0.22, 0.78, 3).tolist()) + (1.0,)

    d.mocap_pos[ids.box_mocap] = [bx, by, 0.0]
    d.mocap_quat[ids.box_mocap] = _quat_z(byaw)
    _set_geom(m, ids.box_floor, [ix / 2 + wt, iy / 2 + wt, 0.002], pos=[0, 0, 0.002], rgba=box_rgba)
    if box_shape == "rect":
        _set_geom(m, ids.box_walls[0], [wt / 2, iy / 2 + wt, wh / 2], pos=[ix / 2 + wt / 2, 0, wh / 2 + 0.002], rgba=box_rgba)
        _set_geom(m, ids.box_walls[1], [wt / 2, iy / 2 + wt, wh / 2], pos=[-(ix / 2 + wt / 2), 0, wh / 2 + 0.002], rgba=box_rgba)
        _set_geom(m, ids.box_walls[2], [ix / 2 + wt, wt / 2, wh / 2], pos=[0, iy / 2 + wt / 2, wh / 2 + 0.002], rgba=box_rgba)
        _set_geom(m, ids.box_walls[3], [ix / 2 + wt, wt / 2, wh / 2], pos=[0, -(iy / 2 + wt / 2), wh / 2 + 0.002], rgba=box_rgba)
        for k in range(4, 8):
            _hide_geom(m, ids.box_walls[k], pos=[0, 0, -2.0])
    else:
        rx, ry = ix / 2 + wt / 2, iy / 2 + wt / 2
        s_len = 0.42 * min(ix, iy)
        _set_geom(m, ids.box_walls[0], [wt / 2, s_len / 2, wh / 2], pos=[rx, 0, wh / 2 + 0.002], rgba=box_rgba)
        _set_geom(m, ids.box_walls[1], [wt / 2, s_len / 2, wh / 2], pos=[-rx, 0, wh / 2 + 0.002], rgba=box_rgba)
        _set_geom(m, ids.box_walls[2], [s_len / 2, wt / 2, wh / 2], pos=[0, ry, wh / 2 + 0.002], rgba=box_rgba)
        _set_geom(m, ids.box_walls[3], [s_len / 2, wt / 2, wh / 2], pos=[0, -ry, wh / 2 + 0.002], rgba=box_rgba)
        for k, (sx_s, sy_s) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
            ang = math.atan2(sy_s * ry, sx_s * rx)
            _set_geom(m, ids.box_walls[4 + k], [wt / 2, s_len / 2, wh / 2],
                      pos=[sx_s * rx * 0.72, sy_s * ry * 0.72, wh / 2 + 0.002],
                      quat=_quat_z(ang), rgba=box_rgba)
    box_rad = 0.5 * math.hypot(ix, iy) + wt + 0.015

    # 3. Sample 4-10 active objects (real GSO scans from train/eval split + 1-3 procedural non-convex slots)
    n_active = int(rng.integers(min_active, max_active + 1))
    gso_pool = ids.gso_train_idx if mode == "train" else ids.gso_eval_idx
    n_proc_use = int(rng.integers(1, min(N_PROC_SLOTS, max(2, n_active // 2)) + 1))
    n_gso_use = min(len(gso_pool), n_active - n_proc_use)
    chosen_gso = rng.choice(gso_pool, size=n_gso_use, replace=False).tolist() if n_gso_use > 0 else []
    chosen_proc = list(range(n_proc_use))

    # Build unified list of (obj_idx, name, rad_xy, grasps_list, is_sym)
    cand_items: list[tuple[int, str, float, list[dict], bool]] = []
    for gi in chosen_gso:
        entry = ids.gso_manifest[gi]
        ext = entry["extents_m"]
        # Effective packing radius (0.42 * max span allows realistic dense 6-10 item clutter!)
        rad = 0.42 * float(max(ext[0], ext[1]))
        # Randomize GSO friction realistically (smooth glossy plastic -> matte wood; NO sticky 0.90 Velcro!)
        fric_s = float(rng.uniform(0.22, 0.48))
        fric_t = float(rng.uniform(0.0010, 0.0035))
        for cg in ids.gso_col_geoms[gi]:
            m.geom_friction[cg] = [fric_s, fric_t, 0.00015]
        cand_items.append((gi, entry["name"], rad, entry["grasps"], False))

    for pi in chosen_proc:
        pkind, prad, pgrasps = _configure_procedural_shape(m, ids, pi, rng, mode=mode)
        cand_items.append((ids.n_gso + pi, f"proc_{pkind}", 0.96 * prad, pgrasps, False))

    # Shuffle so target (index 0) is randomly GSO (~75%) or procedural non-convex (~25%)!
    perm = rng.permutation(len(cand_items)).tolist()
    cand_items = [cand_items[k] for k in perm]

    # 4. Place active objects on the table (target first in comfortable reach, then 3-9 neighbors,
    #    with 45% dense/touching clutter near the target!)
    placed: list[tuple[float, float, float]] = []  # (x, y, rad)
    active_ids: list[int] = []
    active_poses: list[tuple[int, float, float, float, float, list[dict], str]] = []  # (oid, x, y, yaw, rad, grasps, name)

    dense_clutter = rng.random() < 0.50
    for idx_in_ep, (oid, name, rad, grasps, _sym) in enumerate(cand_items):
        qa = ids.all_qadrs[oid]
        ok_pos = None
        for att in range(80):
            if idx_in_ep == 0:
                # Target comfortably inside reachable workspace on the non-box side (or center)
                tx = float(rng.uniform(0.145, 0.240))
                ty = float(rng.uniform(-0.125, 0.125))
            elif dense_clutter and idx_in_ep <= 3 and len(placed) > 0 and att < 45:
                # Deliberately spawn 1-3 neighbors RIGHT NEXT TO the target (5-25 mm gap!)
                px0, py0, pr0 = placed[0]
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dist = pr0 + rad + float(rng.uniform(0.004, 0.025))
                tx = px0 + dist * math.cos(ang)
                ty = py0 + dist * math.sin(ang)
            else:
                tx = float(rng.uniform(0.105, 0.285))
                ty = float(rng.uniform(-0.185, 0.185))
            r_base = math.hypot(tx, ty)
            if not (0.115 <= r_base <= 0.305):
                continue
            if math.hypot(tx - bx, ty - by) < box_rad + rad + 0.006:
                continue
            # Ensure non-penetrating spawn (allow tight 2 mm clutter clearance!)
            margin = 0.002 if dense_clutter else 0.008
            if any(math.hypot(tx - ox, ty - oy) < (rad + orad + margin) for ox, oy, orad in placed):
                continue
            ok_pos = (tx, ty)
            break
        if ok_pos is None:
            continue
        yaw = float(rng.uniform(-math.pi, math.pi))
        d.qpos[qa:qa + 3] = [ok_pos[0], ok_pos[1], 0.002]
        d.qpos[qa + 3:qa + 7] = _quat_z(yaw)
        m.body_gravcomp[ids.all_bodies[oid]] = 0.0
        placed.append((ok_pos[0], ok_pos[1], rad))
        active_ids.append(oid)
        active_poses.append((oid, ok_pos[0], ok_pos[1], yaw, rad, grasps, name))

    # Guarantee at least 1 object (target) placed
    if not active_poses:
        oid, name, rad, grasps, _ = cand_items[0]
        qa = ids.all_qadrs[oid]
        tx, ty = 0.19, -side * 0.04
        yaw = float(rng.uniform(-math.pi, math.pi))
        d.qpos[qa:qa + 3] = [tx, ty, 0.002]
        d.qpos[qa + 3:qa + 7] = _quat_z(yaw)
        m.body_gravcomp[ids.all_bodies[oid]] = 0.0
        active_ids = [oid]
        active_poses = [(oid, tx, ty, yaw, rad, grasps, name)]

    # 5. Select a neighbor-collision-free, reachable LOCAL grasp affordance on target object 0!
    t_oid, tx, ty, tyaw, _trad, t_grasps, t_name = active_poses[0]
    ct, st = math.cos(tyaw), math.sin(tyaw)
    neighbors = [(ox, oy, orad) for _, ox, oy, _, orad, _, _ in active_poses[1:]]

    best_g = None
    best_g_score = -1e9
    for g in t_grasps:
        lx, ly = float(g["xy"][0]), float(g["xy"][1])
        wx = tx + ct * lx - st * ly
        wy = ty + st * lx + ct * ly
        r_g = math.hypot(wx, wy)
        if not (0.125 <= wx <= 0.255 and -0.150 <= wy <= 0.150 and 0.138 <= r_g <= 0.265):
            continue
        if math.hypot(wx - bx, wy - by) < box_rad + 0.015:
            continue
        wyaw = float((tyaw + float(g["yaw"]) + math.pi) % (2.0 * math.pi) - math.pi)
        # Check bilateral jaw-pad clearance against all clutter neighbors!
        cp, sp = math.cos(wyaw), math.sin(wyaw)
        u_dir = np.array([-sp, cp])
        hw = 0.5 * float(g["width"]) + 0.014
        p_l = np.array([wx, wy]) - hw * u_dir
        p_r = np.array([wx, wy]) + hw * u_dir
        min_clr = 0.10
        for ox, oy, orad in neighbors:
            dl = math.hypot(p_l[0] - ox, p_l[1] - oy) - orad
            dr = math.hypot(p_r[0] - ox, p_r[1] - oy) - orad
            min_clr = min(min_clr, dl, dr)
        # Prefer narrower (< 38 mm) clearance-verified grasps (higher margin on stiff SO-101 jaws!)
        w_pen = -0.8 if float(g["width"]) > 0.038 else 0.0
        sc = (1.5 if min_clr > 0.004 else -2.0 + 40.0 * min_clr) + w_pen + float(rng.uniform(-0.35, 0.35))
        if sc > best_g_score:
            best_g_score = sc
            best_g = (g, wx, wy, wyaw)

    if best_g is None:
        g0 = t_grasps[0]
        lx, ly = float(g0["xy"][0]), float(g0["xy"][1])
        wx = tx + ct * lx - st * ly
        wy = ty + st * lx + ct * ly
        wyaw = float((tyaw + float(g0["yaw"]) + math.pi) % (2.0 * math.pi) - math.pi)
        best_g = (g0, wx, wy, wyaw)

    g_sel, gwx, gwy, gwyaw = best_g
    g_p_loc = np.array([float(g_sel["xy"][0]), float(g_sel["xy"][1]), float(g_sel["z_tcp"])], dtype=np.float32)

    # 6. Wider zip-tie ("trytytka") camera mount randomization (covers real +-22 mm / +-9 deg mount shift!)
    Tw = wrist_camera_nominal()
    if ziptie_noise:
        err_t = rng.uniform([-0.022, -0.022, -0.018], [0.022, 0.022, 0.018])
        err_rot_deg = rng.uniform([-9.0, -9.0, -7.0], [9.0, 9.0, 7.0])
        fovy = float(rng.uniform(51.5, 58.5))
    else:
        err_t = np.zeros(3)
        err_rot_deg = np.zeros(3)
        fovy = 55.0
    m.cam_pos[ids.orbbec_cam] = Tw[:3, 3] + err_t
    m.cam_quat[ids.orbbec_cam] = _quat_mul(mj_camera_quat(Tw), _rotvec_quat(np.deg2rad(err_rot_deg)))
    m.cam_fovy[ids.orbbec_cam] = fovy

    # Realistic stiff PLA jaw-pad friction randomization (MuJoCo combines via max(pad, obj)!):
    # [0.22..0.40] slide + tiny torsional [0.0012..0.0035] -> bad angled/wedge grasps physically slip out!
    pad_f = float(rng.uniform(0.22, 0.40))
    pad_t = float(rng.uniform(0.0012, 0.0035))
    for pg in ids.fixed_pads + ids.moving_pads + [ids.palm_geom]:
        m.geom_friction[pg] = [pad_f, pad_t, 0.00015]
    # Smooth tabletop friction randomization (white glossy laminate desk -> toys slide if bumped!)
    m.geom_friction[ids.table_geom] = [float(rng.uniform(0.16, 0.34)), 0.0015, 0.0001]

    return ClutterEpisodeMeta(
        active_obj_ids=active_ids,
        target_obj_idx=t_oid,
        target_body_id=ids.all_bodies[t_oid],
        target_qadr=ids.all_qadrs[t_oid],
        target_name=t_name,
        grasp_p_loc=g_p_loc,
        grasp_yaw_loc=float(g_sel["yaw"]),
        grasp_width=float(g_sel["width"]),
        grasp_h_loc=float(g_sel["h_local"]),
        grasp_sym=False,
        grasp_p_world0=np.array([gwx, gwy, float(g_sel["z_tcp"])], dtype=np.float32),
        grasp_yaw_world0=float(gwyaw),
        box_center_xy=np.array([bx, by], dtype=np.float32),
        box_yaw=byaw,
        box_inner_xy=np.array([ix, iy], dtype=np.float32),
        box_rim_z=wh + 0.002,
        box_shape=box_shape,
        cam_err_t=err_t.astype(np.float32),
        cam_err_rot_deg=err_rot_deg.astype(np.float32),
        arm_alpha=float(rng.uniform(0.70, 1.00)) if ziptie_noise else 1.0,
        grip_alpha=float(rng.uniform(3.2, 6.5)) if ziptie_noise else 6.0,  # rad/s max jaw closing rate!
    )
