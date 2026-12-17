"""Zero-recompile MuJoCo template with randomized box (size, shape, pos, yaw), procedural arbitrary shapes,
Christmas ornaments, brittle weld-joined pierniki, and zip-tie Orbbec mount randomization.

Every episode mutates only model arrays (geom_size/pos/quat/rgba/rbound/aabb/friction, body_mass/inertia/gravcomp,
cam_pos/quat/fovy, light_*, mocap_pos/quat, eq_active) — ZERO MjSpec recompiles, so it runs identically on CPU
MuJoCo and H100 MuJoCo Warp (put_model(batch_sizes=...) + refit_bvh).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import mujoco
import numpy as np

from stacking.scene import (
    ARM_JOINTS,
    ARMATURE,
    CONTACT_SOLIMP,
    CONTACT_SOLREF,
    FIXED_PAD,
    GRASP_IN_GRIPPER,
    GRIP_KP,
    GRIP_TORQUE,
    JOINTS,
    JOINT_DAMPING,
    MOVING_PAD,
    PALM,
    SERVO_KP,
    SERVO_KV,
    SERVO_TORQUE,
    TCP_IN_GRIPPER,
    WRIST_MOUNT_IN_GRIPPER,
    _box,
    _jaw_frame_in_gripper,
    calibrated_limits,
    mj_camera_quat,
    wrist_camera_nominal,
)
from .. import URDF

N_SLOTS = 3
BOX_WALL_NAMES = [f"box_w{k}" for k in range(4)] + [f"box_d{k}" for k in range(4)]

# Fields batched per world on MuJoCo Warp
WARP_MODEL_FIELDS = [
    "geom_size", "geom_rbound", "geom_aabb", "geom_friction",
    "geom_pos", "geom_quat", "geom_rgba",
    "body_mass", "body_inertia", "body_ipos", "body_gravcomp",
    "body_invweight0", "dof_invweight0",
    "actuator_forcerange",
    "cam_pos", "cam_quat", "cam_fovy",
    "light_pos", "light_dir", "light_diffuse", "light_ambient",
]


@dataclass
class TemplateIds:
    slot_body_a: list[int]
    slot_body_b: list[int]
    slot_jnt_a: list[int]
    slot_jnt_b: list[int]
    slot_qadr_a: list[int]
    slot_qadr_b: list[int]
    slot_dadr_a: list[int]
    slot_dadr_b: list[int]
    slot_eq: list[int]
    slot_geoms_a: list[list[int]]   # [slot][0:box, 1:cyl, 2:sph]
    slot_geoms_b: list[list[int]]   # [slot][0:box, 1:cyl, 2:sph]
    box_body: int
    box_mocap: int
    box_floor: int
    box_walls: list[int]            # 4 side walls + 4 diagonal walls
    table_geom: int
    fixed_pad: int
    moving_pad: int
    palm_geom: int
    gripper_body: int
    tcp_site: int
    orbbec_cam: int
    overview_cam: int
    qadr_arm: np.ndarray
    dadr_arm: np.ndarray


@dataclass
class EpisodeMeta:
    n_active: int
    slot_active: np.ndarray          # (N_SLOTS,) bool
    slot_fragile: np.ndarray         # (N_SLOTS,) bool
    slot_squeeze_thr: np.ndarray     # (N_SLOTS,) float32 N
    slot_impact_thr: np.ndarray      # (N_SLOTS,) float32 N
    slot_width: np.ndarray           # (N_SLOTS,) float32 m (nominal graspable width)
    slot_height: np.ndarray          # (N_SLOTS,) float32 m (nominal height)
    slot_sym: np.ndarray             # (N_SLOTS,) bool (True if rotationally symmetric in depth -> any yaw optimal!)
    slot_kind: list[str]
    box_center_xy: np.ndarray        # (2,) float32
    box_yaw: float
    box_inner_xy: np.ndarray         # (2,) float32
    box_rim_z: float
    box_shape: str                   # "rect" | "octagon"
    cam_err_t: np.ndarray            # (3,) zip-tie translation offset applied
    cam_err_rot_deg: np.ndarray      # (3,) zip-tie rotation offset applied (deg)


def _quat_z(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=np.float64)


def _quat_mul(q1, q2) -> np.ndarray:
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, np.asarray(q1, np.float64), np.asarray(q2, np.float64))
    return out


def _rotvec_quat(rv) -> np.ndarray:
    rv = np.asarray(rv, np.float64)
    ang = float(np.linalg.norm(rv))
    if ang < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ax = rv / ang
    s = math.sin(ang / 2.0)
    return np.array([math.cos(ang / 2.0), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64)


def _geom_bounds(gtype: int, size: np.ndarray) -> tuple[float, np.ndarray]:
    """Return (rbound, aabb_half) for a primitive geom in its local frame."""
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        return float(math.sqrt(sx * sx + sy * sy + sz * sz)), np.array([sx, sy, sz], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return float(math.sqrt(sx * sx + sy * sy)), np.array([sx, sx, sy], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return sx, np.array([sx, sx, sx], dtype=np.float64)
    return float(max(sx, sy, sz)), np.array([sx, sy, sz], dtype=np.float64)


def _set_geom(m: mujoco.MjModel, gid: int, size, pos=(0, 0, 0), quat=(1, 0, 0, 0),
              rgba=(0.8, 0.2, 0.2, 1.0), friction=(0.55, 0.012, 0.0005)):
    s = np.asarray(size, dtype=np.float64)
    m.geom_size[gid] = s
    m.geom_pos[gid] = np.asarray(pos, dtype=np.float64)
    m.geom_quat[gid] = np.asarray(quat, dtype=np.float64)
    m.geom_rgba[gid] = np.asarray(rgba, dtype=np.float32)
    m.geom_friction[gid] = np.asarray(friction, dtype=np.float64)
    rb, half = _geom_bounds(int(m.geom_type[gid]), s)
    m.geom_rbound[gid] = rb
    m.geom_aabb[gid, :3] = 0.0
    m.geom_aabb[gid, 3:] = half


def _hide_geom(m: mujoco.MjModel, gid: int, pos=(0, 0, 0)):
    _set_geom(m, gid, [1e-4, 1e-4, 1e-4], pos=pos, quat=(1, 0, 0, 0),
              rgba=(0.0, 0.0, 0.0, 0.0), friction=(0.5, 0.01, 0.0005))


def build_template(timestep: float = 0.001, n_slots: int = N_SLOTS,
                   render_size: tuple[int, int] = (96, 96)) -> tuple[mujoco.MjModel, TemplateIds]:
    """Compile the fixed-topology MuJoCo model template once (reused for all episodes on CPU and Warp GPU)."""
    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.compiler.discardvisual = False
    spec.option.timestep = timestep
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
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
        j.damping = [JOINT_DAMPING, 0.0, 0.0]

    gb = spec.body("gripper_link")
    jb = spec.body("moving_jaw_so101_v1_link")
    pad_kw = dict(contype=1, conaffinity=1, condim=4, friction=[1.0, 0.025, 0.002], group=3,
                  rgba=[0.9, 0.5, 0.1, 1], solref=CONTACT_SOLREF, solimp=CONTACT_SOLIMP)
    _box(gb, "fixed_pad", FIXED_PAD["lo"], FIXED_PAD["hi"], **pad_kw)
    _box(gb, "palm", PALM["lo"], PALM["hi"], **pad_kw)

    lo, hi = np.array(MOVING_PAD["lo"]), np.array(MOVING_PAD["hi"])
    g = jb.add_geom()
    g.name, g.type = "moving_pad", mujoco.mjtGeom.mjGEOM_BOX
    g.size = (hi - lo) / 2
    g.pos = R_jg.T @ ((hi + lo) / 2 - p_jg)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_jg.T.reshape(-1))
    g.quat = q
    for k, v in pad_kw.items():
        setattr(g, k, v)

    s = gb.add_site()
    s.name, s.pos, s.group = "tcp", TCP_IN_GRIPPER, 3

    # Wrist mount visual (kept out of close-range ray-clipping via znear=0.02)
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
    t.friction = [0.55, 0.01, 0.0005]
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

    # Overview camera for recording eval videos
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

    # Randomized storage box (mocap body with floor + 4 side walls + 4 diagonal corner walls for square/rect/octagon!)
    bb = wb.add_body()
    bb.name = "storage_box"
    bb.mocap = True
    bb.pos = [0.185, 0.115, 0.0]

    def _add_bgeom(name, pos, size, quat=(1, 0, 0, 0)):
        bg = bb.add_geom()
        bg.name, bg.type = name, mujoco.mjtGeom.mjGEOM_BOX
        bg.pos, bg.size, bg.quat = list(pos), list(size), list(quat)
        bg.contype, bg.conaffinity, bg.condim = 1, 3, 4
        bg.friction = [0.6, 0.008, 0.0002]
        bg.solref, bg.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
        bg.rgba = [0.62, 0.44, 0.28, 1.0]
        bg.group = 0

    _add_bgeom("box_floor", [0, 0, 0.002], [0.06, 0.06, 0.002])
    for wname in BOX_WALL_NAMES:
        _add_bgeom(wname, [0.055, 0, 0.02], [0.003, 0.055, 0.018])

    # N_SLOTS pickable object slots, each made of 2 weld-joined half-bodies (a, b) with 3 primitive geoms each
    for i in range(n_slots):
        for half in ("a", "b"):
            ob = wb.add_body()
            ob.name = f"obj{i}_{half}"
            ob.pos = [0.65, 0.45 + 0.08 * i, 0.15]
            ob.add_freejoint().name = f"obj{i}_{half}_free"
            for suffix, gtype, gsize in (
                ("box", mujoco.mjtGeom.mjGEOM_BOX, [0.014, 0.011, 0.009]),
                ("cyl", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.012, 0.010, 0.0]),
                ("sph", mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0.0, 0.0]),
            ):
                og = ob.add_geom()
                og.name = f"obj{i}_{half}_{suffix}"
                og.type = gtype
                og.size = list(gsize)
                og.density = 300.0
                og.contype, og.conaffinity, og.condim = 1, 1, 4
                og.friction = [0.55, 0.012, 0.0005]
                og.solref, og.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
                og.rgba = [0.8, 0.2, 0.2, 1.0]
                og.group = 0

        # Exclude internal half-a <-> half-b collision (prevents overlap spikes against the weld!)
        spec.add_exclude(bodyname1=f"obj{i}_a", bodyname2=f"obj{i}_b")
        eq = spec.add_equality()
        eq.name = f"obj{i}_weld"
        eq.type = mujoco.mjtEq.mjEQ_WELD
        eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.name1 = f"obj{i}_a"
        eq.name2 = f"obj{i}_b"
        eq.active = True
        eq.data[0:11] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        eq.solref = [0.025, 1.0]
        eq.solimp = [0.90, 0.99, 0.002, 0.5, 2.0]

    for jn in JOINTS:
        a = spec.add_actuator()
        a.name = jn
        a.target = jn
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        kp, tau = (GRIP_KP, GRIP_TORQUE) if jn == "gripper" else (SERVO_KP, SERVO_TORQUE)
        a.set_to_position(kp=kp, kv=SERVO_KV if jn != "gripper" else 0.1)
        a.forcelimited = True
        a.forcerange = [-tau, tau]
        a.ctrllimited = False

    m = spec.compile()
    # Force full pose recomputation for geoms whose pos/quat mutate per episode
    for g in range(m.ngeom):
        m.geom_sameframe[g] = 0

    # Expand static compile-time per-body BVH boxes for dynamically resized/repositioned objects & storage box
    # so neither CPU MuJoCo nor mujoco_warp midphase ever clips a randomized geom (without needing mjDSBL_MIDPHASE!).
    for i in range(n_slots):
        for half in ("a", "b"):
            bid = m.body(f"obj{i}_{half}").id
            adr, num = int(m.body_bvhadr[bid]), int(m.body_bvhnum[bid])
            if adr >= 0 and num > 0:
                m.bvh_aabb[adr:adr + num] = np.array([0.0, 0.0, 0.015, 0.065, 0.065, 0.065], dtype=np.float64)
    bb_id = m.body("storage_box").id
    adr, num = int(m.body_bvhadr[bb_id]), int(m.body_bvhnum[bb_id])
    if adr >= 0 and num > 0:
        m.bvh_aabb[adr:adr + num] = np.array([0.0, 0.0, 0.025, 0.115, 0.115, 0.055], dtype=np.float64)

    ids = TemplateIds(
        slot_body_a=[m.body(f"obj{i}_a").id for i in range(n_slots)],
        slot_body_b=[m.body(f"obj{i}_b").id for i in range(n_slots)],
        slot_jnt_a=[m.joint(f"obj{i}_a_free").id for i in range(n_slots)],
        slot_jnt_b=[m.joint(f"obj{i}_b_free").id for i in range(n_slots)],
        slot_qadr_a=[int(m.jnt_qposadr[m.joint(f"obj{i}_a_free").id]) for i in range(n_slots)],
        slot_qadr_b=[int(m.jnt_qposadr[m.joint(f"obj{i}_b_free").id]) for i in range(n_slots)],
        slot_dadr_a=[int(m.jnt_dofadr[m.joint(f"obj{i}_a_free").id]) for i in range(n_slots)],
        slot_dadr_b=[int(m.jnt_dofadr[m.joint(f"obj{i}_b_free").id]) for i in range(n_slots)],
        slot_eq=[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"obj{i}_weld") for i in range(n_slots)],
        slot_geoms_a=[[m.geom(f"obj{i}_a_{s}").id for s in ("box", "cyl", "sph")] for i in range(n_slots)],
        slot_geoms_b=[[m.geom(f"obj{i}_b_{s}").id for s in ("box", "cyl", "sph")] for i in range(n_slots)],
        box_body=m.body("storage_box").id,
        box_mocap=int(m.body_mocapid[m.body("storage_box").id]),
        box_floor=m.geom("box_floor").id,
        box_walls=[m.geom(n).id for n in BOX_WALL_NAMES],
        table_geom=m.geom("table").id,
        fixed_pad=m.geom("fixed_pad").id,
        moving_pad=m.geom("moving_pad").id,
        palm_geom=m.geom("palm").id,
        gripper_body=m.body("gripper_link").id,
        tcp_site=m.site("tcp").id,
        orbbec_cam=m.camera("orbbec").id,
        overview_cam=m.camera("overview").id,
        qadr_arm=np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS], dtype=np.int32),
        dadr_arm=np.array([m.jnt_dofadr[m.joint(j).id] for j in JOINTS], dtype=np.int32),
    )
    return m, ids


def _configure_slot(m: mujoco.MjModel, ids: TemplateIds, slot: int, kind: str,
                    rng: np.random.Generator) -> tuple[float, float, float, bool, float, float]:
    """Mutate slot geoms & mass in-place. Returns (spawn_z, width_m, height_m, fragile, sq_thr, imp_thr)."""
    ga = ids.slot_geoms_a[slot]  # [box, cyl, sph]
    gb = ids.slot_geoms_b[slot]
    ba, bb = ids.slot_body_a[slot], ids.slot_body_b[slot]
    for g in ga + gb:
        _hide_geom(m, g)

    # Default rigid
    fragile = False
    sq_thr, imp_thr = 999.0, 999.0
    mass_a = float(rng.uniform(0.005, 0.015))
    mass_b = float(rng.uniform(0.005, 0.015))

    def rand_col():
        return [float(rng.uniform(0.12, 0.95)), float(rng.uniform(0.12, 0.95)), float(rng.uniform(0.12, 0.95)), 1.0]

    if kind in ("piernik_heart", "piernik_man", "piernik_katarzynka", "piernik_random"):
        # Brittle gingerbread cookie (two weld-joined halves with 0.3 mm seam at x=0!)
        fragile = True
        sq_thr = float(rng.uniform(2.15, 2.80))
        imp_thr = float(rng.uniform(3.8, 5.0))
        hz = float(rng.uniform(0.0050, 0.0064))  # 10-12.8 mm thick
        ginger = [float(rng.uniform(0.45, 0.60)), float(rng.uniform(0.24, 0.34)), float(rng.uniform(0.09, 0.16)), 1.0]
        fric = (float(rng.uniform(0.55, 0.72)), 0.012, 0.0005)
        hx = float(rng.uniform(0.0080, 0.0110))
        hy = float(rng.uniform(0.0100, 0.0145))
        if kind == "piernik_katarzynka":
            r = float(rng.uniform(0.0075, 0.0095))
            _set_geom(m, ga[1], [r, hz, 0], pos=[-(r + 0.0002), 0, 0], rgba=ginger, friction=fric)
            _set_geom(m, ga[0], [r * 0.65, r * 1.15, hz], pos=[-(r + 0.0002), 0, 0], rgba=ginger, friction=fric)
            _set_geom(m, gb[1], [r, hz, 0], pos=[+(r + 0.0002), 0, 0], rgba=ginger, friction=fric)
            _set_geom(m, gb[0], [r * 0.65, r * 1.15, hz], pos=[+(r + 0.0002), 0, 0], rgba=ginger, friction=fric)
            w, h = 2.0 * r * 1.15, 2.0 * hz
        elif kind == "piernik_man":
            _set_geom(m, ga[0], [hx, hy * 0.85, hz], pos=[-(hx + 0.0002), 0, 0], rgba=ginger, friction=fric)
            _set_geom(m, ga[1], [0.0070, hz, 0], pos=[-(2 * hx + 0.003), 0, 0], rgba=ginger, friction=fric)
            _set_geom(m, gb[0], [hx * 0.9, hy * 0.85, hz], pos=[+(hx * 0.9 + 0.0002), 0, 0], rgba=ginger, friction=fric)
            w, h = 2.0 * hy * 0.85, 2.0 * hz
        else:
            _set_geom(m, ga[0], [hx, hy, hz], pos=[-(hx + 0.0002), 0, 0], rgba=ginger, friction=fric)
            _set_geom(m, gb[0], [hx, hy, hz], pos=[+(hx + 0.0002), 0, 0], rgba=ginger, friction=fric)
            if kind == "piernik_heart":
                _set_geom(m, ga[1], [hx * 0.85, hz, 0], pos=[-hx, hy * 0.50, 0], rgba=ginger, friction=fric)
                _set_geom(m, gb[1], [hx * 0.85, hz, 0], pos=[+hx, hy * 0.50, 0], rgba=ginger, friction=fric)
            w, h = 2.0 * hy, 2.0 * hz
        spawn_z = hz + 0.001
        mass_a = mass_b = float(rng.uniform(0.005, 0.009))

    elif kind == "bauble":
        r = float(rng.uniform(0.0135, 0.0185))  # 27-37 mm sphere
        pal = [[0.85, 0.08, 0.10, 1.0], [0.92, 0.74, 0.16, 1.0], [0.12, 0.34, 0.86, 1.0], rand_col()]
        col = pal[int(rng.integers(len(pal)))]
        fric = (float(rng.uniform(0.40, 0.58)), 0.016, 0.001)
        _set_geom(m, ga[2], [r, 0, 0], pos=[0, 0, 0], rgba=col, friction=fric)
        _set_geom(m, gb[1], [0.0055, 0.004, 0], pos=[0, 0, r + 0.002], rgba=[0.90, 0.78, 0.25, 1.0], friction=fric)
        spawn_z, w, h = r + 0.001, 2.0 * r, 2.0 * r + 0.007
        mass_a, mass_b = float(rng.uniform(0.008, 0.016)), 0.003

    elif kind in ("tree", "bell", "snowman"):
        fric = (float(rng.uniform(0.50, 0.68)), 0.012, 0.0005)
        r1 = float(rng.uniform(0.0125, 0.0165))
        r2 = r1 * float(rng.uniform(0.65, 0.82))
        h1 = float(rng.uniform(0.007, 0.011))
        h2 = float(rng.uniform(0.007, 0.011))
        if kind == "tree":
            c1, c2, c3 = [0.10, 0.48, 0.16, 1.0], [0.14, 0.58, 0.20, 1.0], [0.95, 0.82, 0.18, 1.0]
            _set_geom(m, ga[1], [r1, h1, 0], pos=[0, 0, 0], rgba=c1, friction=fric)
            _set_geom(m, gb[1], [r2, h2, 0], pos=[0, 0, h1 + h2], rgba=c2, friction=fric)
            _set_geom(m, gb[2], [0.0045, 0, 0], pos=[0, 0, h1 + 2 * h2 + 0.003], rgba=c3, friction=fric)
            spawn_z, w, h = h1 + 0.001, 2.0 * r1, 2.0 * (h1 + h2) + 0.007
        elif kind == "bell":
            brass = [0.90, 0.72, 0.20, 1.0]
            _set_geom(m, ga[1], [r1, h1, 0], pos=[0, 0, 0], rgba=brass, friction=fric)
            _set_geom(m, gb[1], [r2, h2, 0], pos=[0, 0, h1 + h2], rgba=brass, friction=fric)
            spawn_z, w, h = h1 + 0.001, 2.0 * r1, 2.0 * (h1 + h2)
        else:  # snowman (keep total height <= 44 mm so hover cleanly clears top)
            r1 = float(rng.uniform(0.0115, 0.0135))
            r2 = r1 * 0.72
            snow = [0.95, 0.96, 0.98, 1.0]
            _set_geom(m, ga[1], [r1 * 0.85, 0.003, 0], pos=[0, 0, -r1 + 0.003], rgba=snow, friction=fric)
            _set_geom(m, ga[2], [r1, 0, 0], pos=[0, 0, 0], rgba=snow, friction=fric)
            _set_geom(m, gb[2], [r2, 0, 0], pos=[0, 0, r1 + r2 * 0.72], rgba=snow, friction=fric)
            _set_geom(m, gb[1], [r2 * 0.65, 0.0040, 0], pos=[0, 0, r1 + r2 * 1.50], rgba=[0.12, 0.12, 0.15, 1.0], friction=fric)
            spawn_z, w, h = r1 + 0.001, 2.0 * r1, 2.0 * r1 + 1.65 * r2

    elif kind in ("star", "cross"):
        hz = float(rng.uniform(0.0065, 0.0095))
        arm = float(rng.uniform(0.018, 0.024))
        aw = float(rng.uniform(0.0055, 0.0085))
        col = [0.95, 0.78, 0.16, 1.0] if kind == "star" else rand_col()
        fric = (float(rng.uniform(0.50, 0.68)), 0.010, 0.0004)
        _set_geom(m, ga[0], [arm, aw, hz], pos=[0, 0, 0], quat=(1, 0, 0, 0), rgba=col, friction=fric)
        _set_geom(m, gb[0], [arm, aw, hz], pos=[0, 0, 0], quat=_quat_z(math.pi / 2.0), rgba=col, friction=fric)
        _set_geom(m, ga[1], [aw * 1.4, hz, 0], pos=[0, 0, 0], rgba=col, friction=fric)
        spawn_z, w, h = hz + 0.001, 2.0 * aw * 1.6, 2.0 * hz

    elif kind in ("candy_cane", "l_shape"):
        hz = float(rng.uniform(0.0065, 0.010))
        aw = float(rng.uniform(0.0065, 0.0095))
        l1 = float(rng.uniform(0.020, 0.030))
        l2 = float(rng.uniform(0.012, 0.020))
        c1 = [0.94, 0.94, 0.94, 1.0] if kind == "candy_cane" else rand_col()
        c2 = [0.88, 0.10, 0.12, 1.0] if kind == "candy_cane" else c1
        fric = (float(rng.uniform(0.50, 0.68)), 0.010, 0.0004)
        _set_geom(m, ga[0], [l1, aw, hz], pos=[0, 0, 0], rgba=c1, friction=fric)
        _set_geom(m, gb[0], [aw, l2, hz], pos=[l1 - aw, l2, 0], rgba=c2, friction=fric)
        spawn_z, w, h = hz + 0.001, 2.0 * aw, 2.0 * hz

    elif kind == "random_cyl":
        r = float(rng.uniform(0.0085, 0.0175))
        hz = float(rng.uniform(0.009, 0.021))
        col = rand_col()
        fric = (float(rng.uniform(0.42, 0.72)), 0.012, 0.0005)
        _set_geom(m, ga[1], [r, hz, 0], pos=[0, 0, 0], rgba=col, friction=fric)
        spawn_z, w, h = hz + 0.001, 2.0 * r, 2.0 * hz

    else:  # random_box / gift / irregular compound (keep hx >= hy so local x is always long axis!)
        a = float(rng.uniform(0.009, 0.028))
        b = float(rng.uniform(0.008, 0.017))
        hx, hy = max(a, b), min(a, b)
        hz = float(rng.uniform(0.007, 0.018))
        col = [0.80, 0.10, 0.18, 1.0] if kind == "gift" else rand_col()
        fric = (float(rng.uniform(0.45, 0.72)), 0.010, 0.0004)
        _set_geom(m, ga[0], [hx, hy, hz], pos=[0, 0, 0], rgba=col, friction=fric)
        if kind == "compound" and rng.random() < 0.8:
            ox = float(rng.uniform(-hx * 0.6, hx * 0.6))
            oy = float(rng.uniform(-hy * 0.4, hy * 0.4))
            r2 = float(rng.uniform(0.006, 0.011))
            _set_geom(m, gb[1], [r2, hz * 0.9, 0], pos=[ox, oy, 0], rgba=rand_col(), friction=fric)
        spawn_z, w, h = hz + 0.001, 2.0 * hy, 2.0 * hz

    # Keep body mass/inertia matched to compiled invweight0 (float32 MuJoCo Warp solver stability!)
    m.body_gravcomp[ba] = 0.0
    m.body_gravcomp[bb] = 0.0
    is_sym = kind in ("bauble", "tree", "bell", "snowman", "random_cyl") or (
        kind in ("random_box", "gift") and (hx / max(hy, 1e-4) < 1.18)
    )
    return spawn_z, w, h, fragile, sq_thr, imp_thr, is_sym


def randomize_episode(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    ids: TemplateIds,
    rng: np.random.Generator,
    mode: str = "train",
    ziptie_noise: bool = True,
) -> EpisodeMeta:
    """Randomize box (size, shape, pos, yaw), procedural/ornament/piernik objects, zip-tie cam offset, lighting."""
    mujoco.mj_resetData(m, d)

    # 1. Randomized storage box: position (left OR right!), yaw, size, wall height, rect vs octagonal bowl, color
    side = 1.0 if rng.random() < 0.5 else -1.0
    if mode == "eval_festive":
        bx = float(rng.uniform(0.165, 0.215))
        by = side * float(rng.uniform(0.095, 0.130))
        byaw = float(np.deg2rad(rng.uniform(-30.0, 30.0)))
    else:
        bx = float(rng.uniform(0.155, 0.220))
        by = side * float(rng.uniform(0.090, 0.135))
        byaw = float(np.deg2rad(rng.uniform(-40.0, 40.0)))

    box_shape = "octagon" if rng.random() < 0.35 else "rect"
    wall_h = float(rng.uniform(0.022, 0.042))
    wall_t = float(rng.uniform(0.0045, 0.0075))
    floor_t = 0.004
    box_pal = [
        [0.62, 0.44, 0.28, 1.0], [0.76, 0.16, 0.18, 1.0], [0.16, 0.48, 0.24, 1.0],
        [0.24, 0.36, 0.62, 1.0], [0.82, 0.80, 0.76, 1.0], [0.30, 0.30, 0.34, 1.0],
    ]
    bcol = box_pal[int(rng.integers(len(box_pal)))]
    fcol = [max(0.08, c * 0.82) for c in bcol[:3]] + [1.0]

    for wgid in ids.box_walls:
        _hide_geom(m, wgid, pos=[0, 0, -0.02])

    if box_shape == "rect":
        ix = float(rng.uniform(0.078, 0.122))
        iy = float(rng.uniform(0.078, 0.122))
        ox = ix / 2.0 + wall_t / 2.0
        oy = iy / 2.0 + wall_t / 2.0
        _set_geom(m, ids.box_floor, [ix / 2.0 + wall_t, iy / 2.0 + wall_t, floor_t / 2.0],
                  pos=[0, 0, floor_t / 2.0], rgba=fcol)
        _set_geom(m, ids.box_walls[0], [wall_t / 2.0, iy / 2.0 + wall_t, wall_h / 2.0],
                  pos=[+ox, 0, floor_t + wall_h / 2.0], rgba=bcol)
        _set_geom(m, ids.box_walls[1], [wall_t / 2.0, iy / 2.0 + wall_t, wall_h / 2.0],
                  pos=[-ox, 0, floor_t + wall_h / 2.0], rgba=bcol)
        _set_geom(m, ids.box_walls[2], [ix / 2.0, wall_t / 2.0, wall_h / 2.0],
                  pos=[0, +oy, floor_t + wall_h / 2.0], rgba=bcol)
        _set_geom(m, ids.box_walls[3], [ix / 2.0, wall_t / 2.0, wall_h / 2.0],
                  pos=[0, -oy, floor_t + wall_h / 2.0], rgba=bcol)
        box_outer_r = 0.5 * math.hypot(ix + 2 * wall_t, iy + 2 * wall_t)
    else:
        # 8-sided octagonal / round bowl!
        rad = float(rng.uniform(0.044, 0.062))
        ix = iy = 2.0 * rad * 0.88
        side_half = rad * math.tan(math.pi / 8.0) + wall_t * 0.35
        _set_geom(m, ids.box_floor, [rad + wall_t * 0.5, rad + wall_t * 0.5, floor_t / 2.0],
                  pos=[0, 0, floor_t / 2.0], rgba=fcol)
        for k in range(8):
            ang = k * (math.pi / 4.0)
            cx = (rad + wall_t / 2.0) * math.cos(ang)
            cy = (rad + wall_t / 2.0) * math.sin(ang)
            _set_geom(m, ids.box_walls[k], [wall_t / 2.0, side_half, wall_h / 2.0],
                      pos=[cx, cy, floor_t + wall_h / 2.0], quat=_quat_z(ang), rgba=bcol)
        box_outer_r = rad + wall_t + 0.005

    # Note: box walls collide with objects (1) and arm links (2) -> conaffinity=3
    for bg in [ids.box_floor] + ids.box_walls:
        if m.geom_contype[bg] > 0:
            m.geom_conaffinity[bg] = 3
    d.mocap_pos[ids.box_mocap] = [bx, by, 0.0]
    d.mocap_quat[ids.box_mocap] = _quat_z(byaw)

    # 2. Sample 1..N_SLOTS objects (training = 80% procedural shape soup + 20% ornaments/pierniki; eval = festive!)
    if mode == "eval_festive":
        n_active = int(rng.choice([2, 3]))
        pool = ["bauble", "star", "tree", "gift", "bell", "candy_cane", "snowman",
                "piernik_heart", "piernik_man", "piernik_katarzynka"]
    else:
        n_active = int(rng.choice([1, 2, 3], p=[0.45, 0.38, 0.17]))
        pool_proc = ["random_box", "random_cyl", "compound", "l_shape", "cross", "bauble", "piernik_random"]
        pool_orn = ["bauble", "star", "tree", "gift", "bell", "candy_cane", "snowman",
                    "piernik_heart", "piernik_man", "piernik_katarzynka"]
        pool = pool_proc if rng.random() < 0.78 else pool_orn

    slot_active = np.zeros(N_SLOTS, dtype=bool)
    slot_fragile = np.zeros(N_SLOTS, dtype=bool)
    slot_sq = np.full(N_SLOTS, 999.0, dtype=np.float32)
    slot_imp = np.full(N_SLOTS, 999.0, dtype=np.float32)
    slot_w = np.zeros(N_SLOTS, dtype=np.float32)
    slot_h = np.zeros(N_SLOTS, dtype=np.float32)
    slot_sym = np.zeros(N_SLOTS, dtype=bool)
    slot_kinds = ["parked"] * N_SLOTS

    placed_xy: list[tuple[float, float, float]] = []
    for i in range(N_SLOTS):
        qa, qb = ids.slot_qadr_a[i], ids.slot_qadr_b[i]
        if i >= n_active:
            # Park cleanly far away with gravcomp=1 (zero contacts!)
            for g in ids.slot_geoms_a[i] + ids.slot_geoms_b[i]:
                _hide_geom(m, g)
            m.body_gravcomp[ids.slot_body_a[i]] = 1.0
            m.body_gravcomp[ids.slot_body_b[i]] = 1.0
            park = [0.65, 0.45 + 0.08 * i, 0.15]
            d.qpos[qa:qa + 3] = park
            d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
            d.qpos[qb:qb + 3] = park
            d.qpos[qb + 3:qb + 7] = [1, 0, 0, 0]
            d.eq_active[ids.slot_eq[i]] = 0
            continue

        # Ensure ~35% of active episodes include at least one brittle piernik!
        if i == 0 and rng.random() < 0.35:
            kind = str(rng.choice(["piernik_heart", "piernik_man", "piernik_katarzynka", "piernik_random"]))
        else:
            kind = str(rng.choice(pool))

        spawn_z, w, h, fragile, sq_thr, imp_thr, is_sym = _configure_slot(m, ids, i, kind, rng)
        # Sample collision-free reachable position on opposite side / clear of randomized box
        pos_found = None
        for _ in range(300):
            x = float(rng.uniform(0.130, 0.250))
            y = float(rng.uniform(-0.145, 0.145))
            r = math.hypot(x, y)
            if not (0.140 <= r <= 0.265):
                continue
            if math.hypot(x - bx, y - by) < box_outer_r + 0.045:
                continue
            if any(math.hypot(x - px, y - py) < 0.085 for px, py, _ in placed_xy):
                continue
            pos_found = (x, y, float(rng.uniform(-math.pi, math.pi)))
            break
        if pos_found is None:
            pos_found = (0.185, -side * 0.06, 0.0)
        placed_xy.append(pos_found)

        x, y, yaw = pos_found
        qz = _quat_z(yaw)
        d.qpos[qa:qa + 3] = [x, y, spawn_z]
        d.qpos[qa + 3:qa + 7] = qz
        d.qpos[qb:qb + 3] = [x, y, spawn_z]
        d.qpos[qb + 3:qb + 7] = qz
        d.eq_active[ids.slot_eq[i]] = 1

        slot_active[i] = True
        slot_fragile[i] = fragile
        slot_sq[i] = sq_thr
        slot_imp[i] = imp_thr
        slot_w[i] = w
        slot_h[i] = h
        slot_sym[i] = is_sym
        slot_kinds[i] = kind

    # 3. Zip-tie ("trytytka") Orbbec mount randomization (±12 mm, ±5 deg) + fovy (±3 deg)
    Tw = wrist_camera_nominal()
    base_pos = Tw[:3, 3].copy()
    base_quat = mj_camera_quat(Tw).copy()
    if ziptie_noise:
        err_t = rng.uniform(-0.012, 0.012, size=3)
        err_deg = rng.uniform(-5.0, 5.0, size=3)
        m.cam_pos[ids.orbbec_cam] = base_pos + err_t
        m.cam_quat[ids.orbbec_cam] = _quat_mul(base_quat, _rotvec_quat(np.deg2rad(err_deg)))
        m.cam_fovy[ids.orbbec_cam] = float(rng.uniform(52.0, 58.0))
    else:
        err_t = np.zeros(3)
        err_deg = np.zeros(3)
        m.cam_pos[ids.orbbec_cam] = base_pos
        m.cam_quat[ids.orbbec_cam] = base_quat
        m.cam_fovy[ids.orbbec_cam] = 55.0

    # 4. Table appearance & lighting randomization (white table, wood, warm/cool lamps)
    if rng.random() < 0.65:
        v = float(rng.uniform(0.80, 0.96))
        m.geom_rgba[ids.table_geom] = [v, v * float(rng.uniform(0.96, 1.0)), v * float(rng.uniform(0.93, 1.0)), 1.0]
    else:
        m.geom_rgba[ids.table_geom] = [float(rng.uniform(0.45, 0.78)), float(rng.uniform(0.35, 0.68)),
                                       float(rng.uniform(0.25, 0.55)), 1.0]
    for li in range(m.nlight):
        m.light_pos[li] = [float(rng.uniform(-0.1, 0.5)), float(rng.uniform(-0.4, 0.4)), float(rng.uniform(0.8, 1.5))]
        s = float(rng.uniform(0.45, 0.85)) if li == 0 else float(rng.uniform(0.20, 0.50))
        m.light_diffuse[li] = [s, s * float(rng.uniform(0.92, 1.02)), s * float(rng.uniform(0.88, 1.05))]
        m.light_ambient[li] = [float(rng.uniform(0.12, 0.30))] * 3

    # 5. Start arm at HIGH SCAN pose (with slight random jitter so policy sees varied initial viewpoints!)
    q_high = np.deg2rad([
        float(rng.uniform(-12.0, 12.0)),
        -50.0 + float(rng.uniform(-4.0, 4.0)),
        10.0 + float(rng.uniform(-4.0, 4.0)),
        100.0 + float(rng.uniform(-5.0, 0.0)),
        -90.0 + float(rng.uniform(-6.0, 6.0)),
    ])
    q_init = np.append(q_high, -0.10)
    d.qpos[ids.qadr_arm] = q_init
    d.qvel[:] = 0.0
    d.ctrl[:] = q_init
    m.actuator_forcerange[5] = [-GRIP_TORQUE, GRIP_TORQUE]
    mujoco.mj_forward(m, d)

    return EpisodeMeta(
        n_active=n_active,
        slot_active=slot_active,
        slot_fragile=slot_fragile,
        slot_squeeze_thr=slot_sq,
        slot_impact_thr=slot_imp,
        slot_width=slot_w,
        slot_height=slot_h,
        slot_sym=slot_sym,
        slot_kind=slot_kinds,
        box_center_xy=np.array([bx, by], dtype=np.float32),
        box_yaw=byaw,
        box_inner_xy=np.array([ix, iy], dtype=np.float32),
        box_rim_z=float(floor_t + wall_h),
        box_shape=box_shape,
        cam_err_t=err_t.astype(np.float32),
        cam_err_rot_deg=err_deg.astype(np.float32),
    )
