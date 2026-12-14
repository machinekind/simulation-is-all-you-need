"""MuJoCo scene builder for SO-101 + Orbbec Gemini 305 + Christmas ornaments + storage box."""
from __future__ import annotations

from dataclasses import dataclass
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
    WRIST_CAMBODY_IN_MOUNT,
    WRIST_MOUNT_IN_GRIPPER,
    _box,
    _jaw_frame_in_gripper,
    calibrated_limits,
    mj_camera_quat,
    wrist_camera_nominal,
)
from . import URDF
from .fragile import FragileSpec, add_piernik
from .ornaments import ORNAMENT_CATALOG, OrnamentSpec, add_ornament, add_storage_box


@dataclass
class PickingSceneIds:
    objects: list[int]          # ornament body ids (for fragile pierniki: body_a id)
    object_specs: list[OrnamentSpec]
    object_joints: list[int]    # freejoint ids
    fragile_specs: list[FragileSpec]
    box_info: dict
    box_body: int
    table_geom: int
    finger_geoms: list[int]
    gripper_body: int
    jaw_body: int
    tcp_site: int
    orbbec_cam: int
    overview_cam: int
    qadr_arm: np.ndarray
    dadr_arm: np.ndarray


def sample_ornament_layout(kinds: list[str], box_info: dict, rng: np.random.Generator,
                           x_range=(0.125, 0.255), y_range=(-0.155, 0.145),
                           r_range=(0.135, 0.270), min_gap: float = 0.012) -> list[tuple[str, tuple[float, float], float]]:
    """Sample collision-free (kind, (x, y), yaw) placements inside reachable pick zone, clear of the box."""
    bc = box_info["center_xy"]
    bh = box_info["outer_xy"] / 2.0 + 0.024  # keep ornaments comfortably clear of box walls

    approx_r = {
        "bauble_red": 0.020, "bauble_gold": 0.020, "bauble_blue": 0.020,
        "star": 0.027, "bell": 0.019, "tree": 0.020, "gift": 0.021,
        "candy_cane": 0.034, "pinecone": 0.022, "snowman": 0.019,
        "piernik_heart": 0.023, "piernik_man": 0.026, "piernik_katarzynka": 0.023,
        "random_l": 0.029, "random_cyl": 0.019, "random_box": 0.027,
    }
    order = sorted(range(len(kinds)), key=lambda i: -approx_r.get(kinds[i], 0.025))

    for _attempt in range(100):
        gap = min_gap if _attempt < 50 else max(0.008, min_gap - 0.003)
        placed: list[tuple[int, str, tuple[float, float], float, float]] = []
        ok_all = True
        for idx in order:
            kind = kinds[idx]
            rk = approx_r.get(kind, 0.025)
            found = None
            for _ in range(400):
                x = float(rng.uniform(*x_range))
                y = float(rng.uniform(*y_range))
                r = float(np.hypot(x, y))
                if not (r_range[0] <= r <= r_range[1]):
                    continue
                if abs(x - bc[0]) < bh[0] + rk and abs(y - bc[1]) < bh[1] + rk:
                    continue
                if any(np.hypot(x - px, y - py) < rk + pr + gap for _, _, (px, py), _, pr in placed):
                    continue
                yaw = float(rng.uniform(-np.pi, np.pi))
                found = (idx, kind, (x, y), yaw, rk)
                break
            if found is None:
                ok_all = False
                break
            placed.append(found)
        if ok_all:
            placed.sort(key=lambda t: t[0])
            return [(k, xy, yaw) for _, k, xy, yaw, _ in placed]
    raise RuntimeError(f"Could not find non-overlapping layout for {len(kinds)} objects")


def build_picking_scene(
    kinds: list[str] | None = None,
    box_center_xy: tuple[float, float] = (0.185, 0.115),
    box_inner_xy: tuple[float, float] = (0.105, 0.105),
    box_wall_h: float = 0.036,
    seed: int = 42,
    timestep: float = 0.001,
    orbbec_fovy_deg: float = 55.0,
) -> tuple[mujoco.MjModel, PickingSceneIds]:
    """Build SO-101 + Orbbec Gemini 305 + festive ornaments + open-top storage box."""
    rng = np.random.default_rng(seed)
    kinds = list(ORNAMENT_CATALOG[:6]) if kinds is None else list(kinds)

    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.compiler.discardvisual = False
    spec.option.timestep = timestep
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720
    # CRITICAL for close-range Orbbec Gemini 305: znear = 0.02 m (2 cm) so depth down to 4 cm is never clipped!
    spec.visual.map.znear = 0.02
    spec.visual.map.zfar = 2.5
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

    # Gripper finger pads (slightly higher elastomer friction for curved baubles & irregular ornaments)
    gb = spec.body("gripper_link")
    jb = spec.body("moving_jaw_so101_v1_link")
    pad_kw = dict(contype=1, conaffinity=1, condim=4, friction=[1.0, 0.025, 0.002], group=3,
                  rgba=[0.9, 0.5, 0.1, 1], solref=CONTACT_SOLREF, solimp=CONTACT_SOLIMP)
    _box(gb, "fixed_pad", FIXED_PAD["lo"], FIXED_PAD["hi"], **pad_kw)
    _box(gb, "palm", PALM["lo"], PALM["hi"], **pad_kw)

    lo, hi = np.array(MOVING_PAD["lo"]), np.array(MOVING_PAD["hi"])
    g = jb.add_geom()
    g.name = "moving_pad"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = (hi - lo) / 2
    g.pos = R_jg.T @ ((hi + lo) / 2 - p_jg)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_jg.T.reshape(-1))
    g.quat = q
    for k, v in pad_kw.items():
        setattr(g, k, v)

    s = gb.add_site()
    s.name, s.pos, s.group = "tcp", TCP_IN_GRIPPER, 3
    s = gb.add_site()
    s.name, s.pos, s.group = "grasp", GRASP_IN_GRIPPER, 3

    # Wrist mount + Orbbec Gemini 305 body visual (42 x 42 x 23 mm dark aluminum block zip-tied to mount)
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
    # Visual box for the Orbbec Gemini 305 body sitting just behind the optical origin
    go = gb.add_geom()
    go.name, go.type = "orbbec_305_body", mujoco.mjtGeom.mjGEOM_BOX
    go.size = [0.021, 0.021, 0.0115]
    go.pos = Tw[:3, 3] - 0.014 * Tw[:3, 2]
    qo = np.zeros(4)
    mujoco.mju_mat2Quat(qo, Tw[:3, :3].reshape(-1))
    go.quat = qo
    go.contype, go.conaffinity, go.group = 4, 0, 1
    go.rgba = [0.15, 0.16, 0.18, 1.0]

    # Orbbec Gemini 305 RGB-D optical camera (~55 deg vertical FOV, ~69 deg horizontal at 4:3)
    oc = gb.add_camera()
    oc.name = "orbbec"
    oc.pos = Tw[:3, 3]
    oc.quat = mj_camera_quat(Tw)
    oc.fovy = float(orbbec_fovy_deg)

    # Table & studio lighting
    wb = spec.worldbody
    t = wb.add_geom()
    t.name, t.type = "table", mujoco.mjtGeom.mjGEOM_BOX
    t.size, t.pos = [0.55, 0.55, 0.02], [0.2, 0.0, -0.02]
    t.contype, t.conaffinity, t.condim = 1, 1, 4
    t.friction = [0.55, 0.01, 0.0005]
    t.rgba = [0.92, 0.91, 0.89, 1.0]  # clean light tabletop (like user's white table!)
    t.solref, t.solimp = CONTACT_SOLREF, CONTACT_SOLIMP

    li1 = wb.add_light()
    li1.pos, li1.dir = [0.25, -0.25, 1.2], [-0.05, 0.2, -1.0]
    li1.diffuse = [0.75, 0.75, 0.72]
    li2 = wb.add_light()
    li2.pos, li2.dir = [0.10, 0.40, 1.0], [0.1, -0.3, -1.0]
    li2.diffuse = [0.40, 0.40, 0.42]

    # Overview 3rd-person camera for clean video inspection (captures full arm even in high scan pose)
    ov = wb.add_camera()
    ov.name = "overview"
    ov.pos = [0.56, -0.34, 0.40]
    target = np.array([0.16, 0.01, 0.09])
    fwd = target - np.array(ov.pos)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R_ov = np.stack([right, up, -fwd], axis=1)
    qov = np.zeros(4)
    mujoco.mju_mat2Quat(qov, R_ov.reshape(-1))
    ov.quat = qov
    ov.fovy = 44.0

    # Open-top storage box
    box_info = add_storage_box(wb, center_xy=box_center_xy, inner_xy=box_inner_xy, wall_h=box_wall_h)

    # Spawn ornaments & brittle pierniki cleanly in the pick zone
    layout = sample_ornament_layout(kinds, box_info, rng)
    obj_specs: list[OrnamentSpec] = []
    fragile_specs: list[FragileSpec] = []
    body_names: list[str] = []
    joint_names: list[str] = []
    for idx, (kind, xy, yaw) in enumerate(layout):
        oname = f"orn_{idx}_{kind}"
        if kind.startswith("piernik"):
            fspec, ar, ah = add_piernik(spec, oname, kind, xy, yaw=yaw)
            fragile_specs.append(fspec)
            obj_specs.append(OrnamentSpec(oname, kind, ah / 2.0 + 0.001, ar, ah))
            body_names.append(fspec.body_a)
            joint_names.append(f"{fspec.body_a}_free")
        else:
            ospec = add_ornament(wb, oname, kind, xy, yaw=yaw, rng=rng)
            obj_specs.append(ospec)
            body_names.append(ospec.name)
            joint_names.append(f"{ospec.name}_free")

    # Position servos (same STS3215 model as stacking/scene.py)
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
    ids = PickingSceneIds(
        objects=[m.body(bn).id for bn in body_names],
        object_specs=obj_specs,
        object_joints=[m.joint(jn).id for jn in joint_names],
        fragile_specs=fragile_specs,
        box_info=box_info,
        box_body=m.body("storage_box").id,
        table_geom=m.geom("table").id,
        finger_geoms=[m.geom(n).id for n in ("fixed_pad", "moving_pad", "palm")],
        gripper_body=m.body("gripper_link").id,
        jaw_body=m.body("moving_jaw_so101_v1_link").id,
        tcp_site=m.site("tcp").id,
        orbbec_cam=m.camera("orbbec").id,
        overview_cam=m.camera("overview").id,
        qadr_arm=np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS]),
        dadr_arm=np.array([m.jnt_dofadr[m.joint(j).id] for j in JOINTS]),
    )
    return m, ids
