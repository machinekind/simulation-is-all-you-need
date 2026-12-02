"""MuJoCo model of the rig: SO-101 (repo URDF) + table + six blocks + Kinect-like depth camera.

Collision design (see docs/HARDWARE_CONTRACT.md):
  * Finger pads are boxes fitted to the jaw-tip mesh bounds. The single gripper mesh's convex hull
    would fill the gap between the jaws, so gripper/jaw meshes are visual-only.
  * Arm link meshes collide with the table and blocks (not with each other); base/shoulder don't collide.
  * Blocks are box primitives so per-episode size randomization can edit the compiled model.
    Bevels (< ~1 mm, provisional) are not modelled in contact; judged negligible for a parallel-jaw
    grasp on the flat 23 mm faces. Re-check once blocks are measured.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import mujoco
import numpy as np

from . import ROOT, URDF
from .camera import CameraModel

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = ARM_JOINTS + ["gripper"]

# Gripper pad boxes in the gripper_link frame at jaw angle 0 (from mesh bounds of the jaw tips).
FIXED_PAD = dict(lo=[-0.0200, -0.0080, -0.1040], hi=[-0.0079, 0.0080, -0.0760])
MOVING_PAD = dict(lo=[0.0079, -0.0080, -0.1050], hi=[0.0200, 0.0080, -0.0760])
PALM = dict(lo=[-0.0300, -0.0190, -0.0700], hi=[0.0079, 0.0190, -0.0120])
# Control point ("TCP") = grasp centre: midway across a 23 mm grip (fixed-jaw inner face at x=-7.9 mm
# + 11.5 mm), 9 mm above the pad bottoms. The URDF gripper_frame_link (x=-7.9 mm, z=-98.1 mm) sits on the
# fixed jaw's inner face, so centring IT over a block lands the fixed pad on top of the block.
TCP_IN_GRIPPER = np.array([0.0036, -0.0002, -0.095])
GRASP_IN_GRIPPER = TCP_IN_GRIPPER
PAD_BOTTOM_BELOW_TCP = 0.009
# Contact parameters chosen by scripts/sim_validate.py (solver sweep, 60 randomized oracle episodes each):
# solref 0.005 + 2 ms blew up 3/40 when a 12-16 g block was squeezed between pads; this set: 0/60.
# Default solref 0.02 let pads/links sink blocks by mm (unphysical for wood).
CONTACT_SOLREF = [0.01, 1.0]
CONTACT_SOLIMP = [0.9, 0.99, 0.002, 0.5, 2]

# STS3215 servo model (provisional; see randomization `dynamics.servo_*`)
SERVO_KP = 30.0          # N m / rad, soft P gain -> a few mm of gravity sag, as observed on the rig
SERVO_KV = 1.0
SERVO_TORQUE = 2.9       # N m, ~stall torque at 12 V
GRIP_KP = 4.0
GRIP_TORQUE = 0.9        # LeRobot caps the gripper (Max_Torque_Limit 500/1000, Protection_Current)
ARMATURE = 0.01          # reflected rotor inertia of the 1:345 gearbox (provisional)
JOINT_DAMPING = 0.3
N_DISTRACTORS = 8          # even index: box, odd index: capsule (cable)
N_WALLS = 3                # back + two sides (wide-viewpoint mode)


def calibrated_limits(margin_deg: float = 3.0) -> dict[str, tuple[float, float]]:
    """Joint limits (rad, URDF convention) from the arm's LeRobot calibration, minus the same 3 degree
    margin scripts/arm_ui.py uses. LeRobot DEGREES mode puts 0 at the middle of the calibrated range.
    These are wider than the URDF limits for the pitch joints and set the reachable stack height."""
    cal_file = ROOT / "calibration/robots/so_follower/my_follower.json"
    cal = json.loads(cal_file.read_text())
    out = {}
    for j in ARM_JOINTS:
        c = cal[j]
        half = (c["range_max"] - c["range_min"]) / 2 * 2 * np.pi / 4095 - np.deg2rad(margin_deg)
        if j == "wrist_roll":
            half = np.deg2rad(170.0)  # arm_ui convention for the continuous wrist
        out[j] = (-half, half)
    out["gripper"] = (-0.1745, 1.7453)
    return out


@dataclass
class SceneIds:
    blocks: list[int]           # body ids
    block_geoms: list[int]
    block_joints: list[int]
    table_geom: int
    finger_geoms: list[int]
    arm_geoms: list[int]
    gripper_body: int
    jaw_body: int
    tcp_site: int
    grasp_site: int
    camera: int
    distractors: list[int]
    walls: list[int]
    qadr_arm: np.ndarray
    dadr_arm: np.ndarray
    wrist_camera: int = -1
    near_wall: int = -1


def renderer(model, height, width, depth=False):
    """mujoco.Renderer with back-face culling OFF: the moving-jaw STL has inconsistent face winding, so with
    culling most of the jaw would vanish from RGB and, worse, from the simulated depth."""
    r = mujoco.Renderer(model, height, width)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
    if depth:
        r.enable_depth_rendering()
    return r


def _box(body, name, lo, hi, **kw):
    lo, hi = np.asarray(lo), np.asarray(hi)
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = (hi - lo) / 2
    g.pos = (hi + lo) / 2
    for k, v in kw.items():
        setattr(g, k, v)
    return g


def _jaw_frame_in_gripper() -> tuple[np.ndarray, np.ndarray]:
    m = mujoco.MjModel.from_xml_path(str(URDF))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g, j = m.body("gripper_link").id, m.body("moving_jaw_so101_v1_link").id
    Rg, Rj = d.xmat[g].reshape(3, 3), d.xmat[j].reshape(3, 3)
    return Rg.T @ Rj, Rg.T @ (d.xpos[j] - d.xpos[g])


def mj_camera_params(camera: CameraModel, roi, render_size):
    """MuJoCo camera intrinsics (resolution, sensor size, focal and principal lengths) that render exactly the
    native-pixel window `roi` of the Kinect at render_size. Conventions verified by sim_validate::check_camera."""
    x0, y0, w, h = roi
    ci = camera.intr.crop(x0, y0, w, h)
    rw, rh = render_size or (w, h)
    s = rw / w
    return dict(resolution=[rw, rh], sensor_size=[rw * 1e-5, rh * 1e-5],
                focal_length=[ci.fx * s * 1e-5, ci.fy * s * 1e-5],
                # MuJoCo's principal point is an offset from the image centre, sign-flipped vs OpenCV, with
                # pixel centres at +0.5 (OpenCV: integers)
                principal_length=[-(ci.cx * s + 0.5 - rw / 2) * 1e-5, -(ci.cy * s + 0.5 - rh / 2) * 1e-5])


def mj_camera_quat(T_rc) -> np.ndarray:
    R_mj = np.asarray(T_rc)[:3, :3] @ np.diag([1.0, -1.0, -1.0])   # OpenCV optical -> MuJoCo camera (-z)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_mj.reshape(-1))
    return q


def _add_camera(wb, name, camera: CameraModel, render_size):
    cam = wb.add_camera()
    cam.name = name
    cam.pos, cam.quat = camera.T_rc[:3, 3], mj_camera_quat(camera.T_rc)
    for k, v in mj_camera_params(camera, camera.roi, render_size).items():
        setattr(cam, k, v)


def _quat_T(pos, quat) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.reshape(3, 3), pos
    return T


# Wrist camera: upstream SO-ARM100 Simulation/SO101/so101_new_calib_camera.xml (Hex-Nut mount, 32x32 UVC module;
# ours is the 38x38 HBV-W20217 board on the same 27 mm hole pattern). Body poses in the gripper_link frame.
WRIST_MOUNT_IN_GRIPPER = _quat_T([-0.0150, 0.0240, -0.0315],
                                 [0.4997981226682881, -0.5001999599912927, 0.4998017973423795, -0.5001999599912927])
WRIST_CAMBODY_IN_MOUNT = _quat_T([-0.04941, -0.03813, 0.0175],
                                 [0.37978693649389456, -0.5964584309361936, -0.37978833153177, -0.596456240026065])


def wrist_camera_nominal() -> np.ndarray:
    """Nominal OpenCV optical frame of the wrist camera in the gripper_link frame. The upstream camera mesh has
    its lens barrel along body +z with the tip at z = 26.3 mm, so the optical axis is body +z and the centre of
    projection sits ~1 mm in front of the tip. Image 'down' is chosen so the jaws appear at the bottom of the
    image, as in the real frames (reports/wristcam/); x = y cross z then follows."""
    Tc = WRIST_MOUNT_IN_GRIPPER @ WRIST_CAMBODY_IN_MOUNT
    z = Tc[:3, 2]
    x = Tc[:3, 0]
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = Tc[:3, 3] + 0.0273 * z
    tips = np.array([0.0, 0.0, -0.10])      # jaw tips must project below the image centre
    if (T[:3, :3].T @ (tips - T[:3, 3]))[1] < 0:
        T[:3, :2] *= -1                      # roll by 180 deg about the optical axis
    return T


def build(camera: CameraModel, n_blocks: int = 6, block_size=(0.075, 0.023, 0.013),
          timestep: float = 0.001, render_size: tuple[int, int] | None = None,
          extra_cameras: int = 0) -> tuple[mujoco.MjModel, SceneIds]:
    spec = mujoco.MjSpec.from_file(str(URDF))
    # Keep non-colliding geoms: the gripper/jaw/shoulder meshes are made visual-only below (box pads do the
    # gripper's contact), and the URDF default discardvisual=true would otherwise delete them, removing the
    # fingers and gripper body from renders AND from the simulated Kinect depth.
    spec.compiler.discardvisual = False
    spec.option.timestep = timestep
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 640
    # Tight clip planes (relative to extent=1 m): no ARB_clip_control on macOS, so depth precision
    # depends on the far/near ratio. 0.2-2.5 m covers the Kinect's 0.5 m minimum and the workspace.
    spec.visual.map.znear = 0.2
    spec.visual.map.zfar = 2.5
    spec.stat.extent = 1.0

    R_jg, p_jg = _jaw_frame_in_gripper()
    for b in spec.bodies:
        for g in b.geoms:
            if g.type != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if b.name in ("gripper_link", "moving_jaw_so101_v1_link"):
                # gripper housing / jaws: solid ONLY against the robot base (bit 4), still not against blocks or the
                # table (the pads do the grasping) -- on the real arm a retracted gripper hits the base.
                g.contype, g.conaffinity = 4, 0
            elif b.name == "shoulder_link":
                g.contype, g.conaffinity = 0, 0
            else:
                g.contype, g.conaffinity = 2, 1     # collide with table/blocks only
                g.solref, g.solimp = CONTACT_SOLREF, CONTACT_SOLIMP   # soft default let links sink 18 mm into blocks
            g.group = 1
            if b.name == "base_link":
                g.conaffinity = 1 | 4                # also catches the gripper housing / wrist-camera mount (bit 4)
    lim = calibrated_limits()
    for j in spec.joints:
        if j.name in lim:
            j.range = list(lim[j.name])
        j.armature = ARMATURE
        j.damping = [JOINT_DAMPING, 0.0, 0.0]

    gb = spec.body("gripper_link")
    jb = spec.body("moving_jaw_so101_v1_link")
    pad_kw = dict(contype=1, conaffinity=1, condim=4, friction=[0.8, 0.02, 0.001], group=3,
                  rgba=[0.9, 0.5, 0.1, 1], solref=CONTACT_SOLREF, solimp=CONTACT_SOLIMP)
    _box(gb, "fixed_pad", FIXED_PAD["lo"], FIXED_PAD["hi"], **pad_kw)
    _box(gb, "palm", PALM["lo"], PALM["hi"], **pad_kw)
    # moving pad: express the gripper-frame box in the jaw body frame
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
    # sites in group 3: hidden from renders (group 0 sites were drawn as grey balls into the depth images)
    s = gb.add_site()
    s.name, s.pos, s.group = "tcp", TCP_IN_GRIPPER, 3
    s = gb.add_site()
    s.name, s.pos, s.group = "grasp", GRASP_IN_GRIPPER, 3
    # wrist camera mount + camera board (visual only; they show in both the Kinect and the wrist view) and the
    # "wrist" render camera (fovy, pose, principal point and distortion are randomized per episode by env)
    assets = URDF.parent / "assets"
    for name, fn, sc, T in (("wrist_cam_mount", "wrist_camera_mount_so101_v1.stl", 0.001, WRIST_MOUNT_IN_GRIPPER),
                            ("wrist_cam_board", "wrist_camera_so101_v1.stl", 1.0,
                             WRIST_MOUNT_IN_GRIPPER @ WRIST_CAMBODY_IN_MOUNT)):
        me = spec.add_mesh()
        me.name, me.file, me.scale = name, str(assets / fn), [sc] * 3
        g = gb.add_geom()
        g.name, g.type, g.meshname = name, mujoco.mjtGeom.mjGEOM_MESH, name
        g.pos = T[:3, 3]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, T[:3, :3].reshape(-1))
        g.quat = q
        g.contype, g.conaffinity, g.group = 4, 0, 1     # wrist camera + mount: can hit the robot base
        g.rgba = [0.95, 0.95, 0.92, 1] if "mount" in name else [0.1, 0.1, 0.1, 1]
    Tw = wrist_camera_nominal()
    wc = gb.add_camera()
    wc.name, wc.pos, wc.quat, wc.fovy = "wrist", Tw[:3, 3], mj_camera_quat(Tw), 53.0

    wb = spec.worldbody
    t = wb.add_geom()
    t.name, t.type = "table", mujoco.mjtGeom.mjGEOM_BOX
    t.size, t.pos = [0.5, 0.5, 0.02], [0.2, 0.0, -0.02]
    t.contype, t.conaffinity, t.friction = 1, 1, [0.4, 0.005, 0.0001]
    t.rgba = [0.6, 0.6, 0.6, 1]
    t.solref, t.solimp = CONTACT_SOLREF, CONTACT_SOLIMP
    li = wb.add_light()
    li.pos, li.dir = [0.2, 0, 1.5], [0, 0, -1]

    # room walls (visual only, no physics): positioned per episode in wide-viewpoint mode, parked otherwise
    for k in range(N_WALLS):
        g = wb.add_geom()
        g.name = f"wall{k}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.01, 1.0, 1.0]                 # floor (-0.75 m) to above the camera shell
        g.pos = [5.0 + k, 5.0, 0.25]
        g.contype, g.conaffinity = 0, 0
        g.rgba = [0.85, 0.85, 0.82, 1]
        g.group = 0
    # room floor below the table (visual only): seen past the table edges when the table is narrow (env da mode)
    fl = wb.add_geom()
    fl.name, fl.type = "floor", mujoco.mjtGeom.mjGEOM_BOX
    fl.size, fl.pos = [3.0, 3.0, 0.01], [0.0, 0.0, -0.76]
    fl.contype, fl.conaffinity, fl.group = 1, 1, 0   # solid: catches blocks pushed off a narrow table
    fl.rgba = [0.45, 0.33, 0.22, 1]
    # spare static distractor geoms (clutter); positioned per episode by env, parked far away when unused
    for k in range(N_DISTRACTORS):
        g = wb.add_geom()
        g.name = f"distractor{k}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX if k % 2 == 0 else mujoco.mjtGeom.mjGEOM_CAPSULE
        g.size = [0.02, 0.02, 0.02] if k % 2 == 0 else [0.003, 0.1, 0]
        g.pos = [2.0 + k, 2.0, 0.02]
        g.contype, g.conaffinity = 1, 1
        g.rgba = [0.3, 0.3, 0.35, 1]
        g.group = 0
    # near wall (randomization scene.near_wall, off unless prob > 0): SOLID, beside the workspace like the rig's wall
    # (2026-11-29 the wrist camera scraped it); parked far away when unused. Arm contact ends the episode (env).
    # own mocap body: world-body geoms moved after compile keep their compile-time collision bounds (the arm passed
    # straight through a world-body wall in tests, 2026-12-02)
    nwb = wb.add_body()
    nwb.name, nwb.mocap, nwb.pos = "near_wall_body", True, [6.0, 6.0, 0.25]
    nw = nwb.add_geom()
    nw.name, nw.type = "near_wall", mujoco.mjtGeom.mjGEOM_BOX
    nw.size, nw.pos = [0.45, 0.01, 0.45], [0.0, 0.0, 0.0]
    nw.contype, nw.conaffinity = 1, 7               # 2 = arm links, 4 = gripper / jaw / wrist-camera meshes
    nw.rgba = [0.85, 0.85, 0.82, 1]
    nw.group = 0
    bx, by, bz = block_size
    for i in range(n_blocks):
        b = wb.add_body()
        b.name = f"block{i}"
        b.pos = [0.15 + 0.03 * i, 0.3, bz / 2]
        fj = b.add_freejoint()
        fj.name = f"block{i}_free"
        geom = b.add_geom()
        geom.name, geom.type = f"block{i}_geom", mujoco.mjtGeom.mjGEOM_BOX
        geom.size = [bx / 2, by / 2, bz / 2]
        geom.density = 600
        geom.contype, geom.conaffinity, geom.condim = 1, 1, 4
        geom.friction = [0.45, 0.005, 0.0001]
        geom.rgba = [0.85, 0.7, 0.45, 1]
        geom.solref, geom.solimp = CONTACT_SOLREF, CONTACT_SOLIMP

    # actuators: position servos (kp, kv) with torque limits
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

    for k in range(1 + extra_cameras):        # "kinect" (+ "kinect_b", ... for multi-view training)
        _add_camera(wb, "kinect" if k == 0 else f"kinect_{chr(ord('a') + k)}", camera, render_size)

    m = spec.compile()
    ids = SceneIds(
        blocks=[m.body(f"block{i}").id for i in range(n_blocks)],
        block_geoms=[m.geom(f"block{i}_geom").id for i in range(n_blocks)],
        block_joints=[m.joint(f"block{i}_free").id for i in range(n_blocks)],
        table_geom=m.geom("table").id,
        finger_geoms=[m.geom(n).id for n in ("fixed_pad", "moving_pad", "palm")],
        arm_geoms=[i for i in range(m.ngeom) if m.geom_contype[i] == 2],
        gripper_body=m.body("gripper_link").id,
        jaw_body=m.body("moving_jaw_so101_v1_link").id,
        tcp_site=m.site("tcp").id,
        grasp_site=m.site("grasp").id,
        camera=m.camera("kinect").id,
        distractors=[m.geom(f"distractor{k}").id for k in range(N_DISTRACTORS)],
        walls=[m.geom(f"wall{k}").id for k in range(N_WALLS)],
        near_wall=m.geom("near_wall").id,
        qadr_arm=np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS]),
        dadr_arm=np.array([m.jnt_dofadr[m.joint(j).id] for j in JOINTS]),
        wrist_camera=m.camera("wrist").id,
    )
    # The compiler flags world-body geoms whose rotation equals the body's as "sameframe" and then never
    # recomputes their orientation from geom_quat. We rotate these per episode (table tilt, distractor yaw,
    # side walls), so force the full pose computation for them.
    for g in [ids.table_geom, *ids.distractors, *ids.walls]:
        m.geom_sameframe[g] = 0
    return m, ids
