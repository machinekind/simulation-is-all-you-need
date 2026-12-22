"""SO-101 CAD/URDF model builder for kinematics, self-collision checks, and Kinect calibration."""
from __future__ import annotations

import json
from dataclasses import dataclass

import mujoco
import numpy as np

from . import ROOT, URDF
from .camera import CameraModel

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINTS = ARM_JOINTS + ["gripper"]

# Gripper pad boxes in the gripper_link frame at jaw angle 0 (from jaw-tip mesh bounds).
FIXED_PAD = dict(lo=[-0.0200, -0.0080, -0.1040], hi=[-0.0079, 0.0080, -0.0760])
MOVING_PAD = dict(lo=[0.0079, -0.0080, -0.1050], hi=[0.0200, 0.0080, -0.0760])
PALM = dict(lo=[-0.0300, -0.0190, -0.0700], hi=[0.0079, 0.0190, -0.0120])
# Control point ("TCP") = grasp center between the pads, 9 mm above the pad bottoms.
TCP_IN_GRIPPER = np.array([0.0036, -0.0002, -0.095])
GRASP_IN_GRIPPER = TCP_IN_GRIPPER
PAD_BOTTOM_BELOW_TCP = 0.009


def calibrated_limits(margin_deg: float = 3.0) -> dict[str, tuple[float, float]]:
    """Joint limits (rad, URDF convention) from LeRobot calibration minus `margin_deg`."""
    from pathlib import Path
    candidates = [
        Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json",
        ROOT / "calibration/robots/so_follower/my_follower.json",
        ROOT / "calibration/robots/so_follower/my_follower.example.json",
    ]
    cal_file = next((p for p in candidates if p.exists()), None)
    if cal_file is None:
        raise FileNotFoundError(
            "No SO-101 calibration file found. Run lerobot-calibrate first (see README.md)."
        )
    cal = json.loads(cal_file.read_text())
    out = {}
    for j in ARM_JOINTS:
        c = cal[j]
        half = (c["range_max"] - c["range_min"]) / 2 * 2 * np.pi / 4095 - np.deg2rad(margin_deg)
        if j == "wrist_roll":
            half = np.deg2rad(170.0)
        out[j] = (-half, half)
    out["gripper"] = (-0.1745, 1.7453)
    return out


@dataclass
class SceneIds:
    table_geom: int
    gripper_body: int
    jaw_body: int
    tcp_site: int
    grasp_site: int
    camera: int
    qadr_arm: np.ndarray
    dadr_arm: np.ndarray
    wrist_camera: int = -1


def renderer(model, height, width, depth: bool = False):
    """mujoco.Renderer with back-face culling disabled for STL mesh rendering."""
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
    """MuJoCo camera intrinsics matching native-pixel window `roi` at `render_size`."""
    x0, y0, w, h = roi
    ci = camera.intr.crop(x0, y0, w, h)
    rw, rh = render_size or (w, h)
    s = rw / w
    return dict(
        resolution=[rw, rh],
        sensor_size=[rw * 1e-5, rh * 1e-5],
        focal_length=[ci.fx * s * 1e-5, ci.fy * s * 1e-5],
        principal_length=[-(ci.cx * s + 0.5 - rw / 2) * 1e-5, -(ci.cy * s + 0.5 - rh / 2) * 1e-5],
    )


def mj_camera_quat(T_rc) -> np.ndarray:
    R_mj = np.asarray(T_rc)[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_mj.reshape(-1))
    return q


def _quat_T(pos, quat) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.reshape(3, 3), pos
    return T


WRIST_MOUNT_IN_GRIPPER = _quat_T(
    [-0.0150, 0.0240, -0.0315],
    [0.4997981226682881, -0.5001999599912927, 0.4998017973423795, -0.5001999599912927],
)
WRIST_CAMBODY_IN_MOUNT = _quat_T(
    [-0.04941, -0.03813, 0.0175],
    [0.37978693649389456, -0.5964584309361936, -0.37978833153177, -0.596456240026065],
)


def wrist_camera_nominal() -> np.ndarray:
    """Nominal OpenCV optical frame of the wrist camera in `gripper_link` coordinates."""
    Tc = WRIST_MOUNT_IN_GRIPPER @ WRIST_CAMBODY_IN_MOUNT
    z = Tc[:3, 2]
    x = Tc[:3, 0]
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = Tc[:3, 3] + 0.0273 * z
    tips = np.array([0.0, 0.0, -0.10])
    if (T[:3, :3].T @ (tips - T[:3, 3]))[1] < 0:
        T[:3, :2] *= -1
    return T


def build(
    camera: CameraModel,
    n_blocks: int = 0,
    block_size=(0.075, 0.023, 0.013),
    render_size: tuple[int, int] | None = None,
) -> tuple[mujoco.MjModel, SceneIds]:
    """Compile the SO-101 arm + wrist camera mount + table for CAD collision checks and camera calibration."""
    del n_blocks, block_size
    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.compiler.discardvisual = False
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 640
    spec.visual.map.znear = 0.2
    spec.visual.map.zfar = 2.5
    spec.stat.extent = 1.0

    R_jg, p_jg = _jaw_frame_in_gripper()
    for b in spec.bodies:
        for g in b.geoms:
            if g.type != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            g.contype, g.conaffinity = 0, 0
            g.group = 1

    lim = calibrated_limits()
    for j in spec.joints:
        if j.name in lim:
            j.range = list(lim[j.name])

    gb = spec.body("gripper_link")
    jb = spec.body("moving_jaw_so101_v1_link")
    pad_kw = dict(contype=0, conaffinity=0, group=3, rgba=[0.9, 0.5, 0.1, 1])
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

    assets = URDF.parent / "assets"
    for name, fn, sc, T in (
        ("wrist_cam_mount", "wrist_camera_mount_so101_v1.stl", 0.001, WRIST_MOUNT_IN_GRIPPER),
        ("wrist_cam_board", "wrist_camera_so101_v1.stl", 1.0, WRIST_MOUNT_IN_GRIPPER @ WRIST_CAMBODY_IN_MOUNT),
    ):
        me = spec.add_mesh()
        me.name, me.file, me.scale = name, str(assets / fn), [sc] * 3
        g = gb.add_geom()
        g.name, g.type, g.meshname = name, mujoco.mjtGeom.mjGEOM_MESH, name
        g.pos = T[:3, 3]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, T[:3, :3].reshape(-1))
        g.quat = q
        g.contype, g.conaffinity, g.group = 0, 0, 1
        g.rgba = [0.95, 0.95, 0.92, 1] if "mount" in name else [0.1, 0.1, 0.1, 1]

    Tw = wrist_camera_nominal()
    wc = gb.add_camera()
    wc.name, wc.pos, wc.quat, wc.fovy = "wrist", Tw[:3, 3], mj_camera_quat(Tw), 53.0

    wb = spec.worldbody
    t = wb.add_geom()
    t.name, t.type = "table", mujoco.mjtGeom.mjGEOM_BOX
    t.size, t.pos = [0.5, 0.5, 0.02], [0.2, 0.0, -0.02]
    t.contype, t.conaffinity = 0, 0
    t.rgba = [0.6, 0.6, 0.6, 1]
    li = wb.add_light()
    li.pos, li.dir = [0.2, 0, 1.5], [0, 0, -1]

    cam = wb.add_camera()
    cam.name = "kinect"
    cam.pos, cam.quat = camera.T_rc[:3, 3], mj_camera_quat(camera.T_rc)
    for k, v in mj_camera_params(camera, camera.roi, render_size).items():
        setattr(cam, k, v)

    m = spec.compile()
    ids = SceneIds(
        table_geom=m.geom("table").id,
        gripper_body=m.body("gripper_link").id,
        jaw_body=m.body("moving_jaw_so101_v1_link").id,
        tcp_site=m.site("tcp").id,
        grasp_site=m.site("grasp").id,
        camera=m.camera("kinect").id,
        qadr_arm=np.array([m.jnt_qposadr[m.joint(j).id] for j in JOINTS]),
        dadr_arm=np.array([m.jnt_dofadr[m.joint(j).id] for j in JOINTS]),
        wrist_camera=m.camera("wrist").id,
    )
    return m, ids
