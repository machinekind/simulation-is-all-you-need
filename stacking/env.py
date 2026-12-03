"""Gymnasium environment: SO-101 block stacking in MuJoCo with Kinect-like depth.

Information boundary (enforced here, checked by scripts/sim_validate.py::check_no_leak):
  obs["proprio"], obs["goal"], obs["depth"], obs["cam"]   -> actor (all available on hardware)
  obs["priv"]                                             -> critic / diagnostic state policy only
The actor's goal uses the depth-estimated stack level (stacking/perception.py), never sim state.
Simulator state drives rewards, termination and the critic.

Curriculum stages:
  1 grasp and lift one block           2 place onto a fixed base block
  3 randomized source and base poses   4 three-block stacks          5 six-block stacks
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import gymnasium as gym
import mujoco
import numpy as np

from .camera import CameraModel, Intrinsics, look_at, perturb, rotvec_to_R
from .config import camera_config, load, nominal, sample
from .control import ShiftedKinematics,  CartesianController, Kinematics, grip_frac_to_rad, wrap_pi2
from .obs import N_GOAL, N_PROPRIO, History, build_goal, build_proprio
from .servo import FRICTION_TC, GoalFilter, ServoProfile, load_sysid
from .perception import StackLevelEstimator
from .preprocess import DepthPreprocessor
from .scene import JOINTS, build
from .scene import mj_camera_params, mj_camera_quat, wrist_camera_nominal
from .scene import renderer as scene_renderer
from .sim_appearance import KinectGapModel, WristCameraModel, randomize_appearance
from .sensor_model import KinectToFModel
from .wrist import EstimatorNoise, LensRemap, normalize, vfov_from_hfov

PARK = np.array([0.62, 0.42])  # inactive blocks wait here: on the table, outside the camera ROI
HOME_TCP = (0.16, 0.10, 0.07)


@dataclass
class EpisodeStats:
    grasps: int = 0
    lifts: int = 0
    placed_stable: int = 0
    placed_aligned: int = 0
    drops: int = 0
    hangs: int = 0                                   # task_v2: lifted block hanging from the jaws (episode ended)
    collapse: bool = False
    disturbances: int = 0
    tower_touch: int = 0                             # v3: steps the arm / held block touched the tower outside the set-down
    other_moved: int = 0                             # v3: loose blocks pushed > 5 mm (not the one being grasped)
    arm_collisions: int = 0
    wall_hit: bool = False                           # scene.near_wall: arm touched the near wall (episode ended)
    done: bool = False                               # stage 6: the arm held still at home (the done state)
    done_premature: bool = False                     # stage 6: ... while a pickable block was left (tower not full)
    left_at_end: int = 0                             # stage 6: pickable blocks left when the episode ended
    max_level: int = 0
    success: bool = False
    timeout: bool = False
    place_err_xy: list = field(default_factory=list)
    place_err_yaw: list = field(default_factory=list)
    steps: int = 0
    sim_unstable: bool = False
    reward: dict = field(default_factory=dict)       # summed reward components


def _quat_yaw(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def _obb_overlap(a, b, clear):
    """2D oriented-rectangle overlap (separating axis). a, b = (x, y, yaw, hx, hy)."""
    def axes(r):
        c, s = np.cos(r[2]), np.sin(r[2])
        return [np.array([c, s]), np.array([-s, c])]

    def corners(r):
        c, s = np.cos(r[2]), np.sin(r[2])
        hx, hy = r[3] + clear / 2, r[4] + clear / 2
        return np.array([[r[0] + c * x - s * y, r[1] + s * x + c * y] for x in (-hx, hx) for y in (-hy, hy)])

    ca, cb = corners(a), corners(b)
    for ax in axes(a) + axes(b):
        pa, pb = ca @ ax, cb @ ax
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


def _jaw_strips(fp):
    """The two jaw-pad strips of a block footprint (x, y, yaw, hx, hy) as footprints (same as graspable())."""
    x, y, yaw = fp[:3]
    c, s_ = np.cos(yaw), np.sin(yaw)
    return [(x - s_ * o, y + c * o, yaw, 0.010, 0.0125) for o in (-0.024, 0.024)]


class StackingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, stage: int = 1, obs_mode: str = "state", rand: str = "full", seed: int | None = None,
                 channels: str = "depth_mask", task_cfg: str = "task_v1", rand_cfg: str = "randomization_v1",
                 eval_mode: bool = False, viewpoint: str = "fixed", n_views: int = 1, wrist: bool = False,
                 da: bool = False, full_lift_horizon: bool = False, calib_noise: bool = False,
                 servo: str = "legacy", hist: int = 0, ctrl_i: float = 0.0,
                 grip: str = "absolute", block_steps: int | None = None, expert: bool = False,
                 expert_grasp: bool = False, timeout_penalty: float = 0.0,
                 calib_dz: float = 0.03, wrist_camfx: bool = False, floor_place_prob: float = 0.0,
                 wrist_size: int | None = None):
        """wrist_camfx (da mode): real-camera degradations of the wrist RGB (sim_appearance.WristCameraModel).
        viewpoint="wide": every episode samples camera pose(s) from the front-and-above shell in
        randomization_v1.yaml::viewpoint (n_views independent cameras of the same scene, for multi-view
        training). viewpoint="fixed": the calibrated/nominal camera with small perturbations (original setup).
        wrist=True (depth mode): adds obs["wrist"], normalised inverse depth from the gripper camera with a
        randomized lens and mount and a monocular-estimator error model (stacking/wrist.py).
        da=True (wide viewpoints + wrist): Depth-Anything pipeline. The env additionally emits RGB renders
        obs["kinect_rgb*"] (3, R, R) and obs["wrist_rgb"] (3, WR, WR), uint8, applies the measured Kinect saturation
        gap model and randomizes colours / lighting (stacking/sim_appearance.py). obs["wrist"] is then a zero
        placeholder: stacking/da_obs.DAProcessor (trainer / hardware, GPU, frozen Depth Anything) turns the RGB into
        the wrist input and fills the Kinect gaps -- the same code on the robot."""
        super().__init__()
        self.stage, self.obs_mode, self.eval_mode = stage, obs_mode, eval_mode
        self.wrist_camfx = bool(wrist_camfx)
        # stage 2: share of episodes that start with an EMPTY stack spot -- the held block goes on the table there
        # (tower level 0), the second block lies loose; the episode ends after that one placement
        self.floor_place_prob = float(floor_place_prob)
        self.viewpoint, self.n_views = viewpoint, (n_views if viewpoint == "wide" else 1)
        self.wrist = bool(wrist and obs_mode == "depth")
        self.da = bool(da and self.wrist and viewpoint == "wide")
        # per-block step budget (task default 120 = 12 s). With the identified (real) servo speed a scripted pick and
        # place needs 12-19 s, so the place stages need more (train.py --block-steps)
        self.block_steps = block_steps
        self.timeout_penalty = float(timeout_penalty)
        # calib_noise frame-height error (m, uniform +-): 0.03 = table height never calibrated. The controller's
        # z >= 3 mm bound (task workspace) is only ~3.5 mm below grasp height, so a frame error below about -3.5 mm
        # makes table grasps impossible; after a hardware touch-off the residual is a few mm (e.g. 0.004)
        self.calib_dz = float(calib_dz)
        self.full_lift_horizon = full_lift_horizon    # stage 1 gets the full per-block budget (12 s), not half
        self.table_ext = None
        # calib_noise: per episode the robot's SELF-model is wrong, as on real hardware -- joint calibration offsets
        # (reported and commanded angles off by a few degrees) and a base-height offset (the kinematic frame sits
        # +-3 cm off the table). Physics stays true; proprio and the controller live in the believed frame, so the
        # final approach has to come from the cameras. Labels / priv use the true state.
        self.calib_noise = calib_noise
        # servo="sysid": the identified STS3215 command path (stacking/servo.py, config/servo_sysid.yaml): host goal
        # filter at 100 Hz -> firmware velocity/acceleration profile -> position loop with friction, randomised per
        # episode around the measured values. "legacy": the original per-step linear ramp (old checkpoints).
        # hist > 0: obs["hist"], the last `hist` steps of measured joints, commands and actions (obs.History), so
        # the policy can infer how THIS arm responds (lag, sag, speed) instead of acting for the average arm.
        self.servo_mode, self.n_hist = servo, int(hist)
        self.sysid = load_sysid() if servo == "sysid" else None
        self.history = History(self.n_hist) if self.n_hist else None
        self.q_off = np.zeros(5)
        self.WR = 128                  # wrist render size (square, wider than the lens; remapped to S x S)
        self.WR_RGB = 256              # da mode: wrist RGB size -- at 128 px the white jaws vanish in Depth Anything
        self._wrist_rgb_renderer = None
        self._wrist_renderer = None
        self.rand_scale = 1.0          # >1 extrapolates uniform ranges (held-out parameter combinations)
        self.task = load(task_cfg)
        self.rcfg = load(rand_cfg)
        self.profile = self.rcfg["profiles"][rand]
        self.rand_name = rand
        self.rng = np.random.default_rng(seed)
        cam_cfg = camera_config()
        self.cam_nom = CameraModel.from_config(cam_cfg)
        self.S = cam_cfg["roi"]["policy_size"][0]
        self.WS = int(wrist_size or self.S)      # wrist input size (da mode only: DAProcessor wrist_S fills it)
        self.vp = self.rcfg.get("viewpoint", {})
        self.R = int(self.vp.get("render_px", 128)) if viewpoint == "wide" else None
        self.model, self.ids = build(self.cam_nom, n_blocks=self.task["block"]["count"],
                                     block_size=self.task["block"]["size_xyz"],
                                     render_size=(self.R, self.R) if self.R else None,
                                     extra_cameras=self.n_views - 1)
        self.cam_names = ["kinect"] + [f"kinect_{chr(ord('a') + k)}" for k in range(1, self.n_views)]
        self.cam_ids = [self.model.camera(n).id for n in self.cam_names]
        self.m0 = copy.deepcopy(self.model)            # pristine copy for per-episode edits
        self.data = mujoco.MjData(self.model)
        self.kin_true = Kinematics()              # ground truth (resets, labels)
        self.kin = ShiftedKinematics(0.0)         # the robot's belief (proprio, controller); dz set per episode
        self.ctrl = CartesianController.from_task(self.kin, self.task)
        if self.sysid is not None:              # same per-step joint cap as the hardware (HwLimits.max_joint_step_deg)
            self.ctrl.max_joint_step = np.deg2rad(6.0)
        self.ctrl.grip_binary = grip == "binary"   # open/close switch with a fixed squeeze (control.GRIP_SQUEEZE_RAD)
        self.ctrl.i_gain = float(ctrl_i)        # integral goal correction (CartesianController.i_gain; also on hardware)
        self.dt = 1.0 / self.task["control"]["rate_hz"]
        self.n_sub = int(round(self.dt / self.model.opt.timestep))
        self.bsize0 = np.array(self.task["block"]["size_xyz"])
        self.nb = self.task["block"]["count"]
        ws = self.task["workspace"]
        self.stack_c0 = np.array(ws["stack_region"]["center"])
        self.pre = DepthPreprocessor(self.cam_nom, self.S, channels, ref_point=(*self.stack_c0, 0.03))
        self.est = StackLevelEstimator(self.pre)
        self._renderer = None
        self.grip_open_rad = grip_frac_to_rad(1.0)
        self._grip_table = self._jaw_gap_table()
        self._home_q = None

        n_prop, n_goal = N_PROPRIO, N_GOAL
        n_priv = 12 * self.nb + 12
        spaces = {
            "proprio": gym.spaces.Box(-np.inf, np.inf, (n_prop,), np.float32),
            "goal": gym.spaces.Box(-np.inf, np.inf, (n_goal,), np.float32),
            "priv": gym.spaces.Box(-np.inf, np.inf, (n_priv,), np.float32),
            # goal with the TRUE stack level: sim-only, for the privileged teacher (the actor's goal may carry an
            # estimate or 0). Not available on hardware; never fed to the actor.
            "goal_true": gym.spaces.Box(-np.inf, np.inf, (n_goal,), np.float32),
        }
        self.expert = None
        if expert:      # scripted privileged expert's action + validity flag: imitation target only, never an input
            from .expert import ScriptedExpert
            self.expert = ScriptedExpert(self)
            self.expert_phases = ("carry", "release", "retreat", "done") + \
                (("approach", "close") if expert_grasp else ())
            spaces["expert"] = gym.spaces.Box(-np.inf, np.inf, (6,), np.float32)
        if self.history is not None:
            spaces["hist"] = gym.spaces.Box(-np.inf, np.inf, (self.history.dim,), np.float32)
        # stage 6 sim-only labels for auxiliary losses (never an actor input): done state (nothing pickable left /
        # tower full), tower level / 6, pickable blocks left / 6, a block in the jaws. Zeros in other stages.
        spaces["build_label"] = gym.spaces.Box(-np.inf, np.inf, (4,), np.float32)
        # stage 6 sim-only aim label (aux loss): gripper-frame offset x10 to where the expert is going -- target block
        # centre from the TCP (not holding) or the support top from the held block's bottom (holding) -- [sin, cos] 2*yaw
        # error, valid, expert closing now, holding
        spaces["aim_label"] = gym.spaces.Box(-np.inf, np.inf, (8,), np.float32)
        if obs_mode == "depth":
            for k in range(self.n_views):           # depth, cam (view 0, acts) / depth_b, cam_b (view 1, losses)
                sfx = "" if k == 0 else "_" + chr(ord("a") + k)
                spaces["depth" + sfx] = gym.spaces.Box(-3, 3, (self.pre.n_channels, self.S, self.S), np.float32)
                spaces["cam" + sfx] = gym.spaces.Box(-np.inf, np.inf, (17,), np.float32)
            if self.wrist:
                spaces["wrist"] = gym.spaces.Box(-5, 5, (1, self.WS if self.da else self.S, self.WS if self.da else self.S), np.float32)
                spaces["wrist_label"] = gym.spaces.Box(-np.inf, np.inf, (10,), np.float32)
            if self.da:
                for k in range(self.n_views):
                    sfx = "" if k == 0 else "_" + chr(ord("a") + k)
                    spaces["kinect_rgb" + sfx] = gym.spaces.Box(0, 255, (3, self.R, self.R), np.uint8)
                spaces["wrist_rgb"] = gym.spaces.Box(0, 255, (3, self.WR_RGB, self.WR_RGB), np.uint8)
        self.observation_space = gym.spaces.Dict(spaces)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)

    # ------------------------------------------------------------------ helpers
    def _jaw_gap_table(self):
        """Pad gap (m) as a function of jaw angle, from the compiled model's kinematics."""
        m, d = self.model, mujoco.MjData(self.model)
        ga, gb = self.ids.finger_geoms[0], self.ids.finger_geoms[1]
        angs = np.linspace(-0.17, 1.7, 60)
        gaps = []
        for a in angs:
            d.qpos[self.ids.qadr_arm[5]] = a
            mujoco.mj_kinematics(m, d)
            Rg = d.xmat[self.ids.gripper_body].reshape(3, 3)
            xa = Rg.T @ (d.geom_xpos[ga] - d.xpos[self.ids.gripper_body])
            xb = Rg.T @ (d.geom_xpos[gb] - d.xpos[self.ids.gripper_body])
            gaps.append((xb[0] - m.geom_size[gb][0]) - (xa[0] + m.geom_size[ga][0]))
        return angs, np.array(gaps)

    def angle_for_gap(self, gap):
        a, g = self._grip_table
        return float(np.interp(gap, g, a))

    def _p(self, group, key, enabled=None):
        spec = self.rcfg[group][key]
        on = self.profile.get(group if group in self.profile else "scene", True) if enabled is None else enabled
        return sample(spec, self.rng, scale=self.rand_scale) if on else nominal(spec)

    @property
    def renderer(self):
        if self._renderer is None:
            x0, y0, w, h = self.cam_nom.roi
            if self.R:
                w = h = self.R
            self._renderer = scene_renderer(self.model, h, w, depth=True)
        return self._renderer

    def _block_state(self, i):
        b = self.ids.blocks[i]
        p = self.data.xpos[b].copy()
        R = self.data.xmat[b].reshape(3, 3)
        yaw = float(wrap_pi2(np.arctan2(R[1, 0], R[0, 0])))
        tilt = float(np.arccos(np.clip(abs(R[2, 2]), -1, 1)))
        return p, yaw, tilt

    def _contacts(self):
        """Per-block pad contacts, arm-link collisions, table-pad force, and stack contacts."""
        d, ids = self.data, self.ids
        pad = {ids.finger_geoms[0]: 0, ids.finger_geoms[1]: 1, ids.finger_geoms[2]: 2}
        gidx = {g: i for i, g in enumerate(ids.block_geoms)}
        touch = np.zeros((self.nb, 3), bool)
        arm_hit, pad_table = False, 0.0
        f6 = np.zeros(6)
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = c.geom1, c.geom2
            for a, b in ((g1, g2), (g2, g1)):
                if a in pad and b in gidx:
                    touch[gidx[b], pad[a]] = True
                if a in pad and b == ids.table_geom:
                    mujoco.mj_contactForce(self.model, d, k, f6)
                    pad_table = max(pad_table, abs(f6[0]))
            if (g1 in self._arm_set and (g2 in gidx or g2 in self._obstacles)) or \
               (g2 in self._arm_set and (g1 in gidx or g1 in self._obstacles)):
                arm_hit = True
        return touch, arm_hit, pad_table

    # ------------------------------------------------------------------ randomization
    def _randomize_model(self):
        m, m0, ids, P = self.model, self.m0, self.ids, self.profile
        r = self.rcfg
        # restore pristine values
        for attr in ("geom_size", "geom_rbound", "geom_aabb", "geom_friction", "geom_pos", "geom_quat", "geom_rgba",
                     "body_mass", "body_inertia", "body_ipos", "actuator_gainprm", "actuator_biasprm",
                     "actuator_forcerange", "cam_pos", "cam_quat", "cam_intrinsic", "cam_sensorsize"):
            getattr(m, attr)[:] = getattr(m0, attr)
        sc, dy, cam_on = P["scene"], P["dynamics"], P["sensor"]
        # blocks: size, mass, COM
        self.bsize = np.zeros((self.nb, 3))
        for i in range(self.nb):
            s = self.bsize0 * (self._p("scene", "block_size_scale", sc))
            self.bsize[i] = s
            g, b = ids.block_geoms[i], ids.blocks[i]
            m.geom_size[g] = s / 2
            m.geom_rbound[g] = np.linalg.norm(s / 2)
            m.geom_aabb[g][3:] = s / 2
            rho = self._p("dynamics", "block_density", dy)
            mass = rho * np.prod(s)
            m.body_mass[b] = mass
            m.body_inertia[b] = mass / 12 * np.array([s[1]**2 + s[2]**2, s[0]**2 + s[2]**2, s[0]**2 + s[1]**2])
            if dy:
                m.body_ipos[b] = self.rng.uniform(-1, 1, 3) * abs(r["dynamics"]["block_com_offset_m"]["high"]) * [1, 1, 0.3]
            m.geom_friction[g][0] = self._p("dynamics", "friction_wood_wood", dy)
        # pair-specific friction via priority: pads (2) > table (1) > blocks (0)
        for g in ids.finger_geoms:
            m.geom_priority[g] = 2
            m.geom_friction[g][0] = self._p("dynamics", "friction_finger_wood", dy)
        m.geom_priority[ids.table_geom] = 1
        m.geom_friction[ids.table_geom][0] = self._p("dynamics", "friction_wood_table", dy)
        # table tilt and height
        tilt = np.deg2rad(self._p("scene", "table_tilt_deg", sc))
        az = self.rng.uniform(0, 2 * np.pi)
        ax = np.array([np.cos(az), np.sin(az), 0.0])
        m.geom_quat[ids.table_geom] = np.concatenate([[np.cos(tilt / 2)], np.sin(tilt / 2) * ax])
        self.table_dz = self._p("scene", "table_height_m", sc)
        m.geom_pos[ids.table_geom][2] += self.table_dz
        self.table_ext = None
        if self.da:                       # real desks are narrow: random edges, floor visible past them
            r = self.rng
            x0, x1 = r.uniform(-0.35, -0.08), r.uniform(0.33, 0.75)
            yl, yr = r.uniform(0.2, 0.6), -r.uniform(0.2, 0.6)
            tg = ids.table_geom
            hx, hy = (x1 - x0) / 2, (yl - yr) / 2
            m.geom_size[tg][:2] = [hx, hy]
            m.geom_pos[tg][:2] = [(x0 + x1) / 2, (yl + yr) / 2]
            m.geom_rbound[tg] = float(np.linalg.norm(m.geom_size[tg]))
            m.geom_aabb[tg][3:] = m.geom_size[tg]
            self.table_ext = (x0, x1, yr, yl)
            fl = self.model.geom("floor").id
            # (floor height stays as built: MuJoCo's precomputed bounding boxes for static world geoms do not
            # follow runtime moves, so a moved floor silently stops colliding)
            m.geom_rgba[fl][:3] = r.uniform([0.15, 0.1, 0.05], [0.75, 0.6, 0.5])
        self._place_distractors(sc)
        # servos
        self.kp_scale = self._p("dynamics", "servo_kp_scale", dy)
        if self.sysid is not None:
            self._randomize_servos(m, dy)
        else:
            for a in range(5):
                kp = m0.actuator_gainprm[a, 0] * self.kp_scale
                m.actuator_gainprm[a, 0] = kp
                m.actuator_biasprm[a, 1] = -kp
        gf = self._p("dynamics", "gripper_force_scale", dy)
        m.actuator_forcerange[5] = m0.actuator_forcerange[5] * gf
        self.deadband = np.deg2rad(self._p("dynamics", "servo_deadband_deg", dy))
        self.speed_scale = self._p("dynamics", "servo_speed_scale", dy)
        self.grip_delay = self._p("dynamics", "gripper_delay_s", dy)
        self.act_latency = self._p("timing", "action_latency_s", dy)
        if self.da:
            randomize_appearance(m, m0, ids, self.rng)
        if self.wrist:
            self._randomize_wrist(cam_on)
        if self.viewpoint == "wide":
            self._randomize_views(cam_on)
            return
        # camera: true mount perturbation and separate calibration-estimate error
        T_true = self.cam_nom.T_rc
        T_est = self.cam_nom.T_rc
        if cam_on:
            T_true = perturb(T_true, self.rng.uniform(-1, 1, 3) * r["camera"]["mount_pos_m"]["high"],
                             np.deg2rad(self.rng.uniform(-1, 1, 3) * r["camera"]["mount_rot_deg"]["high"]))
            T_est = perturb(T_true, self.rng.normal(0, r["camera"]["calib_pos_err_m"]["std"], 3),
                            np.deg2rad(self.rng.normal(0, r["camera"]["calib_rot_err_deg"]["std"], 3)))
            fs = self._p("camera", "intrinsics_scale", True)
            m.cam_intrinsic[ids.camera][:2] = m0.cam_intrinsic[ids.camera][:2] * fs
        R_mj = T_true[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R_mj.reshape(-1))
        m.cam_pos[ids.camera], m.cam_quat[ids.camera] = T_true[:3, 3], q
        self.T_true, self.T_est = T_true, T_est
        self.cam_est = CameraModel(self.cam_nom.intr, T_est, self.cam_nom.roi)
        self.pre.cam = self.cam_est          # estimated calibration drives back-projection
        # sensor model: clean / mild / full mix
        mag, on = 1.0, cam_on
        if cam_on:
            u = self.rng.random()
            if u < self.rcfg["clean_obs_fraction"]:
                on = False
            elif u < self.rcfg["clean_obs_fraction"] + self.rcfg["mild_obs_fraction"]:
                mag = 0.3
        x0, y0, w, h = self.cam_nom.roi
        self.sensor = KinectToFModel((h, w), self.rng, enabled=on, magnitude=mag, cfg=self.rcfg)
        tm = self.rcfg["timing"]
        self.frame_lat = int(sample(tm["frame_latency_steps"], self.rng)) if cam_on else 0
        self.p_stale = self._p("timing", "stale_frame_prob", cam_on)
        self.p_missing = self._p("timing", "missing_frame_prob", cam_on)

    # ------------------------------------------------------------------ wrist camera
    def _randomize_servos(self, m, dy):
        """Identified servo model, scaled per episode (randomization_v1.yaml::servo; one draw shared by the five arm
        servos plus small per-joint spread: same servo type, unit-to-unit variation)."""
        P, g = self.sysid, lambda k: self._p("servo", k, dy)
        spread = lambda: self.rng.uniform(0.9, 1.1, 5) if dy else np.ones(5)
        self.kp_scale = g("kp_scale")             # priv slot "kp_scale - 1": the servo gain actually used this episode
        kp = P["kp"] * self.kp_scale * spread()
        kv = P["kv"] * g("kv_scale") * spread()
        fr = P["friction"] * g("friction_scale") * spread()
        arm = P["armature"] * g("armature_scale")
        dadr = [m.jnt_dofadr[m.joint(j).id] for j in JOINTS[:5]]
        for a in range(5):
            m.actuator_gainprm[a, 0] = kp[a]
            m.actuator_biasprm[a, 1] = -kp[a]
            m.actuator_biasprm[a, 2] = -kv[a]
            m.dof_frictionloss[dadr[a]] = fr[a]
            m.dof_armature[dadr[a]] = arm
            m.dof_damping[dadr[a]] = 0.0
            m.dof_solref[dadr[a]] = [FRICTION_TC, 1.0]
        vs = g("vmax_scale")
        vmax = np.append(P["vmax"] * vs * spread(), P["grip_vmax"] * vs)
        amax = np.append(P["amax"] * g("amax_scale") * np.ones(5), P["amax"] * g("amax_scale"))
        self.servo_latency = P["latency"] + g("extra_latency_s")
        self.servo_profile = ServoProfile(6, vmax, amax, self.servo_latency)
        self.servo_deadband = P["deadband"] * g("deadband_scale")

    def _randomize_wrist(self, cam_on: bool):
        """Per episode: lens (FOV, principal point, k1), mount pose on the gripper, estimator error model,
        latency, and whether the Kinect image is blanked for this episode."""
        w, m, wid = self.rcfg["wrist_camera"], self.model, self.ids.wrist_camera
        p = lambda k: self._p("wrist_camera", k, cam_on)
        hfov = float(p("hfov_deg"))
        vfov = vfov_from_hfov(hfov)
        off = (float(p("principal_offset_frac")), float(p("principal_offset_frac")))
        self.wrist_lens = LensRemap(self.WR, self.S, vfov, off, float(p("distortion_k1")))
        if self.da:                                 # same lens, full render size for the RGB that Depth Anything sees
            self.wrist_lens_rgb = LensRemap(self.WR_RGB, self.WR_RGB, vfov, off, float(p("distortion_k1")))
            # real camera degradations (blur / noise / exposure / white balance / JPEG), off in eval and without rand
            self.wrist_cam_rgb = WristCameraModel(self.rng, enabled=bool(cam_on and self.wrist_camfx))
        T = wrist_camera_nominal()
        if cam_on:
            T = perturb(T, self.rng.uniform(-1, 1, 3) * w["mount_pos_m"]["high"],
                         np.deg2rad(self.rng.uniform(-1, 1, 3) * w["mount_rot_deg"]["high"]))
        m.cam_pos[wid], m.cam_quat[wid] = T[:3, 3], mj_camera_quat(T)
        m.cam_fovy[wid] = self.wrist_lens.render_fovy
        on = cam_on and self.rng.random() >= self.rcfg["clean_obs_fraction"]
        self.wrist_noise = EstimatorNoise(self.S, self.rng, self.rcfg, enabled=on)
        self.wrist_lat = int(sample(w["frame_latency_steps"], self.rng)) if cam_on else 0
        self.wrist_p_miss = float(p("missing_frame_prob"))
        self.wrist_frames, self.wrist_last = [], None
        self.wrist_rgb_frames, self.wrist_rgb_last = [], None
        self.kinect_blank = bool(cam_on and not self.eval_mode and self.rng.random() < w["kinect_blank_prob"]["value"])
        self.wrist_info = {"hfov": hfov, "vfov": vfov, "offset": off, "T": T}

    def _render_wrist(self) -> np.ndarray:
        """Metric depth from the wrist camera (square, render FOV), near plane 1 cm just for this render."""
        if self._wrist_renderer is None:
            # reuse the Kinect renderer when it has the wrist size (wide-viewpoint mode renders 128 x 128): every
            # GL context costs hundreds of MB of host memory per worker process
            r = self.renderer
            same = (getattr(r, "height", getattr(r, "_height", 0)), getattr(r, "width", getattr(r, "_width", 0))) == (self.WR, self.WR)
            self._wrist_renderer = r if same else scene_renderer(self.model, self.WR, self.WR, depth=True)
        vm = self.model.vis.map
        zn = vm.znear
        vm.znear = 0.01
        try:
            self._wrist_renderer.update_scene(self.data, camera="wrist")
            z = self._wrist_renderer.render().astype(np.float32)
        finally:
            vm.znear = zn
        return z

    def _render_rgb(self, camera: str, znear: float | None = None) -> np.ndarray:
        """RGB render with the (shared) depth renderer: depth off for this one call, (3, H, W) uint8."""
        r = self.renderer
        vm = self.model.vis.map
        zn = vm.znear
        if znear is not None:
            vm.znear = znear
        r.disable_depth_rendering()
        try:
            r.update_scene(self.data, camera=camera)
            img = r.render().copy()
        finally:
            r.enable_depth_rendering()
            vm.znear = zn
        return img

    def _wrist_rgb_obs(self) -> np.ndarray:
        """Wrist RGB through the episode's lens, same latency / missing-frame draws as the depth path."""
        if self._wrist_rgb_renderer is None:
            self._wrist_rgb_renderer = scene_renderer(self.model, self.WR_RGB, self.WR_RGB)
        r, vm = self._wrist_rgb_renderer, self.model.vis.map
        zn = vm.znear
        vm.znear = 0.01
        try:
            r.update_scene(self.data, camera="wrist")
            rgb = r.render().copy()
        finally:
            vm.znear = zn
        img = self.wrist_lens_rgb(rgb)
        if getattr(self, "wrist_cam_rgb", None) is not None:
            img = self.wrist_cam_rgb(img)
        img = np.ascontiguousarray(img.transpose(2, 0, 1))
        self.wrist_rgb_frames = (self.wrist_rgb_frames + [img])[-3:]
        return self.wrist_rgb_frames[max(0, len(self.wrist_rgb_frames) - 1 - self.wrist_lat)]

    def _wrist_obs(self) -> np.ndarray:
        if self.da:                                 # wrist input comes from Depth Anything (DAProcessor)
            self.wrist_rgb_last = self._wrist_rgb_obs()
            return np.zeros((1, self.WS, self.WS), np.float32)
        z = self._render_wrist()
        inv = 1.0 / np.clip(z, 0.01, 3.0)
        img = normalize(self.wrist_noise(self.wrist_lens(inv)))[None]
        self.wrist_frames = (self.wrist_frames + [img])[-3:]
        if self.wrist_last is not None and self.rng.random() < self.wrist_p_miss:
            return self.wrist_last
        self.wrist_last = self.wrist_frames[max(0, len(self.wrist_frames) - 1 - self.wrist_lat)]
        return self.wrist_last

    def _wrist_label(self) -> np.ndarray:
        """Sim-only supervision target for the wrist encoder (never an actor input), in the GRIPPER frame, x10:
        nearest candidate block centre (3), its yaw relative to the gripper (sin 2d, cos 2d), in-view flag,
        support top (3), in-view flag. Flags mask the loss: what the wrist camera cannot see is not a target."""
        d, gb = self.data, self.ids.gripper_body
        Rg, pg = d.xmat[gb].reshape(3, 3), d.xpos[gb]
        Tc = self.wrist_info["T"]
        t = np.tan(np.radians(self.wrist_info["vfov"]) / 2)

        def in_view(p_g):
            c = Tc[:3, :3].T @ (p_g - Tc[:3, 3])
            return float(c[2] > 0.02 and abs(c[0] / c[2]) < t and abs(c[1] / c[2]) < t)
        _, gyaw, _ = self.kin_true.tcp_pose(d.qpos[self.ids.qadr_arm[:5]])
        tcp = d.site_xpos[self.ids.tcp_site]
        cands = [i for i in range(self.n_active) if i not in self.stack]
        out = np.zeros(10, np.float32)
        if cands:
            i = min(cands, key=lambda k: np.linalg.norm(d.xpos[self.ids.blocks[k]] - tcp))
            p, y, _ = self._block_state(i)
            pb = Rg.T @ (p - pg)
            out[:3], out[3:5], out[5] = pb * 10, [np.sin(2 * (y - gyaw)), np.cos(2 * (y - gyaw))], in_view(pb)
        top, _ = self._support_top()
        pt = Rg.T @ (top - pg)
        out[6:9], out[9] = pt * 10, in_view(pt)
        return out

    # ------------------------------------------------------------------ wide viewpoints
    def _sample_view_pose(self):
        vp, s = self.vp, getattr(self, "vp_scale", 1.0)
        c = vp.get("curriculum_center", {})

        def u(key, ckey):   # shrink [lo, hi] toward the curriculum centre by s (s = 1: the full range)
            lo, hi = vp[key]
            ctr = float(np.clip(c.get(ckey, (lo + hi) / 2), lo, hi))
            return self.rng.uniform(ctr + s * (lo - ctr), ctr + s * (hi - ctr))
        look = np.array(vp["look_at_m"]) + self.rng.uniform(-1, 1, 3) * s * vp["look_at_jitter_m"] * np.array([1, 1, 0.3])
        az = np.deg2rad(u("azimuth_deg", "azimuth_deg"))
        el = np.deg2rad(u("elevation_deg", "elevation_deg"))
        dist = u("distance_m", "distance_m")
        pos = look + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        T = look_at(pos, look)
        roll = np.deg2rad(u("roll_deg", "roll_deg"))
        T[:3, :3] = T[:3, :3] @ rotvec_to_R([0, 0, roll])       # roll about the optical axis
        return T

    def _place_walls(self, cams):
        """Room: back wall behind the robot and side walls at random distances (the home setup has walls, a door
        and a window within ~0.3-1 m), each present with p=0.8. Walls always stay BEYOND every camera (and any
        keep-clear point such as the human render camera), so they can never sit between a camera and the scene."""
        m = self.model
        cams = np.asarray(cams, float).reshape(-1, 3)
        wb, wl, wr = self.ids.walls
        for g in self.ids.walls:
            m.geom_pos[g] = [5.0, 5.0, -2.0]
        if self.rng.random() < 0.8:
            x_min = min(-0.15, cams[:, 0].min() - 0.15)
            m.geom_pos[wb] = [x_min - self.rng.uniform(0.0, 0.65), self.rng.uniform(-0.3, 0.3), 0.25]
            m.geom_quat[wb] = [1, 0, 0, 0]
        for g, sgn in ((wl, 1), (wr, -1)):
            if self.rng.random() < 0.8:
                y_min = max(0.35, (sgn * cams[:, 1]).max() + 0.15)
                m.geom_pos[g] = [self.rng.uniform(0.0, 0.5), sgn * (y_min + self.rng.uniform(0.0, 0.65)), 0.25]
                m.geom_quat[g] = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]   # rotate 90 deg: wall along x

    def _place_near_wall(self):
        """randomization scene.near_wall {prob, dist_m: [lo, hi], yaw_deg, both_sides}: a solid wall parallel to x at
        |y| = dist on the -y side (the rig's wall side; +y too with both_sides), yaw-jittered. Pushed out past every
        block on the table and skipped if a camera would end up behind it. Off (parked) when the key is missing or
        prob is 0 -- the default since 2026-12-02 (the user cleared the rig's wall)."""
        self.wall_on = False
        g = getattr(self.ids, "near_wall", -1)
        cfg = self.rcfg["scene"].get("near_wall")
        if g < 0 or not cfg or self.rng.random() >= float(cfg.get("prob", 0.0)):
            return
        m = self.model
        sgn = -1.0 if not cfg.get("both_sides", False) or self.rng.random() < 0.5 else 1.0
        dist = self.rng.uniform(*cfg.get("dist_m", [0.19, 0.26]))
        for i in range(self.nb):                       # never through a block (parked ones sit far away at y 0.42)
            p = self.data.xpos[self.ids.blocks[i]]
            if np.linalg.norm(p[:2] - PARK) > 0.1 and abs(p[1]) < 0.35:
                dist = max(dist, sgn * p[1] + np.linalg.norm(self.bsize[i][:2]) / 2 + 0.01)
        if any(sgn * c[1] > dist - 0.05 for c in getattr(self, "_cam_pos", [])):
            return
        yaw = np.deg2rad(self.rng.uniform(-1, 1) * float(cfg.get("yaw_deg", 5.0)))
        mid = m.body_mocapid[m.geom_bodyid[g]]
        self.data.mocap_pos[mid] = [0.2, sgn * (dist + 0.01), 0.25]
        self.data.mocap_quat[mid] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(m, self.data)
        self.wall_on = True
        self.wall_penalty = float(cfg.get("penalty", 5.0))

    def _wall_contact(self):
        if not getattr(self, "wall_on", False):
            return False
        g, d, m = self.ids.near_wall, self.data, self.model
        if not hasattr(self, "_robot_geoms"):          # every robot part incl. gripper, pads and the wrist camera
            blocks = set(self.ids.blocks)
            self._robot_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] != 0
                                 and m.geom_bodyid[i] not in blocks and i != g and m.geom_contype[i] != 0}
        for k in range(d.ncon):
            c = d.contact[k]
            if (c.geom1 == g and c.geom2 in self._robot_geoms) or (c.geom2 == g and c.geom1 in self._robot_geoms):
                return True
        return False

    def _randomize_views(self, cam_on: bool):
        """Per episode and per view: true pose from the shell, estimated pose (calibration error), crop around
        the projected workspace (jittered), render intrinsics for that crop, own sensor model and timing."""
        m, r = self.model, self.rcfg
        box = self.task["workspace"].get("crop_box_m") or load("camera_nominal")["roi"]["workspace_box_m"]
        corners = np.array([[x, y, z] for x in box["x"] for y in box["y"] for z in box["z"]])
        poses = [self._sample_view_pose() for _ in self.cam_ids]
        self._cam_pos = [T[:3, 3].copy() for T in poses]
        self._place_walls([T[:3, 3] for T in poses] + list(getattr(self, "keep_clear_points", [])))
        self.views = []
        for k, cid in enumerate(self.cam_ids):
            T_true = poses[k]
            T_est = perturb(T_true, self.rng.normal(0, r["camera"]["calib_pos_err_m"]["std"], 3),
                            np.deg2rad(self.rng.normal(0, r["camera"]["calib_rot_err_deg"]["std"], 3)))
            cam_est = CameraModel(self.cam_nom.intr, T_est)
            uv, _ = cam_est.project(corners)
            side = float(max(np.ptp(uv[:, 0]), np.ptp(uv[:, 1]))) * 1.05
            j = self.vp.get("crop_jitter_frac", 0.0) * side
            c = uv.min(0) + np.ptp(uv, axis=0) / 2 + self.rng.uniform(-j, j, 2)
            side = max(48.0, side + self.rng.uniform(-j, j))
            roi = (int(round(c[0] - side / 2)), int(round(c[1] - side / 2)), int(round(side)), int(round(side)))
            cam_est.roi = roi
            fs = self._p("camera", "intrinsics_scale", cam_on)
            intr_true = Intrinsics(self.cam_nom.intr.fx * fs, self.cam_nom.intr.fy * fs, self.cam_nom.intr.cx,
                                   self.cam_nom.intr.cy, self.cam_nom.intr.width, self.cam_nom.intr.height)
            pr = mj_camera_params(CameraModel(intr_true, T_true, roi), roi, (self.R, self.R))
            sc_ = self.R / roi[2]                      # pinhole of the R x R crop render (for the gap model)
            K_r = (intr_true.fx * sc_, (intr_true.cx - roi[0]) * sc_, (intr_true.cy - roi[1]) * sc_)
            m.cam_pos[cid], m.cam_quat[cid] = T_true[:3, 3], mj_camera_quat(T_true)
            m.cam_intrinsic[cid] = pr["focal_length"] + pr["principal_length"]
            m.cam_sensorsize[cid] = pr["sensor_size"]
            mag, on = 1.0, cam_on
            if cam_on:
                u = self.rng.random()
                if u < self.rcfg["clean_obs_fraction"]:
                    on = False
                elif u < self.rcfg["clean_obs_fraction"] + self.rcfg["mild_obs_fraction"]:
                    mag = 0.3
            pre = DepthPreprocessor(cam_est, self.S, self.pre.channels, ref_point=(*self.stack_c0, 0.03))
            tm = self.rcfg["timing"]
            self.views.append({
                "T_true": T_true, "cam_est": cam_est, "pre": pre, "roi": roi, "z_ref_set": False,
                "hidden": bool(self.rng.random() < self.vp.get("pose_hidden_prob", 0.0)),
                "sensor": KinectToFModel((self.R, self.R), self.rng, enabled=on, magnitude=mag, cfg=self.rcfg),
                "lat": int(sample(tm["frame_latency_steps"], self.rng)) if cam_on else 0,
                "p_skip": self._p("timing", "stale_frame_prob", cam_on) + self._p("timing", "missing_frame_prob", cam_on),
                "frames": [], "last": None, "age": 0, "K_r": K_r,
                "gaps": KinectGapModel(self.rng, (self.R, self.R), enabled=self.da and cam_on),
                "rgb_frames": [], "rgb_last": None})
        self.T_true, self.T_est = self.views[0]["T_true"], self.views[0]["cam_est"].T_rc
        self.cam_est = self.views[0]["cam_est"]
        self.sensor = self.views[0]["sensor"]

    def _view_obs(self, k):
        v = self.views[k]
        clean = self._render_depth(self.cam_names[k])
        if self.da:                                     # measured IR-saturation gaps, then the usual sensor model
            clean = v["gaps"](clean, v["K_r"], v["T_true"], self.table_dz)
            rgb = np.ascontiguousarray(self._render_rgb(self.cam_names[k]).transpose(2, 0, 1))
            v["rgb_frames"] = (v["rgb_frames"] + [rgb])[-3:]
        v["frames"] = (v["frames"] + [v["sensor"](clean, self.dt)])[-3:]
        if v["last"] is not None and self.rng.random() < v["p_skip"]:
            v["age"] += 1                               # stale / missing frame: previous image, older
            return v["last"], v["age"]
        src = v["frames"][max(0, len(v["frames"]) - 1 - v["lat"])]
        if self.da:
            v["rgb_last"] = v["rgb_frames"][max(0, len(v["rgb_frames"]) - 1 - v["lat"])]
        if not v["z_ref_set"] and (src > 0).any():      # hardware convention without a pose: first-crop median
            v["pre"].z_ref = float(np.median(src[src > 0]))
            v["z_ref_set"] = True
        v["last"], v["age"] = v["pre"](src), v["lat"]
        return v["last"], v["age"]

    def _place_distractors(self, on: bool):
        """Clutter on the table outside the workspace (+3 cm) and the robot base, inside the camera crop."""
        m, sc_cfg = self.model, self.rcfg["scene"]
        for g in self.ids.distractors:                   # park all
            m.geom_pos[g] = [3.0, 3.0, -1.0]
        if not on or "distractor_count" not in sc_cfg:
            return
        n = int(sample(sc_cfg["distractor_count"], self.rng))
        b = self.task["workspace"]["bounds"]
        boxes = [g for k, g in enumerate(self.ids.distractors) if k % 2 == 0]
        caps = [g for k, g in enumerate(self.ids.distractors) if k % 2 == 1]
        probs = sc_cfg["distractor_kind_probs"]["value"]
        kinds = list(probs)
        def clear(x, y):
            te = self.table_ext
            if te is not None and not (te[0] + 0.02 < x < te[1] - 0.02 and te[2] + 0.02 < y < te[3] - 0.02):
                return False                              # off the (narrow) table
            inside = (b["x"][0] - 0.03 < x < b["x"][1] + 0.03) and (b["y"][0] - 0.03 < y < b["y"][1] + 0.03)
            return not inside and np.hypot(x, y) > 0.12
        for _ in range(n):
            kind = self.rng.choice(kinds, p=np.array([probs[k] for k in kinds]) / sum(probs.values()))
            half = float(sample(sc_cfg["distractor_cable_len_m"], self.rng)) / 2 if kind == "cable" else 0.0
            for _try in range(100):
                x, y, yaw = self.rng.uniform(0.0, 0.42), self.rng.uniform(-0.38, 0.38), self.rng.uniform(0, np.pi)
                ends = [(x + t * half * np.cos(yaw), y + t * half * np.sin(yaw)) for t in np.linspace(-1, 1, 9)]
                if all(clear(*e) for e in ends):
                    break
            else:
                continue
            if kind == "cable" and caps:
                g = caps.pop()
                r = float(sample(sc_cfg["distractor_cable_radius_m"], self.rng))
                m.geom_size[g] = [r, half, 0]
                m.geom_rbound[g] = half + r
                q = np.zeros(4)                          # capsule axis (z) lying along the table at yaw
                mujoco.mju_euler2Quat(q, np.array([0.0, np.pi / 2, yaw]), "xyz")
                m.geom_quat[g] = q
                m.geom_pos[g] = [x, y, self.table_dz + r]
            elif boxes:
                g = boxes.pop()
                if kind == "slab":
                    sz = np.array([self.rng.uniform(0.08, 0.15), self.rng.uniform(0.06, 0.12), self.rng.uniform(0.006, 0.012)])
                else:
                    sz = np.array([float(sample(sc_cfg["distractor_box_size_m"], self.rng)) for _ in range(3)]) / 2
                m.geom_size[g] = sz
                m.geom_rbound[g] = np.linalg.norm(sz)
                m.geom_aabb[g][3:] = sz
                m.geom_quat[g] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                m.geom_pos[g] = [x, y, self.table_dz + sz[2]]
            m.geom_rgba[g][:3] = self.rng.uniform(0.1, 0.9, 3)

    # ------------------------------------------------------------------ reset
    def _place_block(self, i, pos, yaw, quat=None):
        qa = self.model.jnt_qposadr[self.ids.block_joints[i]]
        self.data.qpos[qa:qa + 3] = pos
        self.data.qpos[qa + 3:qa + 7] = _quat_yaw(yaw) if quat is None else quat
        da = self.model.jnt_dofadr[self.ids.block_joints[i]]
        self.data.qvel[da:da + 6] = 0

    def _footprint(self, i, p=None, y=None):
        if p is None:
            p, y, _ = self._block_state(i)
        return (p[0], p[1], y, self.bsize[i][0] / 2, self.bsize[i][1] / 2)

    def pickable(self, i, strips=False):
        """Block i can be picked up and stacked by a gripper-down grasp: lying flat-ish (tilt <= 30 deg -- a block
        standing on its long edge is not), inside the reach ring and the rig's TCP area, on the table / a block (not
        fallen to the floor), and not covered by a higher block. strips=True (graspable) also asks for free jaw strips.
        Stage 6's done rule and the expert's targets use this: a jaw-blocked but uncovered block is still pickable
        (the expert tries it), a covered one becomes pickable once the block on top is gone."""
        p, y, tilt = self._block_state(i)
        if tilt > np.deg2rad(30):
            return False
        if p[2] < self.table_dz:                      # fell off the table (narrow-table da scenes)
            return False
        pr = self.task["workspace"]["pick_region"]
        r_hi = pr["r"][1] if self.stage == 6 else pr["r"][1] + 0.005     # build: a block pushed to r 0.281 was unreachable
        if "r" in pr and not (pr["r"][0] - 0.01 <= np.hypot(p[0], p[1]) <= r_hi):
            return False                              # out of reach (v3 blocks in view beyond the reach ring)
        bx = self.task["workspace"]["bounds"]
        if not (bx["x"][0] + 0.005 <= p[0] <= bx["x"][1] - 0.005 and bx["y"][0] + 0.005 <= p[1] <= bx["y"][1] - 0.005):
            return False                              # outside the rig's allowed TCP area: can't centre the jaws on it
        bot = p[2] - self.bsize[i][2] / 2
        fp = self._footprint(i, p, y)
        if not strips:
            for j in range(self.n_active):
                if j == i or j == getattr(self, "in_hand_now", None):
                    continue
                q, yj, _ = self._block_state(j)
                if q[2] > p[2] + 0.005 and _obb_overlap(fp, self._footprint(j, q, yj), -0.002):
                    return False
            return True
        c, s_ = np.cos(y), np.sin(y)
        strips = []
        for sgn in (-1.0, 1.0):
            off = sgn * 0.024                        # strip centre across the block (its local y)
            strips.append((p[0] - s_ * off, p[1] + c * off, y, 0.010, 0.0125))
        for j in range(self.n_active):
            if j == i or j == getattr(self, "in_hand_now", None):
                continue
            q, yj, _ = self._block_state(j)
            fj = self._footprint(j, q, yj)
            if q[2] > p[2] + 0.005 and _obb_overlap(fp, fj, -0.002):           # j lies on top of i
                return False
            top_j = q[2] + self.bsize[j][2] / 2
            if top_j > bot + 0.002 and any(_obb_overlap(st, fj, 0.0) for st in strips):
                return False
        return True

    def graspable(self, i):
        """v3: a gripper-down grasp of block i is possible: pickable() and the jaw strips on both long sides (where
        the pads go down, 11.5-36 mm out, +-10 mm along) free of blocks whose top reaches above the pad bottoms."""
        return self.pickable(i, strips=True)

    def build_left(self, touch=None):
        """Stage 6: blocks still to stack -- pickable and not in the tower (a block in the jaws counts)."""
        if touch is None:
            touch, _, _ = self._contacts()
        self.in_hand_now = self._held_block(touch)   # a carried block never "covers" the block under it
        # strips=True: a block whose jaw strips are blocked (a side-by-side neighbour) can't be grasped without pushing,
        # so it counts as not pickable -- otherwise the expert circled it until the time limit (2026-12-02)
        return [i for i in range(self.n_active) if i not in self.stack and self.pickable(i, strips=True)]

    def build_done_state(self, touch=None):
        """Stage 6 Markov done rule (expert, termination): nothing pickable left, or the tower is full."""
        return len(self.stack) >= self.task["build"]["max_tower"] or not self.build_left(touch)

    def grasp_target(self, tcp, touch=None):
        """v3: the free block to grasp next -- the nearest graspable one (else the nearest). Shared by the scripted
        expert and the priv row order, so the teacher can see which block the labels go for."""
        if touch is None:
            touch, _, _ = self._contacts()
        self.in_hand_now = self._held_block(touch)
        cands = [i for i in range(self.n_active) if i not in self.stack and i != self.in_hand_now]
        if not cands:
            return None
        cands.sort(key=lambda k: np.linalg.norm(self.data.xpos[self.ids.blocks[k]][:2] - tcp[:2]))
        for i in cands:
            if self.graspable(i):
                return i
        if self.stage == 6:                           # build: only graspable blocks are targets (= build_left)
            return None
        return cands[0]

    def _block_pairs(self):
        gidx = {g: i for i, g in enumerate(self.ids.block_geoms)}
        out = set()
        d = self.data
        for k in range(d.ncon):
            c = d.contact[k]
            if c.geom1 in gidx and c.geom2 in gidx:
                a, b = gidx[c.geom1], gidx[c.geom2]
                out.add((a, b))
                out.add((b, a))
        return out

    def _drop_piles(self, free_idx, poses, pile_extras):
        """v3 piles: drop extra blocks onto loose base blocks (offset, random yaw, tilted about the long axis); the
        reset's settle lets physics leave them messy. The target / held block (free_idx[0]) is never a base."""
        sc = self.profile["scene"]
        n_sep = len(poses)
        bases = list(range(1, n_sep))
        self.rng.shuffle(bases)
        nxt = n_sep
        for k, n_e in enumerate(pile_extras):
            if k >= len(bases):
                break
            x, y, yb, _, _ = poses[bases[k]]
            z_top = self.table_dz + self.bsize[free_idx[bases[k]]][2]
            for _ in range(n_e):
                i = free_idx[nxt]
                nxt += 1
                c, s_ = np.cos(yb), np.sin(yb)
                u, v = self.rng.uniform(-0.03, 0.03), self.rng.uniform(-0.012, 0.012)
                px, py = x + c * u - s_ * v, y + s_ * u + c * v
                yaw = yb + self.rng.uniform(-np.pi / 2, np.pi / 2)
                tilt = np.deg2rad(self._p("scene", "pile_drop_tilt_deg", sc))
                h, w = self.bsize[i][2], self.bsize[i][1]
                pz = z_top + h / 2 + 0.003 + abs(np.sin(tilt)) * w / 2
                qy, qt = _quat_yaw(yaw), np.array([np.cos(tilt / 2), np.sin(tilt / 2), 0.0, 0.0])
                quat = np.array([qy[0] * qt[0] - qy[1] * qt[1] - qy[2] * qt[2] - qy[3] * qt[3],
                                 qy[0] * qt[1] + qy[1] * qt[0] + qy[2] * qt[3] - qy[3] * qt[2],
                                 qy[0] * qt[2] - qy[1] * qt[3] + qy[2] * qt[0] + qy[3] * qt[1],
                                 qy[0] * qt[3] + qy[1] * qt[2] - qy[2] * qt[1] + qy[3] * qt[0]])
                self._place_block(i, [px, py, pz], yaw, quat)
                x, y, yb, z_top = px, py, yaw, pz + h / 2

    def _v3_scene_ok(self):
        """After the settle: the tower stands (no block shifted > 3 mm or tilted > 5 deg from its stacked pose),
        no loose block touches / rests near the tower footprint, nothing left the table or flew."""
        ws = self.task["workspace"]
        for k, i in enumerate(self.stack):
            p, _, tilt = self._block_state(i)
            if tilt > np.deg2rad(5) or abs(p[2] - (self.table_dz + sum(self.bsize[j][2] for j in self.stack[:k + 1])
                                                    - self.bsize[i][2] / 2)) > 0.003:
                return False
        stack_fp = (*self.stack_c, self.stack_yaw, self.bsize0[0] / 2, self.bsize0[1] / 2)
        for i in self.free_idx:
            if i == self.in_hand:
                continue
            p, y, _ = self._block_state(i)
            if p[2] > 0.06 or p[2] < self.table_dz - 0.005 or np.hypot(p[0], p[1]) > 0.38:
                return False
            if _obb_overlap((p[0], p[1], y, self.bsize[i][0] / 2, self.bsize[i][1] / 2), stack_fp, 0.01):
                return False
        return True

    def _in_pick_region(self, x, y):
        pr = self.task["workspace"]["pick_region"]
        ok = pr["x"][0] <= x <= pr["x"][1] and pr["y"][0] <= y <= pr["y"][1]
        if ok and "r" in pr:                   # task_v2: box AND ring around the base axis
            ok = pr["r"][0] <= np.hypot(x, y) <= pr["r"][1]
        return ok

    def _sample_free_poses(self, k, taken, lure_gap=None):
        """k separated block poses in the pick region, clear of the tower by stack_keepout_m. lure_gap (task_v2
        loose blocks): the LAST pose is a lure, its footprint gap to the tower between the keep-out and lure_gap."""
        ws = self.task["workspace"]
        pr, sc = ws["pick_region"], self.profile["scene"]
        out, tries = [], 0
        stack_fp = (*self.stack_c, self.stack_yaw, self.bsize0[0] / 2, self.bsize0[1] / 2)
        for _ in range(20000):
            if len(out) == k:
                break
            tries += 1
            if tries > 400:                    # greedy packing got stuck: start over
                out, tries = [], 0
            lure = lure_gap is not None and len(out) == k - 1
            if lure:                           # sample around the tower, not over the whole region
                x, y = self.stack_c + self.rng.uniform(-1, 1, 2) * (self.bsize0[0] / 2 + lure_gap + 0.01)
                if not self._in_pick_region(x, y):
                    continue
            elif out and getattr(self, "_v3_far_p", 0.0) > 0 and self.rng.random() < self._v3_far_p:
                # v3: a block in view but out of reach (crop box beyond the reach ring) -- never a grasp target
                cb = ws["crop_box_m"]
                x, y = self.rng.uniform(*cb["x"]), self.rng.uniform(*cb["y"])
                if not (pr["r"][1] + 0.01 <= np.hypot(x, y) <= 0.37):
                    continue
            else:
                x, y = self.rng.uniform(*pr["x"]), self.rng.uniform(*pr["y"])
                if "r" in pr and not self._in_pick_region(x, y):
                    continue
                if not out and getattr(self, "_v3", False):    # v3: the target block lies inside the rig's TCP area
                    bx = ws["bounds"]
                    if not (bx["x"][0] + 0.01 <= x <= bx["x"][1] - 0.01 and bx["y"][0] + 0.01 <= y <= bx["y"][1] - 0.01):
                        continue
            yaw = np.deg2rad(self._p("scene", "block_yaw_deg", sc)) if sc else self.rng.choice([0.0, 0.5, -0.5])
            r = (x, y, yaw, self.bsize0[0] / 2, self.bsize0[1] / 2)
            if _obb_overlap(r, stack_fp, ws["stack_keepout_m"]):   # footprint clearance to the tower
                continue
            if lure and not _obb_overlap(r, stack_fp, lure_gap):
                continue
            if any(_obb_overlap(r, o, getattr(self, "_v3_sep", ws["min_block_separation_m"])) for o in taken + out):
                continue
            out.append(r)
        if len(out) < k:
            raise RuntimeError("could not sample separated block poses")
        return out

    def _home(self):
        if self._home_q is None:
            # home: left of and behind the tower as seen from the camera (camera is on the robot's right), so it
            # neither intersects a tall prebuilt tower nor occludes it
            q, _ = self.kin_true.ik(list(HOME_TCP), 0.0, np.array([0.5, -0.5, 0.5, 1.2, 0]), iters=150)
            self._home_q = q
        return self._home_q

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        opts = options or {}
        self.stage = opts.get("stage", self.stage)
        self.rand_scale = opts.get("rand_scale", 1.0)
        self.vp_scale = float(opts.get("vp_scale", 1.0))   # viewpoint curriculum: fraction of the shell ranges
        self._force_n_pre = opts.get("n_pre")          # evaluation: e.g. 0 = six separated blocks
        self._no_in_hand = opts.get("no_in_hand", False)
        self._rev_r = opts.get("reverse_radius")        # reverse curriculum: start in hand within r of the target
        self._rev_p = opts.get("reverse_prob", 0.0)
        self._randomize_model()
        m, d, ids = self.model, self.data, self.ids
        mujoco.mj_resetData(m, d)
        self._arm_set = set(ids.arm_geoms)
        self._obstacles = {ids.table_geom, *ids.distractors}
        sc = self.profile["scene"]
        ws = self.task["workspace"]["stack_region"]
        jit = self._p("scene", "stack_region_jitter_m", sc)
        jit2 = self._p("scene", "stack_region_jitter_m", sc)
        fixed = self.stage <= 2 or self.stage == 6      # stage 6 builds at the rig's fixed stack spot
        self.stack_c = self.stack_c0 + (0 if fixed else np.clip([jit * 0.5, jit2], -np.array(ws["half_extent"]), ws["half_extent"]))
        self.stack_yaw = 0.0 if fixed else np.deg2rad(self._p("scene", "stack_yaw_deg", sc))
        for i in range(self.nb):
            if self.table_ext is not None:            # narrow table (da mode): park on the floor, not in mid-air
                fz = self.model.geom_pos[self.model.geom("floor").id][2] + 0.01
                self._place_block(i, [PARK[0], PARK[1] - 0.04 * i, fz + self.bsize[i][2] / 2], 0.0)
            else:
                self._place_block(i, [PARK[0], PARK[1] - 0.04 * i, self.bsize[i][2] / 2 + self.table_dz], 0.0)
        if self.stage == 6:
            top = self._build_scene(opts, sc)
        else:
            top = self._standard_scene(opts, sc, fixed)
        free_idx = self.free_idx
        n_pre = self.n_pre
        # arm
        qh = self._home() + (self.rng.normal(0, 0.05, 5) if sc else 0)
        d.qpos[ids.qadr_arm[:5]] = qh
        d.qpos[ids.qadr_arm[5]] = self.grip_open_rad
        d.ctrl[:5], d.ctrl[5] = qh, self.grip_open_rad
        self.in_hand = None
        if self.stage == 6:
            # build episodes start at home, except the grasp-focused starts (randomization build.near_start_prob /
            # in_hand_start_prob, or options): gripper hovering just off a pickable block, or one already in the jaws
            B6 = self.rcfg["build"]
            p_near = opts.get("near_start_prob", B6.get("near_start_prob", {}).get("value", 0.0))
            p_hand = opts.get("in_hand_start_prob", B6.get("in_hand_start_prob", {}).get("value", 0.0))
            if p_near or p_hand:
                mujoco.mj_kinematics(m, d)             # block poses of the new scene (xpos is stale until then)
            picks = [i for i in self.free_idx if self.pickable(i, strips=True)] if (p_near or p_hand) else []
            if picks and len(self.stack) < self.task["build"]["max_tower"]:
                u = self.rng.random()
                if u < p_hand:
                    self._start_in_hand(picks[0], top, False)
                elif u < p_hand + p_near:
                    self._start_near_block(picks[int(self.rng.integers(len(picks)))])
        elif self.stage >= 2 and free_idx and not self._no_in_hand and self._rev_r is not None \
                and self.rng.random() < self._rev_p:
            self._start_in_hand(free_idx[0], top, "reverse")
        elif self.stage >= 2 and free_idx and not self._no_in_hand and \
                ((self.rng.random() < self.rcfg["scene"]["in_hand_start_prob"]["value"])
                 or (self.n_target == 1 and self.n_pre == 0) or self._v3):   # floor / v3: always in hand (as handed over)
            near = self.rng.random() < self.rcfg["scene"]["near_support_start_prob"]["value"] / \
                self.rcfg["scene"]["in_hand_start_prob"]["value"]
            self._start_in_hand(free_idx[0], top, near)
        mujoco.mj_forward(m, d)
        for _ in range(500 if getattr(self, "_n_pile_blocks", 0) else 150):   # settle 0.3 s (1 s with piles)
            mujoco.mj_step(m, d)
        if self._v3 and not self._v3_scene_ok():
            self._v3_retries = getattr(self, "_v3_retries", 0) + 1
            if self._v3_retries <= 20:
                return self.reset(options=options)
        self._v3_retries = 0
        for k, i in enumerate(self.stack):
            p, y, _ = self._block_state(i)
            self.stack_pose.append((p, y))
        # controller and bookkeeping
        if self.calib_noise:
            self.kin.dz = float(self.rng.uniform(-self.calib_dz, self.calib_dz))
            self.q_off = np.clip(self.rng.normal(0, np.deg2rad([1.5, 2.0, 2.0, 2.0, 1.5])), -np.deg2rad(4), np.deg2rad(4))
        else:
            self.kin.dz, self.q_off = 0.0, np.zeros(5)
        q_meas = d.qpos[ids.qadr_arm[:5]].copy() + self.q_off
        self.ctrl.reset(q_meas, 1.0 if self.in_hand is None else 0.0)
        self.q_target = d.ctrl[:5].copy()
        self._ramp_goal = d.ctrl[:5].copy()
        self.grip_queue = [(0.0, d.ctrl[5])]
        if self.sysid is not None:
            self.servo_profile.reset(d.ctrl[:6])
            self.goal_filter = GoalFilter(d.ctrl[:5])
        if self.history is not None:
            q_h = d.qpos[ids.qadr_arm].copy()
            q_h[:5] += self.q_off
            self.history.reset(q_h, self.ctrl.q_cmd)
        self.t = 0.0
        self.prev_action = np.zeros(5, np.float32)
        self.prev_q = d.qpos[ids.qadr_arm].copy()
        self.stats = EpisodeStats(max_level=len(self.stack))
        self.loose_ref = {i: self._block_state(i)[0].copy() for i in self.free_idx if i not in self.stack}
        self.max_level_rewarded = len(self.stack)
        self.grasped_once, self.lifted_once = set(), set()
        self.pending = None                    # (block, settle_counter, ref_pos)
        self.lift_count = 0
        self.was_held = None
        self.steps = 0
        self.max_steps = (self.block_steps or self.task["episode"]["max_steps_per_block"]) * max(1, self.n_target - n_pre) // (2 if self.stage == 1 and not self.full_lift_horizon else 1)
        self.home_count = 0
        if self.stage == 6:
            tb = self.task["build"]
            self.n_pick0 = len(self.build_left())
            self.max_steps = int(opts.get("max_steps") or tb["steps_per_block"] * (self.n_pick0 + 1))
        self.est.reset()
        self._frames = []
        self.frame_age = 0
        self._last_img = None
        self._place_near_wall()
        self.phi = self._potential()
        if self.expert is not None:
            self.expert.reset()
        obs = self._obs()
        return obs, {}

    def _build_scene(self, opts, sc):
        """Stage 6 scene (randomization build): a prebuilt tower of 0-4, 0-5 pickable loose blocks (some in piles) and
        0-3 never-pickable ones (beyond reach, outside the rig's TCP area, standing on edge, overhanging the table
        edge). Eval options: n_pre, n_pick, n_unpick, unpick_kinds (list). Returns the support top."""
        B, T = self.rcfg["build"], self.task["build"]
        ws = self.task["workspace"]
        g = lambda k: int(sample(B[k], self.rng))
        n_pre = int(opts["n_pre"]) if opts.get("n_pre") is not None else (g("prebuilt_levels") if sc else 0)
        n_pre = min(n_pre, T["max_tower"])
        if opts.get("n_pick") is not None:
            n_pick = int(opts["n_pick"])
        elif opts.get("pick_probs") is not None:      # curriculum: P(n_pick = 0, 1, 2, ...)
            pp = np.asarray(opts["pick_probs"], float)
            n_pick = int(self.rng.choice(len(pp), p=pp / pp.sum()))
        else:
            n_pick = g("pickable_blocks")
        n_pick = max(0, min(n_pick, T["max_tower"] - n_pre))
        kinds = opts.get("unpick_kinds")
        if kinds is None:
            n_un = int(opts["n_unpick"]) if opts.get("n_unpick") is not None else g("unpickable_blocks")
            kp = B["unpickable_kind_probs"]["value"]
            names = list(kp)
            kinds = list(self.rng.choice(names, size=n_un, p=np.array([kp[k] for k in names]) / sum(kp.values())))
        kinds = [k if (k != "table_edge" or self.table_ext is not None) else "outside_area" for k in kinds]
        kinds = kinds[:max(0, self.nb - n_pre - n_pick)]
        self._v3 = True                                 # v3 machinery: grasp targets, penalties, priv row order
        self.n_pre, self.n_total = n_pre, T["max_tower"]
        self.n_target = n_pre + n_pick
        self.n_loose = n_pick + len(kinds)
        self.n_active = n_pre + self.n_loose
        self.stack, self.stack_pose = [], []
        top = np.array([*self.stack_c, 0.0])
        for k in range(n_pre):
            off = np.zeros(2) if k == 0 else (self.rng.normal(0, self.rcfg["scene"]["stack_offset_m"]["std"], 2) if sc else np.zeros(2))
            yaw = self.stack_yaw + (np.deg2rad(self.rng.normal(0, 1.5)) if sc and k else 0.0)
            pos = [top[0] + off[0], top[1] + off[1], top[2] + self.bsize[k][2] / 2 + self.table_dz + 1e-4]
            self._place_block(k, pos, yaw)
            top = np.array([pos[0], pos[1], top[2] + self.bsize[k][2]])
            self.stack.append(k)
        sep = float(sample(B["block_separation_m"], self.rng)) if sc else ws["min_block_separation_m"]
        n_extra = 0
        if n_pick >= 2 and sc and self.rng.random() < B["pile_prob"]["value"]:
            n_extra = int(self.rng.integers(1, min(2, n_pick - 2) + 1)) if n_pick >= 3 else 0
        stack_fp = (*self.stack_c, self.stack_yaw, self.bsize0[0] / 2, self.bsize0[1] / 2)
        pr, bx, cb = ws["pick_region"], ws["bounds"], ws["crop_box_m"]
        in_area = lambda x, y, mg=0.01: bx["x"][0] + mg <= x <= bx["x"][1] - mg and bx["y"][0] + mg <= y <= bx["y"][1] - mg

        def draw(kind):
            if kind == "out_of_reach":                 # in the Kinect crop, beyond the reach ring
                x, y = self.rng.uniform(*cb["x"]), self.rng.uniform(*cb["y"])
                return (x, y) if pr["r"][1] + 0.015 <= np.hypot(x, y) <= 0.37 else None
            if kind == "outside_area":                 # reachable ring, but beyond the rig's TCP area (y bounds)
                x = self.rng.uniform(*pr["x"])
                y = (bx["y"][1] + self.rng.uniform(0.015, 0.07)) if self.rng.random() < 0.6 else (bx["y"][0] - self.rng.uniform(0.015, 0.07))
                return (x, y) if self._in_pick_region(x, y) or np.hypot(x, y) <= pr["r"][1] else None
            if kind == "table_edge":                   # moved below (needs the table edge); start near the +-y side
                y = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.15, 0.2)
                return (self.rng.uniform(0.12, 0.26), y)
            # pickable / on_edge: 2.5 cm inside the TCP area and the reach ring, so a nudge during another grasp (or
            # a pile drop) does not turn a pickable block into an unreachable one
            x, y = self.rng.uniform(*pr["x"]), self.rng.uniform(*pr["y"])
            ok = in_area(x, y, 0.014) and pr["r"][0] + 0.012 <= np.hypot(x, y) <= pr["r"][1] - 0.012
            return (x, y) if ok else None

        plan = ["pick"] * (n_pick - n_extra) + kinds
        for attempt in range(50):
            out, ok = [], True
            for kind in plan:
                for _ in range(400):
                    xy = draw(kind)
                    if xy is None:
                        continue
                    yaw = np.deg2rad(self._p("scene", "block_yaw_deg", sc)) if sc else self.rng.uniform(-1.5, 1.5)
                    hy = (self.bsize0[2] if kind == "on_edge" else self.bsize0[1]) / 2
                    r = (xy[0], xy[1], yaw, self.bsize0[0] / 2, hy)
                    if _obb_overlap(r, stack_fp, ws["stack_keepout_m"]):
                        continue
                    if any(_obb_overlap(r, o[1], sep if attempt < 10 else min(sep, 0.005)) for o in out):
                        continue
                    # pickable blocks start graspable: no block on either jaw strip (graspable()), both ways
                    if kind == "pick" and any(_obb_overlap(st_, o[1], 0.0) for st_ in _jaw_strips(r) for o in out):
                        continue
                    if any(o[0] == "pick" and _obb_overlap(st_, r, 0.0) for o in out for st_ in _jaw_strips(o[1])):
                        continue
                    out.append((kind, r))
                    break
                else:
                    ok = False
                    break
            if ok:
                break
            if attempt >= 20 and attempt % 5 == 0:    # very crowded: one block fewer (unpickable ones first)
                if len(plan) > n_pick - n_extra:
                    plan = plan[:-1]
                elif n_extra:
                    n_extra -= 1
                elif plan:
                    plan = plan[:-1]
        else:
            raise RuntimeError("build scene: could not place the blocks")
        self.n_loose = len(out) + n_extra
        self.n_active = n_pre + self.n_loose
        free_idx = list(range(n_pre, self.n_active))
        # block indices: separated pickable blocks, then the pile blocks (_drop_piles takes them right after the
        # bases), then the never-pickable ones
        n_sep = sum(k == "pick" for k, _ in out)
        idx_of = free_idx[:n_sep] + free_idx[n_sep + n_extra:]
        poses = []
        for i, (kind, (x, y, yaw, _, _)) in zip(idx_of, out):
            z = self.table_dz + 1e-4
            if kind == "on_edge":                      # standing on its long edge: rolled 90 deg about the long axis
                qy, qr = _quat_yaw(yaw), np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
                quat = np.zeros(4)
                mujoco.mju_mulQuat(quat, qy, qr)
                self._place_block(i, [x, y, z + self.bsize[i][1] / 2], yaw, quat)
            else:
                self._place_block(i, [x, y, z + self.bsize[i][2] / 2], yaw)
            if kind == "table_edge":
                self._table_edge_at(i, x, y, yaw)
            if kind == "pick":
                poses.append((x, y, yaw, 0, 0))
        self.free_idx = free_idx
        self._n_pile_blocks = n_extra
        self.n_pick_total = n_sep + n_extra             # blocks meant to be stackable (incl. covered pile blocks)
        if n_extra and n_sep >= 2:                     # pile on one pickable base (never slot 0, as in v3)
            self._drop_piles(free_idx, poses, [n_extra])
        elif n_extra:                                  # crowded scene lost the bases: no pile blocks at all
            self.n_active -= n_extra
            self.n_loose -= n_extra
            keep = free_idx[:n_sep] + free_idx[n_sep + n_extra:]
            # renumber: move the never-pickable blocks down so active blocks stay 0..n_active-1
            for new, old in zip(range(n_pre + n_sep, self.n_active), free_idx[n_sep + n_extra:]):
                qa = self.model.jnt_qposadr[self.ids.block_joints[old]]
                pose = self.data.qpos[qa:qa + 7].copy()
                self._place_block(new, pose[:3], 0.0, pose[3:])
            for i in range(self.n_active, n_pre + len(keep) + n_extra):
                self._place_block(i, [PARK[0], PARK[1] - 0.04 * i, self.bsize[i][2] / 2 + self.table_dz], 0.0)
            self._n_pile_blocks = 0
            self.n_pick_total = n_sep
            self.free_idx = list(range(n_pre, self.n_active))
        return top

    def _table_edge_at(self, i, x, y, yaw):
        """da narrow table: move the +-y table edge so block i overhangs it by 1-3 cm (its centre stays on the table),
        and park distractors that would float past the new edge."""
        te = self.table_ext
        m, tg = self.model, self.ids.table_geom
        ext = abs(np.sin(yaw)) * self.bsize[i][0] / 2 + abs(np.cos(yaw)) * self.bsize[i][1] / 2   # half-extent in y
        over = min(0.03, self.rng.uniform(0.3, 0.8) * (ext - 0.003))   # overhang; the centre stays >= 3 mm on
        x0, x1, yr, yl = te
        if y > 0:
            yl = y + ext - over
        else:
            yr = y - ext + over
        m.geom_size[tg][:2] = [(x1 - x0) / 2, (yl - yr) / 2]
        m.geom_pos[tg][:2] = [(x0 + x1) / 2, (yl + yr) / 2]
        m.geom_rbound[tg] = float(np.linalg.norm(m.geom_size[tg]))
        m.geom_aabb[tg][3:] = m.geom_size[tg]
        self.table_ext = (x0, x1, yr, yl)
        for gd in self.ids.distractors:
            px, py = m.geom_pos[gd][:2]
            if px < 2.0 and not (yr + 0.02 < py < yl - 0.02):
                m.geom_pos[gd] = [3.0, 3.0, -1.0]

    def _standard_scene(self, opts, sc, fixed):
        """Stages 1-5: prebuilt tower, the block(s) to stack, loose blocks / piles (v2, v3). Returns the support top."""
        # what to build
        hz = self.bsize0[2]
        # Every stage shows the same kind of scene and goal (a tower to build in the stack region); stages differ
        # only in reward/termination and scene difficulty, so a skill learned in one stage transfers to the next.
        if self.stage in (1, 2, 3):
            n_pre, n_total = 1, 2
        else:
            n_total = 3 if self.stage == 4 else 6
            n_pre = int(self.rng.integers(0, n_total)) if self.rng.random() < 0.5 else 0
        self.n_target = n_total               # stack height that ends the episode
        if self._force_n_pre is not None:
            n_pre = min(int(self._force_n_pre), n_total - 1)
        elif self.stage == 2 and self.floor_place_prob > 0 and self.rng.random() < self.floor_place_prob:
            n_pre, self.n_target = 0, 1
        # v3 (randomization_v3): stages 1-2 see a standing tower of 0-5; one block to pick / put on top
        self._v3 = "v3_prebuilt_levels" in self.rcfg["scene"] and self.stage in (1, 2)
        if self._v3:
            if self._force_n_pre is not None:
                n_pre = int(self._force_n_pre)
            else:
                n_pre = int(sample(self.rcfg["scene"]["v3_prebuilt_levels"], self.rng)) if sc else 0
            n_total = n_pre + 1
            self.n_target = n_total
        self.n_total = n_total
        # loose blocks (randomization_v2 scene.loose_blocks, stages 1-2): extra free blocks in the pick region. They are
        # real candidates (any free block may be lifted / placed); goal and success stay at tower height n_total.
        scfg = self.rcfg["scene"]
        n_loose = 0
        if opts.get("n_loose") is not None:
            n_loose = int(opts["n_loose"])
        elif self.stage <= 2 and "loose_blocks" in scfg and sc:
            n_loose = int(sample(scfg["loose_blocks"], self.rng))
        n_loose = max(0, min(n_loose, self.nb - n_total))
        lure_gap = None
        if n_loose and "lure_block_prob" in scfg and self.rng.random() < scfg["lure_block_prob"]["value"]:
            lure_gap = float(sample(scfg["lure_gap_m"], self.rng))
        self.n_loose, self.n_pre = n_loose, n_pre
        self.n_active = n_total + n_loose       # blocks on the table (priv rows, wrist label candidates)
        self.stack = []                       # block indices in stack order
        self.stack_pose = []                  # settled reference poses
        top = np.array([*self.stack_c, 0.0])
        for k in range(n_pre):
            i = k
            if k == 0:
                off = np.zeros(2) if fixed else self.rng.normal(0, 0.002, 2)
                yaw = self.stack_yaw
            else:
                off = self.rng.normal(0, self.rcfg["scene"]["stack_offset_m"]["std"], 2) if sc else np.zeros(2)
                yaw = self.stack_yaw + (np.deg2rad(self.rng.normal(0, 1.5)) if sc else 0.0)
            pos = [top[0] + off[0], top[1] + off[1], top[2] + self.bsize[i][2] / 2 + self.table_dz + 1e-4]
            self._place_block(i, pos, yaw)
            top = np.array([pos[0], pos[1], top[2] + self.bsize[i][2]])
            self.stack.append(i)
        taken = []
        pile_extras = []                       # v3: per pile, the number of blocks dropped onto its base block
        if self._v3 and "piles" in scfg and sc and n_loose >= 2:
            n_piles = min(int(sample(scfg["piles"], self.rng)), n_loose // 2)
            pile_extras = [int(sample(scfg["pile_extra_blocks"], self.rng)) for _ in range(n_piles)]
            while pile_extras and sum(pile_extras) > n_loose - len(pile_extras):
                pile_extras[int(np.argmax(pile_extras))] -= 1
                pile_extras = [x for x in pile_extras if x > 0]
        n_extra = sum(pile_extras)
        if self._v3 and sc and "block_separation_m" in scfg:     # v3 messy: touching .. 2 cm apart, per episode
            self._v3_sep = float(sample(scfg["block_separation_m"], self.rng))
        else:
            self.__dict__.pop("_v3_sep", None)
        self._v3_far_p = float(scfg["out_of_reach_prob"]["value"]) if (self._v3 and sc and "out_of_reach_prob" in scfg) else 0.0
        while True:     # rare packing failure with loose blocks: drop the lure, then one loose block at a time
            free_idx = list(range(n_pre, self.n_active))
            try:
                poses = self._sample_free_poses(len(free_idx) - n_extra, taken, lure_gap)
                break
            except RuntimeError:
                if lure_gap is not None:
                    lure_gap = None
                elif pile_extras:
                    pile_extras, n_extra = [], 0
                elif self.n_loose > 0:
                    self.n_loose -= 1
                    self.n_active -= 1
                else:
                    raise
        for i, (x, y, yaw, _, _) in zip(free_idx, poses):
            self._place_block(i, [x, y, self.bsize[i][2] / 2 + self.table_dz + 1e-4], yaw)
        self.free_idx = free_idx
        self._n_pile_blocks = n_extra
        if pile_extras:
            self._drop_piles(free_idx, poses, pile_extras)
        return top

    def _start_near_block(self, i):
        """Stage 6 grasp-focused start: TCP 0-2.5 cm (xy) off block i, 1.5-4 cm above its top, yaw within 30 deg of
        the block's, jaws open."""
        p, y, _ = self._block_state(i)
        r, ang = 0.025 * np.sqrt(self.rng.random()), self.rng.uniform(0, 2 * np.pi)
        tcp = np.array([p[0] + r * np.cos(ang), p[1] + r * np.sin(ang), p[2] + self.bsize[i][2] / 2 + self.rng.uniform(0.015, 0.04)])
        yaw = y + self.rng.uniform(-0.5, 0.5)
        for yy in (yaw, yaw + np.pi, yaw - np.pi):
            q, err = self.kin_true.ik(tcp, yy, self._home(), iters=100)
            if err < 0.003 and np.all(q >= self.kin_true.lo[:5] + 0.05) and np.all(q <= self.kin_true.hi[:5] - 0.05):
                d, ids = self.data, self.ids
                d.qpos[ids.qadr_arm[:5]] = q
                d.ctrl[:5] = q
                return True
        return False

    def _start_in_hand(self, i, top, near):
        """Physically consistent in-hand start: block between the pads with offset/rotation, jaws closed."""
        sc = self.profile["scene"]
        off = self._p("scene", "in_hand_offset_m", sc)
        dyaw = np.deg2rad(self._p("scene", "in_hand_yaw_deg", sc))
        if near == "reverse":                    # within reverse_radius of the target, growing with competence
            r = self._rev_r * np.sqrt(self.rng.random())
            ang = self.rng.uniform(0, 2 * np.pi)
            c = top[:2] + r * np.array([np.cos(ang), np.sin(ang)])
            z = top[2] + self.rng.uniform(0.008, 0.008 + min(0.04, self._rev_r)) + self.bsize[i][2] / 2 + self.table_dz
            yaw_b = self.stack_yaw + self.rng.uniform(-1, 1) * min(1.2, 0.2 + 6 * self._rev_r)
        elif near:
            c = top[:2] + self.rng.uniform(-0.01, 0.01, 2)
            z = top[2] + self.rng.uniform(0.008, 0.02) + self.bsize[i][2] / 2 + self.table_dz
            if getattr(self, "_v3", False):    # the in-hand tilt (<= 10 deg) + offset dips the block end ~1 cm
                z += 0.01
            yaw_b = self.stack_yaw + self.rng.uniform(-0.2, 0.2)
        else:
            c = np.array([self.rng.uniform(0.15, 0.22), self.rng.uniform(-0.1, 0.1)])
            if self.task["workspace"].get("in_hand_from_pick_region"):      # task_v2: anywhere over the pick region
                pr = self.task["workspace"]["pick_region"]
                for _ in range(100):
                    xy = np.array([self.rng.uniform(*pr["x"]), self.rng.uniform(*pr["y"])])
                    bx = self.task["workspace"]["bounds"]
                    if self._in_pick_region(*xy) and (not getattr(self, "_v3", False) or
                                                      (bx["x"][0] + 0.01 <= xy[0] <= bx["x"][1] - 0.01 and
                                                       bx["y"][0] + 0.01 <= xy[1] <= bx["y"][1] - 0.01)):
                        c = xy
                        break
            z = self.rng.uniform(0.03, 0.06)
            yaw_b = self.rng.uniform(-1.2, 1.2)
        yaw_t = yaw_b - dyaw
        p_tcp = np.array([c[0], c[1], z])      # TCP == grasp centre
        q, err = self.kin_true.ik(p_tcp, yaw_t, self._home(), iters=100)
        if err > 0.003:
            return
        d, ids = self.data, self.ids
        d.qpos[ids.qadr_arm[:5]] = q
        d.ctrl[:5] = q
        gap = self.bsize[i][1]
        ang = self.angle_for_gap(gap + 0.0005)
        d.qpos[ids.qadr_arm[5]] = ang
        d.ctrl[5] = self.ctrl.grip_rad(0.0)
        mujoco.mj_kinematics(self.model, d)
        gs = d.site_xpos[ids.grasp_site]
        along = np.array([np.cos(yaw_b), np.sin(yaw_b), 0.0])
        quat = None
        if "in_hand_tilt_deg" in self.rcfg["scene"]:   # rand_v2: imperfect real grasp, nose down/up about the pad axis
            tilt = np.deg2rad(self._p("scene", "in_hand_tilt_deg", sc)) * self.rng.choice([-1.0, 1.0])
            qy = np.array([np.cos(tilt / 2), 0.0, np.sin(tilt / 2), 0.0])   # about the block's own y (pad) axis
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, _quat_yaw(yaw_b), qy)
            along = np.array([np.cos(yaw_b) * np.cos(tilt), np.sin(yaw_b) * np.cos(tilt), -np.sin(tilt)])
        pos = gs + off * along
        if getattr(self, "_v3", False):        # as the stage-1 grasp holds it: pad bottoms 2 mm ABOVE the block bottom,
            pos = pos - np.array([0.0, 0.0, 0.0045])   # so the pads clear the tower top when setting it down
        self._place_block(i, pos, yaw_b, quat)
        self.in_hand = i

    # ------------------------------------------------------------------ step
    def _apply_and_simulate(self, q_goal, grip_goal):
        if self.sysid is not None:
            return self._apply_sysid(q_goal, grip_goal)
        m, d = self.model, self.data
        start = self._ramp_goal.copy()
        max_step = self.ctrl.max_joint_step * self.speed_scale
        target = start + np.clip(q_goal - start, -max_step, max_step)
        self.q_target = q_goal
        self.grip_queue.append((self.t + self.grip_delay, grip_goal))
        n_lat = int(round(self.act_latency / m.opt.timestep))
        for k in range(self.n_sub):
            tk = self.t + k * m.opt.timestep
            if k >= n_lat:
                a = min(1.0, (k - n_lat + 1) / max(1, self.n_sub - n_lat))
                self._ramp_goal = start + a * (target - start)
            # STS3215 deadband acts on the position error: no drive while |goal - q| < deadband
            qj = d.qpos[self.ids.qadr_arm[:5]]
            e = self._ramp_goal - qj
            d.ctrl[:5] = qj + np.sign(e) * np.maximum(np.abs(e) - self.deadband, 0.0)
            while len(self.grip_queue) > 1 and self.grip_queue[1][0] <= tk:
                self.grip_queue.pop(0)
            d.ctrl[5] = self.grip_queue[0][1]
            mujoco.mj_step(m, d)
        self.t += self.dt

    def _apply_sysid(self, q_goal, grip_goal):
        """Hardware command path: GoalFilter ticks at 100 Hz (as HardwareRobot.act), each tick commands the servo
        firmware profile (after its latency); the profile setpoint drives the position actuators every physics step."""
        m, d = self.model, self.data
        h = m.opt.timestep
        self.q_target = q_goal
        self.grip_queue.append((self.t + self.grip_delay, grip_goal))
        rate = 100.0
        ticks = list(self.goal_filter.run(q_goal, self.dt, rate))
        per = max(1, int(round(1.0 / rate / h)))
        qadr = self.ids.qadr_arm
        for k in range(self.n_sub):
            tk = self.t + k * h
            if k % per == 0 and k // per < len(ticks):
                while len(self.grip_queue) > 1 and self.grip_queue[1][0] <= tk:
                    self.grip_queue.pop(0)
                self.servo_profile.command(tk, np.append(ticks[k // per], self.grip_queue[0][1]))
            s = self.servo_profile.step(tk, h)
            qj = d.qpos[qadr[:5]]
            e = s[:5] - qj
            d.ctrl[:5] = qj + np.sign(e) * np.maximum(np.abs(e) - self.servo_deadband, 0.0)
            d.ctrl[5] = s[5]
            mujoco.mj_step(m, d)
        self._ramp_goal = self.goal_filter.x.copy()
        self.t += self.dt

    def step(self, action):
        action = np.clip(np.asarray(action, np.float32), -1, 1)
        q_meas = self.data.qpos[self.ids.qadr_arm[:5]].copy() + self.q_off      # encoder (believed) frame
        q_goal, g_goal = self.ctrl.step(action, q_meas)
        self._apply_and_simulate(q_goal - self.q_off, g_goal)                   # servos act on true angles
        self.steps += 1
        if not np.isfinite(self.data.qvel).all() or np.abs(self.data.qvel).max() > 50.0:
            # numerical blow-up: end the episode without reward so a policy can never profit from it
            self.stats.sim_unstable = True
            self.stats.steps = self.steps
            obs = self._safe_obs()
            return obs, 0.0, False, True, {"terminated": False, "sim_unstable": True, "episode_stats": self.stats}
        rew, info = self._reward_and_events(action)
        terminated = info["terminated"]
        truncated = self.steps >= self.max_steps and not terminated
        if truncated and self.timeout_penalty and self.stage >= 2 and self.stats.placed_stable == 0:
            rew -= self.timeout_penalty          # running out of time with nothing placed is not a safe option
        if truncated:
            self.stats.timeout = True
        self.prev_action = action
        obs = self._obs()
        if terminated or truncated:
            self.stats.steps = self.steps
            info["episode_stats"] = self.stats
        return obs, rew, terminated, truncated, info

    # ------------------------------------------------------------------ task logic
    def _support_top(self):
        if not self.stack:
            return np.array([*self.stack_c, self.table_dz]), self.stack_yaw
        p, y, _ = self._block_state(self.stack[-1])
        return np.array([p[0], p[1], p[2] + self.bsize[self.stack[-1]][2] / 2]), y

    def _held_block(self, touch):
        """Index of the block squeezed between both pads, else None."""
        for i in self.free_idx:
            if touch[i, 0] and touch[i, 1]:
                return i
        return None

    def _grasp_quality(self, i):
        """task_v2 reward.grasp_quality: (q, |s|, tilt) for a held block. s = block centre vs the jaw centre along the
        block's long axis, tilt = block z vs vertical. q = 1 for a centred flat grasp (the stage-2 placer's training
        distribution), 0 for an end grasp / a hanging block. Without the task key: q = 1 (task_v1 behaviour)."""
        g = self.task.get("reward", {}).get("grasp_quality")
        p, _, tilt = self._block_state(i)
        R = self.data.xmat[self.ids.blocks[i]].reshape(3, 3)
        s = abs(float((p - self.data.site_xpos[self.ids.grasp_site]) @ R[:, 0]))
        if not g:
            return 1.0, s, tilt
        ramp = lambda v, ok, zero: 1.0 - min(max((v - ok) / (zero - ok), 0.0), 1.0)
        q = ramp(s, g["offset_ok_m"], g["offset_zero_m"]) * \
            ramp(np.rad2deg(tilt), g["tilt_ok_deg"], g["tilt_zero_deg"])
        return q, s, tilt

    def _potential(self):
        """Shaping potential: a function of state only, so shaping telescopes and can't be farmed.

        Phi = 10 * (levels in the stack) + max over candidate blocks of
                 progress(b)                     transport progress toward the support top (held OR resting)
               + 1.0 * held(b)
               + 1.0 * resting_on_support_untouched(b) * (1 + retreat)   retreat in [0,1]: TCP 0-2 cm above it
              (+ approach term toward the nearest candidate when nothing is held or resting on the support)
        Releasing a block on the support keeps its credit (held 1 -> resting 1), and confirming a placement
        trades the block credit for +10 of level credit, so neither step is penalised by the shaping.
        """
        d, ids = self.data, self.ids
        gs = d.site_xpos[ids.grasp_site]
        tcp = d.site_xpos[ids.tcp_site]
        touch, _, _ = self._contacts()
        held = self._held_block(touch)
        cands = [i for i in self.free_idx if i not in self.stack]
        if self.stage == 1:
            if held is None:
                return self._approach_term(cands, gs)
            p, _, _ = self._block_state(held)
            lift = p[2] - self.bsize[held][2] / 2 - self.table_dz
            q, _, _ = self._grasp_quality(held)          # task_v2: an end grasp earns no holding credit
            return q * (1.0 + 1.0 * min(max(lift, 0.0), 0.05) / 0.05)
        base = 10.0 * len(self.stack)   # > max block credit (7.8 + 2), so confirming a placement never lowers phi
        if not cands:
            return base
        top, syaw = self._support_top()
        best, active = -1e9, False
        for i in cands:
            p, y, tilt = self._block_state(i)
            tgt = top + np.array([0, 0, self.bsize[i][2] / 2])
            dxy = np.linalg.norm(p[:2] - tgt[:2])
            dz = abs(p[2] - tgt[2])
            # hover height shrinks smoothly from 2 cm (>= 15 mm off) to 0 (<= 3 mm off): line up, then lower
            clear = 0.02 * min(max((dxy - 0.003) / 0.012, 0.0), 1.0)
            dz_s = abs(p[2] - (tgt[2] + clear))
            yerr = abs(float(wrap_pi2(y - syaw)))
            near_h = max(0.0, 1 - dz / 0.04)                 # within 4 cm above the landing height
            prog = 2.5 * (1 - min(dxy, 0.20) / 0.20) + 0.5 * (1 - min(dz_s, 0.08) / 0.08) \
                + 0.3 * (1 - yerr / (np.pi / 2)) \
                + 1.5 * np.exp(-dxy / 0.004) * near_h \
                + 1.0 * np.exp(-dxy / 0.015) * max(0.0, 1 - yerr / np.deg2rad(15)) \
                + 2.0 * np.exp(-dxy / 0.003) * np.exp(-dz / 0.008)
            # (centring and yaw pay already at hover height; the last term pays for setting it down centred)
            is_held = held == i
            bottom = p[2] - self.bsize[i][2] / 2
            xy_ok = (np.linalg.norm(p[:2] - self.stack_c) < 0.03) if not self.stack else (dxy < 0.0115)
            resting = (not touch[i].any()) and abs(bottom - top[2]) < 0.003 and xy_ok and tilt < 0.1
            phi_b = prog + 1.0 * is_held * (self._grasp_quality(i)[0] if is_held else 0.0)
            if resting:
                retreat = min(max(tcp[2] - (p[2] + self.bsize[i][2] / 2), 0.0), 0.02) / 0.02
                phi_b += 1.0 + 1.0 * retreat
            if is_held or resting:
                active = True
            else:
                phi_b = 0.5 * prog              # loose block: only partial credit (e.g. pushing the base)
            best = max(best, phi_b)
        if not active:
            best += self._approach_term(cands, gs)
        return base + best

    def _approach_term(self, cands, gs):
        if not cands:
            return 0.0
        _, tyaw, _ = self.kin_true.tcp_pose(self.data.qpos[self.ids.qadr_arm[:5]])
        dist, yerr = 1e9, 0.0
        for i in cands:
            p, y, _ = self._block_state(i)
            dd = np.linalg.norm(gs - p)
            if dd < dist:
                dist, yerr = dd, abs(float(wrap_pi2(tyaw - y)))
        near = np.exp(-dist / 0.03)
        return -1.0 * min(dist, 0.3) / 0.3 + 0.5 * near * (1 - yerr / (np.pi / 2))

    def _reward_and_events(self, action):
        d, ids, st = self.data, self.ids, self.stats
        succ = self.task["success"]
        touch, arm_hit, pad_table = self._contacts()
        held = self._held_block(touch)
        r = 0.0
        terminated = False
        # shaping
        phi = self._potential()
        r_shape = phi - self.phi        # undiscounted: no per-step tax proportional to the (large) potential
        r += r_shape
        self.phi = phi
        rc = self.stats.reward
        rc["shaping"] = rc.get("shaping", 0.0) + r_shape
        r_before = r
        # one-shot milestones
        if held is not None:
            p, _, _ = self._block_state(held)
            lift = p[2] - self.bsize[held][2] / 2 - self._surface_below(held)
            if held not in self.grasped_once:
                self.grasped_once.add(held)
                st.grasps += 1
                r += 1.0
                rc["milestone"] = rc.get("milestone", 0.0) + 1.0
            if lift > 0.02 and held not in self.lifted_once and self._grasp_quality(held)[0] > 0.5:
                self.lifted_once.add(held)
                st.lifts += 1
                r += 1.0
                rc["milestone"] = rc.get("milestone", 0.0) + 1.0
        # drop: block that was held and lifted now free-falling away from the support
        if self.was_held is not None and held is None and self.pending is None:
            i = self.was_held
            p, _, _ = self._block_state(i)
            top, _ = self._support_top()
            above = p[2] - self.bsize[i][2] / 2 - self._surface_below(i)
            if above > 0.015 and np.linalg.norm(p[:2] - top[:2]) > 0.02:
                st.drops += 1
                r -= 2.0
                rc["drop"] = rc.get("drop", 0.0) - 2.0
        # penalties
        r_pen = 0.0
        if arm_hit:
            st.arm_collisions += 1
            r_pen -= 0.5
        if self._wall_contact():                       # scene.near_wall: touching the wall ends the episode
            st.wall_hit = True
            r_pen -= self.wall_penalty
            rc["wall"] = rc.get("wall", 0.0) - self.wall_penalty
            terminated = True
        if pad_table > 2.0:
            r_pen -= 0.05
        if getattr(self, "_v3", False):
            r_pen += self._v3_penalties(held, touch)
        r_mot = -(0.01 * float(np.sum(action[:4] ** 2)) + 0.02 * float(np.sum((action - self.prev_action) ** 2)))
        r += r_pen + r_mot
        rc["collision"] = rc.get("collision", 0.0) + r_pen
        rc["motion"] = rc.get("motion", 0.0) + r_mot
        # task_v2: a lifted block hanging from the jaws (end grasp) ends the episode -- it can't be placed
        rw = self.task.get("reward", {})
        if held is not None and "hang_tilt_deg" in rw:
            p, _, tilt = self._block_state(held)
            if p[2] - self.bsize[held][2] / 2 - self.table_dz > rw["hang_min_lift_m"] and \
                    tilt > np.deg2rad(rw["hang_tilt_deg"]):
                st.hangs += 1
                r -= rw["hang_penalty"]
                rc["hang"] = rc.get("hang", 0.0) - rw["hang_penalty"]
                self.was_held = held
                return r, {"terminated": True, "held": held}
        # stage 1: lift success
        if self.stage == 1:
            centred = True
            if held is not None and "lift_success_max_offset_m" in rw:     # task_v2: only a centred, flat grasp
                _, s, tilt = self._grasp_quality(held)
                centred = s <= rw["lift_success_max_offset_m"] and tilt <= np.deg2rad(rw["lift_success_max_tilt_deg"])
            if held is not None and centred:
                p, _, _ = self._block_state(held)
                if p[2] - self.bsize[held][2] / 2 - self.table_dz > 0.04:
                    self.lift_count += 1
                else:
                    self.lift_count = 0
            else:
                self.lift_count = 0
            if self.lift_count >= 5:
                st.success = True
                r += 10.0
                rc["success"] = rc.get("success", 0.0) + 10.0
                terminated = True
            self.was_held = held
            return r, {"terminated": terminated, "held": held}
        # collapse: any settled stack block moved
        for (i, (p0, y0)) in zip(self.stack, self.stack_pose):
            p, y, tilt = self._block_state(i)
            cc = self.task["success"]["collapse"] if "collapse" in self.task["success"] else self.task["control"]["collapse"]
            if p0[2] - p[2] > cc["drop_m"] or tilt > np.deg2rad(cc["tilt_deg"]):
                # real collapse: a block fell or tipped
                st.collapse = True
                r -= 10.0
                rc["collapse"] = rc.get("collapse", 0.0) - 10.0
                terminated = True
                break
            if np.linalg.norm(p[:2] - p0[:2]) > cc["xy_m"]:
                # disturbance: a settled block slid > 5 mm. Proportionate penalty, re-reference, keep going
                # (alignment success already fails if the tower ends up out of tolerance)
                st.disturbances += 1
                r -= 1.0
                rc["disturbance"] = rc.get("disturbance", 0.0) - 1.0
                k = self.stack.index(i)
                self.stack_pose[k] = (p.copy(), y)
        # squeezing / grabbing stack blocks
        if any(touch[i, :2].any() for i in self.stack):
            r -= 0.2
            rc["stack_touch"] = rc.get("stack_touch", 0.0) - 0.2
        if not terminated:
            r_pl = self._placement_logic(held, touch)
            r += r_pl
            rc["placement"] = rc.get("placement", 0.0) + r_pl
            if self.stage == 6:
                r += self._build_done_check(held, touch)
                terminated = terminated or st.done
            elif len(self.stack) >= self.n_target and self.pending is None:
                st.success = all_aligned = st.placed_aligned >= (self.n_target - self._n_prebuilt())
                r += 10.0 if all_aligned else 3.0
                rc["success"] = rc.get("success", 0.0) + (10.0 if all_aligned else 3.0)
                terminated = True
        self.was_held = held
        return r, {"terminated": terminated, "held": held}

    def _build_done_check(self, held, touch):
        """Stage 6: the done state = TCP within home_tol of home, jaws open, nothing held or settling, for
        done_hold_steps. It ends the episode: + done_reward if nothing pickable is left (or the tower is full) and
        the tower stands, - premature_done_penalty otherwise. Success = a correct stop with every pickable block
        stacked; tower quality is in placed / aligned."""
        tb, st = self.task["build"], self.stats
        tcp = self.data.site_xpos[self.ids.tcp_site]
        home = np.array(tb["home_tcp_m"])
        # no joint-speed condition: a learned policy's small action jitter keeps the sysid servos at 0.1-0.4 rad/s
        # while parked (2026-12-02); staying inside the 2.5 cm ball for 1.5 s already means holding
        at_home = (np.linalg.norm(tcp[:2] - home[:2]) < tb["home_tol_m"] and abs(tcp[2] - home[2]) < tb["home_tol_m"]
                   and self.ctrl.grip_frac > 0.5 and held is None and self.pending is None)
        if getattr(self, "done_gate", None) is False:   # eval stop rule: the done state counts only once it fired
            at_home = False
        self.home_count = self.home_count + 1 if at_home else 0
        if self.home_count < tb["done_hold_steps"]:
            return 0.0
        st.done = True
        left = self.build_left(touch)
        st.left_at_end = len(left)
        rc = st.reward
        if self.build_done_state(touch):
            st.success = True
            rc["done"] = rc.get("done", 0.0) + tb["done_reward"]
            return float(tb["done_reward"])
        st.done_premature = True
        rc["done"] = rc.get("done", 0.0) - tb["premature_done_penalty"]
        return -float(tb["premature_done_penalty"])

    def build_summary(self):
        """Stage 6 episode summary for the vec envs / evaluation."""
        st = self.stats
        left = self.build_left() if not st.done else None
        n_pick = int(getattr(self, "n_pick_total", 0))
        return {"n_pick0": int(getattr(self, "n_pick0", 0)), "n_pick": n_pick, "n_pre": int(self.n_pre),
                "n_unpick": int(self.n_active - self.n_pre - n_pick),
                "done": bool(st.done), "premature": bool(st.done_premature),
                "left": int(st.left_at_end if st.done else len(left)), "tower": len(self.stack)}

    def _v3_penalties(self, held, touch):
        """v3: keep the tower untouched except for the set-down, and grasp without pushing other blocks.
        - any pad on a tower block, or the held block on a tower block below the top: -0.3 per step
        - a loose block (not held, not the one under the gripper) moved > 5 mm from its reference: -0.5, re-reference"""
        st, pen = self.stats, 0.0
        pairs = self._block_pairs() if held is not None else ()
        hit = any(touch[i].any() for i in self.stack)
        if held is not None and self.stack:
            hit = hit or any((held, j) in pairs for j in self.stack[:-1])
        if hit:
            st.tower_touch += 1
            pen -= 0.3
        tcp = self.data.site_xpos[self.ids.tcp_site]
        tgt = self.grasp_target(tcp, touch) if held is None else held
        for i in list(self.loose_ref):
            if i in self.stack or i == held:
                self.loose_ref.pop(i, None) if i in self.stack else None
                if i == held:
                    self.loose_ref[i] = self._block_state(i)[0].copy()
                continue
            p = self._block_state(i)[0]
            if i == tgt:                       # the block being grasped (priv row 0 / the expert's target)
                self.loose_ref[i] = p.copy()
                continue
            if np.linalg.norm(p - self.loose_ref[i]) > 0.005:
                st.other_moved += 1
                pen -= 0.5
                self.loose_ref[i] = p.copy()
        return pen

    def _n_prebuilt(self):
        return self.n_pre

    def _surface_below(self, i):
        return self.table_dz

    def _placement_logic(self, held, touch):
        """Release + retreat + settle before a block counts as placed. Returns reward."""
        succ, st = self.task["success"], self.stats
        r = 0.0
        tcp = self.data.site_xpos[self.ids.tcp_site]
        top, syaw = self._support_top()
        level = len(self.stack)
        if self.pending is None:
            for i in self.free_idx:
                if i in self.stack or touch[i].any():
                    continue
                p, y, tilt = self._block_state(i)
                bottom = p[2] - self.bsize[i][2] / 2
                on_support = abs(bottom - top[2]) < 0.003 and tilt < np.deg2rad(succ["aligned"]["tilt_tol_deg"]) * 2
                if level == 0:
                    on_support &= np.linalg.norm(p[:2] - self.stack_c) < 0.03
                else:
                    on_support &= np.linalg.norm(p[:2] - top[:2]) < succ["stable"]["max_xy_offset_m"]
                retreated = (tcp[2] - (p[2] + self.bsize[i][2] / 2) > 0.015) or np.linalg.norm(tcp[:2] - p[:2]) > 0.04
                gripper_open = self.ctrl.grip_frac > 0.5
                if on_support and retreated and gripper_open:
                    self.pending = [i, 0, p.copy()]
                    break
        else:
            i, n, p0 = self.pending
            p, y, tilt = self._block_state(i)
            if touch[i].any() or np.linalg.norm(p - p0) > succ["stable"]["max_settle_motion_m"]:
                self.pending = None              # disturbed or re-grasped: not placed
            else:
                self.pending[1] += 1
                if self.pending[1] >= int(succ["settle_s"] / self.dt):
                    self.pending = None
                    if level == 0:
                        exy = np.linalg.norm(p[:2] - self.stack_c)
                        eyaw = abs(float(wrap_pi2(y - self.stack_yaw)))
                        aligned = exy <= succ["aligned"]["base_xy_tol_m"] and eyaw <= np.deg2rad(succ["aligned"]["base_yaw_tol_deg"])
                    else:
                        exy = np.linalg.norm(p[:2] - top[:2])
                        eyaw = abs(float(wrap_pi2(y - syaw)))
                        aligned = exy <= succ["aligned"]["xy_tol_m"] and eyaw <= np.deg2rad(succ["aligned"]["yaw_tol_deg"]) \
                            and tilt <= np.deg2rad(succ["aligned"]["tilt_tol_deg"])
                    self.stack.append(i)
                    self.stack_pose.append((p.copy(), y))
                    st.placed_stable += 1
                    st.place_err_xy.append(float(exy))
                    st.place_err_yaw.append(float(np.rad2deg(eyaw)))
                    if len(self.stack) > self.max_level_rewarded:
                        self.max_level_rewarded = len(self.stack)
                        # steep precision bonus: 1 mm better is worth ~1-3 reward near the 5 mm tolerance
                        r += 5.0 + 10.0 * float(np.exp(-exy / 0.003)) + (5.0 if aligned else 0.0)
                        if getattr(self, "_v3", False):      # v3: a little for a square tower (yaw), too
                            r += 2.0 * float(np.exp(-np.rad2deg(eyaw) / 3.0))
                    st.placed_aligned += int(aligned)
                    st.max_level = max(st.max_level, len(self.stack))
        return r

    # ------------------------------------------------------------------ observations
    def _render_depth(self, camera: str = "kinect"):
        r = self.renderer
        r.update_scene(self.data, camera=camera)
        return r.render().astype(np.float32)

    def _obs(self):
        d, ids = self.data, self.ids
        q = d.qpos[ids.qadr_arm].copy()
        q_noisy = q + self.rng.normal(0, np.deg2rad(0.05), 6)       # STS3215 resolution ~0.088 deg
        q_noisy[:5] += self.q_off                                    # calibration offsets (calib_noise)
        tcp = d.site_xpos[ids.tcp_site].copy()                       # TRUE tcp: priv / labels
        proprio = build_proprio(self.kin, q_noisy, self.ctrl, self.prev_action, self.prev_q, self.dt, self.stack_c0)
        self.prev_q = q_noisy
        obs = {"proprio": proprio}
        if self.history is not None:
            obs["hist"] = self.history.push(q_noisy, self.ctrl.q_cmd, self.prev_action)
        level_est = None
        if self.obs_mode == "depth" and self.viewpoint == "wide":
            for k, v in enumerate(self.views):
                img, age = self._view_obs(k)
                sfx = "" if k == 0 else "_" + chr(ord("a") + k)
                obs["depth" + sfx] = img
                if self.da:
                    obs["kinect_rgb" + sfx] = v["rgb_last"]
                obs["cam" + sfx] = np.concatenate([np.zeros(16, np.float32) if v["hidden"] else v["cam_est"].info_vector(),
                                                   [age * self.dt]]).astype(np.float32)
            level_est = 0                          # stack-level estimate dropped from the actor's goal (agreed)
        elif self.obs_mode == "depth":
            clean = self._render_depth()
            corrupted = self.sensor(clean, self.dt)
            self._frames.append(corrupted)
            self._frames = self._frames[-3:]
            u = self.rng.random()
            if self._last_img is not None and u < self.p_missing + self.p_stale:
                self.frame_age += 1             # stale or missing: keep the previous frame
                img = self._last_img
            else:
                src = self._frames[max(0, len(self._frames) - 1 - self.frame_lat)]
                img = self.pre(src)
                self._last_img = img
                self._last_src = src
                self.frame_age = self.frame_lat
            obs["depth"] = img
            obs["cam"] = np.concatenate([self.cam_est.info_vector(), [self.frame_age * self.dt]]).astype(np.float32)
            level_est = self.est.update(self._last_src, self.stack_c, tcp)
        if self.wrist:
            obs["wrist"] = self._wrist_obs()
            obs["wrist_label"] = self._wrist_label()       # losses only (sim state), never an actor input
            if self.da:
                obs["wrist_rgb"] = self.wrist_rgb_last
            if self.kinect_blank:                      # this episode the wrist view has to carry the task
                obs["depth"] = np.zeros_like(obs["depth"])
                if self.da:
                    obs["kinect_rgb"] = np.zeros_like(obs["kinect_rgb"])
        lvl = level_est if level_est is not None else len(self.stack)   # state mode: diagnostic only
        if self.stage == 6:
            # build: the student gets NO task state -- level 0 and a 6-block target are constants; it has to see the
            # tower (and the blocks left) itself
            obs["goal"] = build_goal(self.stack_c0, self.stack_c0, 0.0, 0, self.task["build"]["max_tower"], False)
            lvl = None
        elif getattr(self, "_v3", False):
            # v3: the depth level estimator reads 0 on every scene, and on the arm the tower script passes the level
            # it is building (hw_eval --place-level), so the student gets the true level like the hardware goal
            lvl = len(self.stack)
        if lvl is not None:
            obs["goal"] = build_goal(self.stack_c, self.stack_c0, self.stack_yaw, lvl, self.n_total, False)
        obs["goal_true"] = build_goal(self.stack_c, self.stack_c0, self.stack_yaw, len(self.stack), self.n_total, False)
        obs["priv"] = self._priv(tcp)
        bl = np.zeros(4, np.float32)
        if self.stage == 6:
            touch, _, _ = self._contacts()
            left = self.build_left(touch)
            bl[:] = [float(len(self.stack) >= self.task["build"]["max_tower"] or not left), len(self.stack) / 6.0,
                     len(left) / 6.0, float(self._held_block(touch) is not None)]
        obs["build_label"] = bl
        if self.expert is not None:     # valid while carrying / placing (+ grasping with expert_grasp)
            a = self.expert.act()
            valid = float(self.expert.phase in self.expert_phases)
            obs["expert"] = np.append(a, valid).astype(np.float32)
        al = np.zeros(8, np.float32)
        if self.stage == 6:
            touch, _, _ = self._contacts()
            held = self._held_block(touch)
            gb = self.ids.gripper_body
            Rg = self.data.xmat[gb].reshape(3, 3)
            gyaw = self.kin_true.raw_yaw(self.kin_true.fk(self.data.qpos[self.ids.qadr_arm[:5]])[1])
            if held is not None:
                p, y, _ = self._block_state(held)
                top, sy = self._support_top()
                v, dy = top - (p - np.array([0, 0, self.bsize[held][2] / 2])), sy - y
            else:
                t_ = self.grasp_target(tcp, touch)
                if t_ is not None:
                    p, y, _ = self._block_state(t_)
                    v, dy = p - tcp, y - gyaw
            if held is not None or t_ is not None:
                al[:3] = np.clip(Rg.T @ v * 10, -3, 3)
                al[3:6] = [np.sin(2 * dy), np.cos(2 * dy), 1.0]
            al[6] = float(self.expert is not None and self.expert.phase == "close")
            al[7] = float(held is not None)
        obs["aim_label"] = al
        return obs

    def _safe_obs(self):
        """Observation after a blow-up: zeros of the right shapes (the episode is over anyway)."""
        return {k: np.zeros(v.shape, v.dtype) for k, v in self.observation_space.spaces.items()}

    def _priv(self, tcp):
        touch, _, _ = self._contacts()
        rows = []
        # canonical order (no fixed block identities): candidates nearest-to-TCP first, then the stack from
        # the top down, then inactive blocks
        active = list(range(self.n_active))
        cands = sorted([i for i in active if i not in self.stack],
                       key=lambda i: np.linalg.norm(self.data.xpos[self.ids.blocks[i]][:2] - tcp[:2]))
        if getattr(self, "_v3", False) and cands:    # v3: the held block, else the one the expert would grasp, first
            held_now = self._held_block(touch)
            tgt = held_now if held_now is not None else self.grasp_target(tcp, touch)
            if tgt in cands:
                cands = [tgt] + [c for c in cands if c != tgt]
        order = cands + list(reversed(self.stack)) + [i for i in range(self.nb) if i not in active]
        if "loose_blocks" in self.rcfg["scene"]:      # rand_v2: nearest candidate, the stack (top down), other candidates
            # -- with loose blocks the stage-1/2 support keeps the row it always had (row 1)
            order = cands[:1] + list(reversed(self.stack)) + cands[1:] + [i for i in range(self.nb) if i not in active]
        for i in order:
            p, y, tilt = self._block_state(i)
            active = float(i < self.n_active)
            rel = (p - tcp) * 10 if active else np.zeros(3)
            rows.append(np.concatenate([rel, (p - np.array([*self.stack_c, 0.0])) * 10 * active,
                                        [np.sin(2 * y), np.cos(2 * y), tilt, float(i in self.stack), active,
                                         float(touch[i, 0] and touch[i, 1])]]))
        top, syaw = self._support_top()
        extra = np.concatenate([(top - tcp) * 10, [np.sin(2 * syaw), np.cos(2 * syaw), len(self.stack) / 6,
                                                   float(self.pending is not None), self.kp_scale - 1,
                                                   self.model.geom_friction[self.ids.finger_geoms[0]][0],
                                                   self.model.geom_friction[self.ids.block_geoms[0]][0],
                                                   self.steps / max(1, self.max_steps), self.stage / 5]])
        # clamp (x10-scaled positions: +-50 cm): a block flung away must not reach the normaliser as a huge value
        return np.clip(np.concatenate(rows + [extra]), -5.0, 5.0).astype(np.float32)
