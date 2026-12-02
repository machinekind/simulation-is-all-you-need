"""Action semantics shared by simulation and hardware.

Policy action a in [-1, 1]^5 at 10 Hz:
  a[0:3]  Cartesian increment of the commanded TCP target (robot frame), x max_dpos_m per step
  a[3]    increment of the commanded tool yaw, x max_dyaw_deg per step
  a[4]    absolute gripper command: -1 closed ... +1 open (grip_binary: > 0 open, else a fixed squeeze)
The commanded target is integrated, clipped to the workspace bounds and kept within
max_target_lead_m of the MEASURED TCP (anti-windup), then converted by gripper-down IK into joint
position goals. The servos (STS3215 internal position loop) do the servoing; nothing here is torque control.

Tool frame: TCP = grasp centre between the pads (scene.TCP_IN_GRIPPER). "Gripper down": gripper_link z (the wrist-roll
axis) points up, fingers down. Tool yaw psi: angle in the xy plane of gripper_link y (the direction
along the finger pads), so psi == block yaw (mod pi) for an aligned grasp across the 23 mm width.
psi is ABSOLUTE in the controller and IK (psi and psi+pi put the moving jaw on opposite sides of the
block); the yaw command is clipped so the implied wrist roll stays 10 deg inside its limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import URDF
from .scene import ARM_JOINTS, TCP_IN_GRIPPER, calibrated_limits

# Gripper: URDF jaw angle (rad) <-> LeRobot 0-100 command. PROVISIONAL linear map over the URDF range;
# verify by measuring the jaw gap at commands 0/25/50/75/100 (docs/HARDWARE_CONTRACT.md, open item G1).
GRIP_RAD_CLOSED, GRIP_RAD_OPEN_FULL = -0.1745, 1.7453
GRIP_OPEN_RAD = 0.40        # policy "fully open": ~42 mm pad gap (23 mm block +/- 9 mm); wider jaws hit the stack
GRIP_CLOSED_RAD = -0.15     # policy "closed": squeezes a 23 mm block (servo stalls at the block)
# Binary gripper (grip="binary"): a[4] > 0 opens to GRIP_OPEN_RAD, otherwise the goal is GRIP_SQUEEZE_RAD, ~6 deg past
# the jaw angle that touches a 23 mm block (0.107 rad) -- a firm, fixed squeeze (~half the stall torque in sim) instead
# of driving the servo into the block at full torque (heat, load stops, block tilting in the jaws).
GRIP_SQUEEZE_RAD = 0.0


def grip_frac_to_rad(frac: float) -> float:
    return GRIP_CLOSED_RAD + float(np.clip(frac, 0, 1)) * (GRIP_OPEN_RAD - GRIP_CLOSED_RAD)


def grip_rad_to_lerobot(rad: float) -> float:
    return 100.0 * (rad - GRIP_RAD_CLOSED) / (GRIP_RAD_OPEN_FULL - GRIP_RAD_CLOSED)


def lerobot_to_grip_rad(pct: float) -> float:
    return GRIP_RAD_CLOSED + pct / 100.0 * (GRIP_RAD_OPEN_FULL - GRIP_RAD_CLOSED)


def wrap_pi2(a):
    """Wrap an angle to [-pi/2, pi/2) (180-degree symmetry)."""
    return (np.asarray(a) + np.pi / 2) % np.pi - np.pi / 2


class Kinematics:
    """Arm-only kinematic model from the URDF (no blocks). Angles in radians (URDF convention).
    LeRobot DEGREES mode: q_rad = deg2rad(q_lerobot_deg) (0 = middle of the calibrated range; this is
    what scripts/arm_ui.py already feeds placo)."""

    def __init__(self):
        spec = mujoco.MjSpec.from_file(str(URDF))
        s = spec.body("gripper_link").add_site()
        s.name, s.pos = "tcp", TCP_IN_GRIPPER
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("tcp").id
        self.body = self.m.body("gripper_link").id
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in ARM_JOINTS])
        self.dadr = np.array([self.m.jnt_dofadr[self.m.joint(j).id] for j in ARM_JOINTS])
        lim = calibrated_limits()
        self.lo = np.array([lim[j][0] for j in ARM_JOINTS])
        self.hi = np.array([lim[j][1] for j in ARM_JOINTS])
        self._jp = np.zeros((3, self.m.nv))
        self._jr = np.zeros((3, self.m.nv))

    def fk(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q_arm
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.xmat[self.body].reshape(3, 3).copy()

    @staticmethod
    def tool_yaw(R: np.ndarray) -> float:
        """Tool yaw modulo pi (block symmetry)."""
        y = R[:, 1]
        return float(wrap_pi2(np.arctan2(y[1], y[0])))

    @staticmethod
    def raw_yaw(R: np.ndarray) -> float:
        """Absolute tool yaw in (-pi, pi]: also says which side the moving jaw (gripper +x) is on."""
        return float(np.arctan2(R[1, 1], R[0, 1]))

    def tcp_pose(self, q_arm) -> tuple[np.ndarray, float, float]:
        """TCP position, tool yaw (mod pi), and tilt of the roll axis from vertical (rad)."""
        p, R = self.fk(q_arm)
        tilt = float(np.arccos(np.clip(R[2, 2], -1, 1)))
        return p, self.tool_yaw(R), tilt

    def ik(self, p_target, yaw_target, seed, iters: int = 30, tol: float = 2e-4) -> tuple[np.ndarray, float]:
        """Gripper-down IK by damped least squares on [position(3), z-axis-up(2), yaw(1)].
        Returns joint targets (clipped to URDF limits) and the residual position error (m)."""
        q = np.clip(np.asarray(seed, float).copy(), self.lo, self.hi)
        lam = 1e-3
        for _ in range(iters):
            p, R = self.fk(q)
            ep = np.asarray(p_target) - p
            z = R[:, 2]
            ez = np.cross(z, [0.0, 0.0, 1.0])          # rotation taking z to up
            yaw = np.arctan2(R[1, 1], R[0, 1])
            eyaw = float((yaw_target - yaw + np.pi) % (2 * np.pi) - np.pi)   # ABSOLUTE yaw (jaw side matters)
            e = np.concatenate([ep, 0.3 * ez[:2], [0.3 * eyaw]])
            if np.linalg.norm(ep) < tol and np.linalg.norm(ez) < 2e-3 and abs(eyaw) < 2e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            J = np.vstack([self._jp[:, self.dadr], 0.3 * self._jr[:2, self.dadr], 0.3 * self._jr[2:3, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        p, _ = self.fk(q)
        return q, float(np.linalg.norm(np.asarray(p_target) - p))


class ShiftedKinematics(Kinematics):
    """Kinematics in a frame shifted up by dz (m): fk() reports z + dz, so ik() (which calls fk) solves in the
    same frame. Used on hardware so the real table sits at the simulator's table height (config/hw_offsets.yaml,
    measured with scripts/hw_eval.py touchoff)."""

    def __init__(self, dz: float = 0.0):
        super().__init__()
        self.dz = float(dz)

    def fk(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, R = super().fk(q_arm)
        p[2] += self.dz
        return p, R


@dataclass
class CartesianController:
    """Integrates bounded increments into a commanded target and produces joint goals (rad)."""
    kin: Kinematics
    bounds: dict
    max_dpos: float = 0.010
    max_dyaw: float = np.deg2rad(8.0)
    max_lead: float = 0.03
    max_joint_step: float = np.deg2rad(12.0)   # per 0.1 s, below the servo speed setting
    p_cmd: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw_cmd: float = 0.0
    grip_frac: float = 1.0
    grip_binary: bool = False
    q_cmd: np.ndarray = field(default_factory=lambda: np.zeros(5))
    ik_err: float = 0.0
    # Slow integral correction of the joint goals (0 = off, the original controller). Real STS3215 servos stop short
    # of their goal (gear friction + soft position gain: up to ~2 deg against gravity, identified 2026-11-28), so a
    # commanded pose is reached only to a few mm. While a joint is nearly still and within i_band of its command,
    # the goal sent is pushed further by i_gain x the remaining error per control step (capped at i_cap); a large
    # error (the arm is moving) bleeds it off. Arm-agnostic: no per-arm calibration, the same code in sim and on
    # hardware.
    i_gain: float = 0.0
    i_band: float = np.deg2rad(4.0)
    i_cap: float = np.deg2rad(3.0)
    i_still: float = np.deg2rad(0.5)          # per-step joint motion below which a joint counts as still
    i_comp: np.ndarray = field(default_factory=lambda: np.zeros(5))
    q_prev: np.ndarray = field(default_factory=lambda: np.zeros(5))

    @classmethod
    def from_task(cls, kin: Kinematics, task: dict) -> "CartesianController":
        c = task["control"]
        return cls(kin, task["workspace"]["bounds"], c["max_dpos_m"], np.deg2rad(c["max_dyaw_deg"]),
                   c["max_target_lead_m"])

    roll_margin: float = np.deg2rad(10.0)

    def reset(self, q_meas_arm: np.ndarray, grip_frac: float = 1.0):
        p, R = self.kin.fk(q_meas_arm)
        self.p_cmd, self.yaw_cmd = self._clip_p(p), self.kin.raw_yaw(R)
        self.q_cmd = np.asarray(q_meas_arm, float).copy()
        self.grip_frac = grip_frac
        self.i_comp = np.zeros(5)
        self.q_prev = np.asarray(q_meas_arm, float).copy()

    def _clip_p(self, p):
        b = self.bounds
        return np.array([np.clip(p[0], *b["x"]), np.clip(p[1], *b["y"]), np.clip(p[2], *b["z"])])

    def step(self, action: np.ndarray, q_meas_arm: np.ndarray) -> tuple[np.ndarray, float]:
        a = np.clip(np.asarray(action, float), -1, 1)
        p_meas, _, _ = self.kin.tcp_pose(q_meas_arm)
        p = self.p_cmd + a[:3] * self.max_dpos
        lead = p - p_meas
        n = np.linalg.norm(lead)
        if n > self.max_lead:
            p = p_meas + lead * (self.max_lead / n)
        self.p_cmd = self._clip_p(p)
        # absolute yaw command, limited so the wrist roll it implies stays inside its range (gripper-down:
        # d(yaw) == d(roll) at fixed pan); a policy pushing past the limit simply saturates
        _, R = self.kin.fk(q_meas_arm)
        raw = self.kin.raw_yaw(R)
        y = self.yaw_cmd + a[3] * self.max_dyaw
        dy = float((y - raw + np.pi) % (2 * np.pi) - np.pi)
        roll = q_meas_arm[4]
        dy = float(np.clip(dy, self.kin.lo[4] + self.roll_margin - roll, self.kin.hi[4] - self.roll_margin - roll))
        self.yaw_cmd = raw + float(np.clip(dy, -np.pi / 2, np.pi / 2))
        self.grip_frac = (1.0 if a[4] > 0 else 0.0) if self.grip_binary else 0.5 * (a[4] + 1.0)
        q, self.ik_err = self.kin.ik(self.p_cmd, self.yaw_cmd, self.q_cmd)
        self.q_cmd = self.q_cmd + np.clip(q - self.q_cmd, -self.max_joint_step, self.max_joint_step)
        if self.i_gain <= 0:
            return self.q_cmd.copy(), self.grip_rad()
        qm = np.asarray(q_meas_arm, float)
        err = self.q_cmd - qm
        still = np.abs(qm - self.q_prev) < self.i_still
        near = np.abs(err) < self.i_band
        self.i_comp = np.where(near & still, self.i_comp + self.i_gain * err,
                               np.where(near, self.i_comp, 0.5 * self.i_comp))   # moving far: bleed off
        self.i_comp = np.clip(self.i_comp, -self.i_cap, self.i_cap)
        self.q_prev = qm.copy()
        return self.q_cmd + self.i_comp, self.grip_rad()

    def grip_rad(self, frac: float | None = None) -> float:
        f = self.grip_frac if frac is None else frac
        if self.grip_binary:
            return GRIP_OPEN_RAD if f > 0.5 else GRIP_SQUEEZE_RAD
        return grip_frac_to_rad(f)
