"""STS3215 servo command path, shared by the simulator (env.py), the hardware loop (hw.py) and the identification
fit (scripts/sysid_fit.py), so the three see exactly the same goal stream.

  policy step q_goal (10 Hz)
    -> GoalFilter       host side (our code, also on hardware): 1st-order pre-filter + critically damped 2nd order,
                        state carried across steps; turns the 10 Hz goal jumps into a smooth 100 Hz goal stream
    -> ServoProfile     inside the servo firmware: transport latency, then a trapezoidal setpoint profile with the
                        Goal_Velocity / Acceleration registers our code writes (HwLimits: 300 steps/s, 30 x 100
                        steps/s^2), i.e. ~26 deg/s and ~260 deg/s^2 -- identified 2026-11-28 (data/sysid)
    -> position loop    MuJoCo position actuator (kp, kv, torque limit) + joint friction / rotor inertia; the
                        identified numbers live in config/servo_sysid.yaml (written by scripts/sysid_fit.py)
"""
from __future__ import annotations

import numpy as np

STEP_RAD = 2 * np.pi / 4096                  # one encoder count
# joint friction constraint time constant (MuJoCo dof_solref): the STS3215 gearbox self-locks -- a stopped joint
# stays put against gravity; MuJoCo's default (0.02 s) lets it creep. 0.002 = 2 x the 1 ms physics step.
FRICTION_TC = 0.002


def register_vmax(goal_velocity: int) -> float:
    """Goal_Velocity register (steps/s) -> rad/s."""
    return goal_velocity * STEP_RAD


def register_amax(accel: int) -> float:
    """Acceleration register (units of 100 steps/s^2 on the STS series) -> rad/s^2."""
    return accel * 100 * STEP_RAD


class GoalFilter:
    """The host-side goal smoother (was inline in HardwareRobot.act). Vectorised over joints."""

    def __init__(self, q0: np.ndarray):
        self.reset(q0)

    def reset(self, q0):
        q0 = np.asarray(q0, float)
        self.x, self.v, self.y = q0.copy(), np.zeros_like(q0), q0.copy()

    def run(self, q_goal, duration: float, rate_hz: float, lo=None, hi=None):
        """Yields the smoothed goal at each of int(duration * rate_hz) ticks."""
        h = 1.0 / rate_hz
        wn = 3.5 / max(duration, 0.05)
        q_goal = np.asarray(q_goal, float)
        for _ in range(int(round(duration * rate_hz))):
            self.y = self.y + (q_goal - self.y) * min(1.0, 1.5 * wn * h)
            a_ = wn * wn * (self.y - self.x) - 2.0 * wn * self.v
            self.v = self.v + a_ * h
            self.x = self.x + self.v * h
            if lo is not None:
                self.x = np.clip(self.x, lo, hi)
            yield self.x.copy()


class ServoProfile:
    """Firmware setpoint generator: goals arrive after `latency` s, the internal setpoint s moves toward the newest
    goal with |ds/dt| <= vmax and |d2s/dt2| <= amax (trapezoid, decelerating in time to stop at the goal)."""

    def __init__(self, n: int, vmax, amax, latency: float = 0.0):
        self.n = n
        self.set_params(vmax, amax, latency)
        self.reset(np.zeros(n))

    def set_params(self, vmax, amax, latency):
        self.vmax = np.broadcast_to(np.asarray(vmax, float), (self.n,)).copy()
        self.amax = np.broadcast_to(np.asarray(amax, float), (self.n,)).copy()
        self.latency = float(latency)

    def reset(self, q0):
        self.s = np.asarray(q0, float).copy()
        self.v = np.zeros(self.n)
        self.goal = self.s.copy()
        self.queue = []                       # (arrival time, goal)

    def command(self, t: float, goal):
        self.queue.append((t + self.latency, np.asarray(goal, float).copy()))

    def step(self, t: float, h: float) -> np.ndarray:
        while self.queue and self.queue[0][0] <= t:
            self.goal = self.queue.pop(0)[1]
        e = self.goal - self.s
        # velocity that can still stop at the goal: v^2 = 2 a |e| (with one step of slack against chatter)
        v_stop = np.sqrt(2.0 * self.amax * np.maximum(np.abs(e) - self.amax * h * h, 0.0))
        v_des = np.sign(e) * np.minimum(self.vmax, v_stop)
        dv = np.clip(v_des - self.v, -self.amax * h, self.amax * h)
        self.v = self.v + dv
        step = self.v * h
        # never step past the goal (finite-step overshoot)
        over = np.abs(step) > np.abs(e)
        self.s = np.where(over, self.goal, self.s + step)
        self.v = np.where(over, 0.0, self.v)
        return self.s


DEFAULT_SYSID = {"kp": 30.0, "kv": 1.0, "friction": 0.1, "armature": 0.01, "vmax": register_vmax(300),
                 "amax": register_amax(30), "latency": 0.01, "deadband": 0.002}


def load_sysid() -> dict:
    """Identified servo parameters (config/servo_sysid.yaml, scripts/sysid_fit.py) + the gripper's profile speed
    (same Goal_Velocity register; the jaw angle maps ~1:1 to the servo angle: measured 0.48 rad/s peak)."""
    from . import CONFIG
    import yaml
    p = dict(DEFAULT_SYSID)
    f = CONFIG / "servo_sysid.yaml"
    if f.exists():
        p.update(yaml.safe_load(f.read_text())["params"])
    p.setdefault("grip_vmax", register_vmax(300))
    return p
