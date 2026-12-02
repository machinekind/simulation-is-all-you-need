"""Actor observation vectors, built by the SAME code in simulation (env.py) and on hardware (hw.py).

proprio (29): measured joints q[6] (rad; gripper = URDF jaw angle), TCP position relative to the nominal
  stack centre (3, m), tool yaw [sin2y, cos2y, sin y, cos y] (absolute yaw tells which side the moving jaw
  is on), jaw angle (1), commanded-target lead p_cmd - tcp (3), gripper command (1), previous action (5),
  joint velocity estimate (q - q_prev)/dt * 0.1 (6).
goal (8): stack-region centre offset from nominal x10 (2), [sin, cos](2*stack yaw) (2), perceived stack
  level / 6 (1), blocks in the target tower / 6 (1), task one-hot [lift, stack] (2; always [0, 1] since
  every curriculum stage uses the same goal; kept for compatibility).
"""
from __future__ import annotations

import numpy as np

N_PROPRIO, N_GOAL = 29, 8


def build_proprio(kin, q6, ctrl, prev_action, prev_q6, dt, stack_c0) -> np.ndarray:
    tcp, R = kin.fk(q6[:5])
    yaw = kin.raw_yaw(R)
    return np.concatenate([
        q6, tcp - np.array([stack_c0[0], stack_c0[1], 0.0]),
        [np.sin(2 * yaw), np.cos(2 * yaw), np.sin(yaw), np.cos(yaw)],
        [q6[5]], ctrl.p_cmd - tcp, [ctrl.grip_frac], prev_action,
        (q6 - prev_q6) / dt * 0.1]).astype(np.float32)


def build_goal(stack_c, stack_c0, stack_yaw, level, n_total, lift_only: bool) -> np.ndarray:
    onehot = [1.0, 0.0] if lift_only else [0.0, 1.0]
    return np.array([*(np.asarray(stack_c) - np.asarray(stack_c0)) * 10, np.sin(2 * stack_yaw), np.cos(2 * stack_yaw),
                     level / 6.0, n_total / 6.0, *onehot], np.float32)


class History:
    """Short motion history for the actor (same code in sim and on hardware): for the newest `n` control steps
    k = 0 (now) .. n-1: joints relative to now q_k - q_0 (6), tracking error of that step's command q_cmd_k - q_k
    (5), and the action (5). Lets the policy infer this arm's lag / sag / speed (online identification)."""

    def __init__(self, n: int):
        self.n = n
        self.dim = 16 * n
        self.buf = []

    def reset(self, q6, q_cmd5):
        e = (np.asarray(q6, np.float32).copy(), np.asarray(q_cmd5, np.float32).copy(), np.zeros(5, np.float32))
        self.buf = [e] * self.n

    def push(self, q6, q_cmd5, action) -> np.ndarray:
        self.buf = [(np.asarray(q6, np.float32).copy(), np.asarray(q_cmd5, np.float32).copy(),
                     np.asarray(action, np.float32).copy())] + self.buf[:self.n - 1]
        q0 = self.buf[0][0]
        rows = [np.concatenate([(q - q0) * 10.0, (c - q[:5]) * 10.0, a]) for q, c, a in self.buf]
        return np.concatenate(rows).astype(np.float32)
