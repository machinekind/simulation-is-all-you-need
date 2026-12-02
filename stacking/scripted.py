"""Privileged scripted pick-and-place oracle. Uses SIMULATOR STATE: for physics/reward validation and as
a feasibility reference only. It must never be used as, or inside, a deployed policy."""
from __future__ import annotations

import numpy as np

from .control import wrap_pi2


class ScriptedStacker:
    def __init__(self, env, z_travel=0.075, tcp_above_table=0.0105):
        self.env, self.z_travel, self.tcp_low = env, z_travel, tcp_above_table
        self.reset()

    def reset(self):
        self.phase, self.target, self.wait, self.hold_dz = "approach", None, 0, None

    def _tcp(self):
        e = self.env
        p, yaw, _ = e.kin.tcp_pose(e.data.qpos[e.ids.qadr_arm[:5]])
        return p, yaw

    def _raw_yaw(self):
        e = self.env
        _, R = e.kin.fk(e.data.qpos[e.ids.qadr_arm[:5]])
        return float(np.arctan2(R[1, 1], R[0, 1]))

    def _act(self, p_t, yaw_t, grip, gain=1.0, absolute_yaw=False):
        e = self.env
        p, yaw = self._tcp()
        if absolute_yaw:                         # choose the gripper branch (which side the moving jaw is on)
            ey = float((yaw_t - self._raw_yaw() + np.pi) % (2 * np.pi) - np.pi)
        else:
            ey = float(wrap_pi2(yaw_t - yaw))
        a = np.zeros(5, np.float32)
        a[:3] = np.clip(gain * (np.asarray(p_t) - p) / e.ctrl.max_dpos, -1, 1)
        a[3] = np.clip(ey / e.ctrl.max_dyaw, -1, 1)
        a[4] = grip
        return a, np.linalg.norm(np.asarray(p_t) - p), abs(ey)

    def _grasp_yaw(self, i):
        """Of the two symmetric grasp yaws, pick the one whose moving-jaw side has more free space."""
        e = self.env
        bp, byaw, _ = e._block_state(i)
        others = [e._block_state(j)[0][:2] for j in range(e.nb) if j != i and j < getattr(e, "n_active", e.n_total)]
        best, score = None, -1.0
        raw, roll = self._raw_yaw(), e.data.qpos[e.ids.qadr_arm[4]]
        lo, hi = e.kin.lo[4] + np.deg2rad(15), e.kin.hi[4] - np.deg2rad(15)
        for y in (byaw, byaw + np.pi, byaw - np.pi):
            if not (lo <= roll + float((y - raw + np.pi) % (2 * np.pi) - np.pi) <= hi):
                continue                         # wrist roll can't get there
            xg = np.array([np.sin(y), -np.cos(y)])          # gripper x (towards the moving jaw)
            probe = bp[:2] + 0.03 * xg
            sc = min([np.linalg.norm(probe - o) for o in others] + [1.0])
            if sc > score:
                best, score = y, sc
        return byaw if best is None else best

    def __call__(self, obs=None):
        e = self.env
        cands = [i for i in e.free_idx if i not in e.stack]
        if self.target is None or self.target in e.stack:
            if e.pending is not None:
                self.phase = "retreat"
            elif not cands:
                return np.array([0, 0, 0.3, 0, 1], np.float32)
            else:
                tcp, _ = self._tcp()
                self.target = min(cands, key=lambda i: np.linalg.norm(e._block_state(i)[0][:2] - tcp[:2]))
                self.phase = "approach" if e.in_hand != self.target else "lift"
                self.gyaw = self._grasp_yaw(self.target)
                e.in_hand = None
        i = self.target
        bp, byaw, _ = e._block_state(i)
        if self.phase in ("transport", "lower"):
            touch, _, _ = e._contacts()
            if e._held_block(touch) != i:       # lost or never had it: start over
                self.phase = "approach"
        top, syaw = e._support_top()
        tcp, _ = self._tcp()
        # travel height clears the tower: pad bottoms are 9 mm and a held block's bottom ~10.5 mm below the TCP
        zt_tower = float(np.clip(top[2] + 0.025, self.z_travel, 0.098))
        near = lambda xy: np.linalg.norm(np.asarray(xy[:2]) - top[:2]) < 0.07
        zt = zt_tower if (near(tcp) or self.phase in ("transport", "lower")) else 0.05
        # one-sided gripper: shift the grasp centre 5 mm toward the fixed jaw side (-x) so the fixed pad, whose
        # inner face is 11.5 mm from the TCP, clears the block edge; the moving jaw then pushes the block over
        _, R = e.kin.fk(e.data.qpos[e.ids.qadr_arm[:5]])
        xg = R[:, 0].copy()
        xg[2] = 0
        xg /= np.linalg.norm(xg) + 1e-9
        gx, gy = bp[0] - 0.005 * xg[0], bp[1] - 0.005 * xg[1]   # fixed pad is on -x
        if self.phase == "approach":
            gyaw = getattr(self, "gyaw", byaw)
            goal = [gx, gy, zt] if tcp[2] > zt - 0.01 else [tcp[0], tcp[1], zt]   # rise near the tower, then move
            a, err, yerr = self._act(goal, gyaw, 1, absolute_yaw=True)
            z_goal = 0.05 if not near([gx, gy]) else zt_tower
            err = np.linalg.norm(np.array([gx, gy, z_goal]) - tcp)
            if err < 0.004 and yerr < 0.04:
                self.phase = "descend"
        elif self.phase == "descend":
            a, err, _ = self._act([gx, gy, e.table_dz + self.tcp_low], getattr(self, "gyaw", byaw), 1, absolute_yaw=True)
            if err < 0.003:
                self.phase, self.wait = "close", 0
        elif self.phase == "close":
            a, _, _ = self._act([bp[0], bp[1], e.table_dz + self.tcp_low], byaw, -1)
            self.wait += 1
            if self.wait >= 6:
                self.phase = "lift"
                self.hold_dz = None
        elif self.phase == "lift":
            if self.hold_dz is None:
                self.hold_dz = tcp[2] - (bp[2] - e.bsize[i][2] / 2)   # TCP height above block bottom
            a, err, _ = self._act([tcp[0], tcp[1], zt], syaw, -1)
            if tcp[2] > zt - 0.008:
                self.phase = "transport"
        elif self.phase == "transport":
            off = bp[:2] - tcp[:2]                                  # block offset in hand
            a, err, yerr = self._act([top[0] - off[0], top[1] - off[1], zt], syaw - (byaw - self._tcp()[1]), -1)
            if np.linalg.norm(bp[:2] - top[:2]) < 0.002 and yerr < 0.03:
                self.phase, self.wait = "lower", 0
        elif self.phase == "lower":
            off = bp[:2] - tcp[:2]
            z_place = top[2] + self.hold_dz + 0.001
            a, err, _ = self._act([top[0] - off[0], top[1] - off[1], z_place], syaw - (byaw - self._tcp()[1]), -1, gain=0.6)
            self.wait += 1
            gap = (bp[2] - e.bsize[i][2] / 2) - top[2]
            if (gap < 0.0015 and np.linalg.norm(bp[:2] - top[:2]) < 0.003) or self.wait > 25:
                self.phase, self.wait = "release", 0
        elif self.phase == "release":
            a, _, _ = self._act(tcp, self._tcp()[1], 1)
            a[:3] = 0
            self.wait += 1
            if self.wait >= 5:
                self.phase = "retreat"
        else:  # retreat
            a, err, _ = self._act([tcp[0], tcp[1], min(top[2] + 0.04, 0.098)], self._tcp()[1], 1)
            if e.pending is None and i not in e.stack and err < 0.004:
                self.phase = "approach"              # placement failed: try again
        return a
