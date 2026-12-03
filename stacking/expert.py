"""Scripted privileged expert for the place stages (sim only: reads true block poses and the episode's calibration
offsets). Used as an imitation target (train.py --bc-expert, scripts/dagger.py): the policy never sees its output.

MARKOV: the action is a function of the current state only (no hidden phase / counters), so a policy that sees the
same state can imitate it exactly. (A phased version, kept in expert_phased.py.bak, gave contradictory labels at the
same pose -- lift = up, align = hold, lower = down -- which a cloned policy averaged into hovering.)

  not holding:  hover height above the nearest free block shrinks smoothly with the xy / yaw error; open jaws;
                close once centred at grasp height
  holding:      carry height above the support shrinks smoothly with the xy / yaw error of the block vs the support;
                open once the block is centred and nearly touching
  released block resting on the support: open jaws, retreat up
  stage 6 (build), nothing pickable left or the tower full: open jaws, go home and hold (the done state)

Targets are absolute: the controller integrates a[:3] * max_dpos into its commanded point, so the expert commands
(desired point - commanded point) / max_dpos (a stable position servo despite the servo lag). Errors are measured
in the true frame and applied in the controller's (miscalibrated) frame, like a perfect visual servo.
"""
from __future__ import annotations

import numpy as np

from .control import wrap_pi2


def _rect_dist(xy, fp):
    """Distance from a point to an oriented rectangle footprint (x, y, yaw, hx, hy); 0 inside."""
    c, s = np.cos(fp[2]), np.sin(fp[2])
    d = np.asarray(xy, float) - np.array(fp[:2])
    u, v = c * d[0] + s * d[1], -s * d[0] + c * d[1]
    return float(np.hypot(max(abs(u) - fp[3], 0.0), max(abs(v) - fp[4], 0.0)))


def _ramp(x, x0, x1):
    return float(np.clip((x - x0) / (x1 - x0), 0.0, 1.0))


class ScriptedExpert:
    HOVER = 0.03            # m: approach height over a free block (TCP above block centre)
    CLEAR = 0.02            # m: carry height of the held block's bottom over the support top
    LIFT = 0.055            # m: stage 1 (lift task): held block's bottom over the table (success at > 4 cm)
    # The TCP is the centre of a closed 23 mm grip, so the fixed jaw's inner face sits exactly half a block width
    # from it: a centred descent has ZERO clearance on the fixed-jaw side and any error lands that pad on the block
    # edge and tips it (13 of 14 misses, scripts/diag/expert_grasp_miss.py, 2026-11-30). Descend with the block
    # offset toward the open moving jaw; closing pushes it back against the fixed pad (centred grasp).
    PAD_CLEAR = 0.004       # m
    PAD_BOTTOM = 0.009      # m: pad bottoms below the TCP (scene.PAD_BOTTOM_BELOW_TCP)
    TCP_MAX = 0.097         # m: gripper-down reach ceiling near the stack spot (checked 2026-11-30: 10 cm, margin)

    def __init__(self, env):
        self.e = env
        self.phase = "approach"

    def reset(self):
        self.phase = "approach"

    def _gbody(self):
        if not hasattr(self, "_gb"):
            self._gb = self.e.model.body("gripper_link").id
        return self._gb

    def _reachable(self, dyaw, qm):
        """The block is symmetric under 180 deg: grasp the other way round if the wrist roll can't turn that far."""
        e = self.e
        lo, hi = e.kin.lo[4] + e.ctrl.roll_margin, e.kin.hi[4] - e.ctrl.roll_margin
        if not (lo <= qm[4] + dyaw <= hi):
            alt = dyaw - np.sign(dyaw) * np.pi
            if lo <= qm[4] + alt <= hi:
                return alt
        return dyaw

    def act(self) -> np.ndarray:
        e = self.e
        c = e.ctrl
        qt = e.data.qpos[e.ids.qadr_arm[:5]]
        qm = qt + e.q_off                                         # what the controller measures
        tcp_k, _, _ = e.kin.tcp_pose(qm)
        raw_k = e.kin.raw_yaw(e.kin.fk(qm)[1])
        tcp_t = e.data.site_xpos[e.ids.tcp_site].copy()
        _, yaw_t, _ = e.kin_true.tcp_pose(qt)
        touch, _, _ = e._contacts()
        held = e._held_block(touch)
        top, sy = e._support_top()
        a = np.zeros(5, np.float32)

        def go(p_true_goal, yaw_delta, zlim=1.0):
            goal = tcp_k + (p_true_goal - tcp_t)                  # true-frame error, applied in controller frame
            d = (goal - c.p_cmd) / c.max_dpos
            a[:2] = np.clip(d[:2], -1, 1)
            a[2] = np.clip(d[2], -zlim, zlim)
            ygoal = raw_k + yaw_delta
            a[3] = np.clip(float((ygoal - c.yaw_cmd + np.pi) % (2 * np.pi) - np.pi) / c.max_dyaw, -1, 1)

        if held is not None and e.stage == 1:              # lift task: straight up past the 4 cm success height
            p, _, _ = e._block_state(held)
            h = p[2] - e.bsize[held][2] / 2 - e.table_dz
            a[4] = -1.0
            go(tcp_t + np.array([0.0, 0.0, self.LIFT - h]), 0.0)
            self.phase = "carry"
            return a
        if held is not None:
            p, y, _ = e._block_state(held)
            bottom = p[2] - e.bsize[held][2] / 2
            dxy = top[:2] - p[:2]
            exy = float(np.linalg.norm(dxy))
            dyaw = float(wrap_pi2(sy - y))
            # carry height: full clearance while > 8 mm / 6 deg off, down to touching when within 1.5 mm / 2 deg
            # build (stage 6), first block on the EMPTY spot: nothing to see there, and a camera student's robot-frame
            # estimate is ~1 cm off (calibration noise) -- the base only needs 15 mm, so ask for 8 mm, not 2 mm
            loose = e.stage == 6 and not e.stack
            r0, r1, rel = (0.006, 0.015, 0.008) if loose else (0.0015, 0.008, 0.002)
            off = max(_ramp(exy, r0, r1), _ramp(abs(dyaw), np.deg2rad(2), np.deg2rad(6)))
            h_goal = 0.001 + self.CLEAR * off
            if exy > 0.03:
                h_goal = self.CLEAR + 0.01                        # far: carry high
            h = bottom - top[2]
            # tall towers (v3, up to 5 under the held block): the gripper-down TCP tops out at ~10 cm, so cap the
            # carry height there, and while the held block is not yet above the tower top and still off to the
            # side, rise first without moving across (a handover at ~7 cm is below a 5-block tower's top)
            h_cap = h + (self.TCP_MAX - tcp_t[2])
            h_goal = min(h_goal, max(0.001, h_cap))
            lat = dxy
            if exy > 0.02 and h < min(0.006, h_goal - 0.002):
                lat = np.zeros(2)
            a[4] = -1.0
            go(tcp_t + np.array([lat[0], lat[1], h_goal - h]), dyaw, zlim=1.0 if h > 0.01 else 0.4)
            if exy < rel and abs(dyaw) < np.deg2rad(4.0 if loose else 2.5) and h < 0.003:
                a[4] = 1.0
                self.phase = "release"
            else:
                self.phase = "carry"
            return a
        cands = [i for i in e.free_idx if i not in e.stack]
        # just released: a candidate resting on the support right under the gripper -> retreat with open jaws
        for i in cands:
            p, _, tilt = e._block_state(i)
            on_sup = abs(p[2] - e.bsize[i][2] / 2 - top[2]) < 0.003 and np.linalg.norm(p[:2] - top[:2]) < 0.0115
            if on_sup and np.linalg.norm(p[:2] - tcp_t[:2]) < 0.03:
                a[4] = 1.0
                a[2] = 1.0 if tcp_t[2] < p[2] + 0.04 else 0.0
                if tcp_t[2] > self.TCP_MAX - 0.012:              # at the reach limit (tall tower): back away sideways
                    d = tcp_t[:2] - p[:2]
                    d = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-3 else np.array([-1.0, 0.0])
                    a[:2] = d
                self.phase = "retreat"
                return a
        if e.stage == 6 and e.build_done_state(touch):
            # build done (nothing pickable left, or the tower is full): jaws open, go home and hold still there.
            # Near a tower and below its top: rise first so the jaws can't sweep it.
            home = np.array(e.task["build"]["home_tcp_m"], float)
            g = home.copy()
            if np.linalg.norm(tcp_t[:2] - top[:2]) < 0.07 and tcp_t[2] < top[2] + self.PAD_BOTTOM + 0.015:
                g = np.array([tcp_t[0], tcp_t[1], min(self.TCP_MAX, top[2] + self.PAD_BOTTOM + 0.03)])
            raw_t = e.kin_true.raw_yaw(e.kin_true.fk(qt)[1])
            go(g, float((0.0 - raw_t + np.pi) % (2 * np.pi) - np.pi))
            a[4] = 1.0
            self.phase = "done"
            return a
        if not cands:
            a[4] = 1.0
            self.phase = "done"
            return a
        i = min(cands, key=lambda k: np.linalg.norm(e.data.xpos[e.ids.blocks[k]][:2] - tcp_t[:2]))
        if getattr(e, "_v3", False):                    # v3 clutter: nearest uncovered block with room for the jaws
            t_ = e.grasp_target(tcp_t, touch)
            if t_ is not None:
                i = t_
        p, y, _ = e._block_state(i)
        p_blk = p.copy()
        xg = e.data.xmat[self._gbody()].reshape(3, 3)[:, 0]      # gripper x: fixed jaw (-) -> moving jaw (+)
        xg = np.array([xg[0], xg[1], 0.0]) / max(1e-6, float(np.hypot(xg[0], xg[1])))
        b6 = e.stage == 6
        p = p - (0.006 if b6 else self.PAD_CLEAR) * xg            # TCP target: block sits PAD_CLEAR toward the moving jaw
        dyaw = self._reachable(float(wrap_pi2(y - yaw_t)), qm)
        exy = float(np.linalg.norm(p[:2] - tcp_t[:2]))
        if b6:
            # build: the open jaws (42 mm) leave ~+-6 mm across the 23 mm block (6 mm aim offset) but along its 75 mm
            # length 10-15 mm hardly matters -- weigh the length-wise error 1/2.5 (2026-12-03: the camera student hovered
            # 3-6 mm off and never got a "descend" label under the isotropic test)
            dd = p[:2] - tcp_t[:2]
            u = np.array([np.cos(y), np.sin(y)])
            exy = float(np.hypot(dd @ np.array([-u[1], u[0]]), (dd @ u) / 2.5))
        # descend as it centres; the pad bottoms (9 mm below the TCP) stay above the block top until within ~2.5 mm
        # build (stage 6): wider centring before the descent (the open jaws leave ~+-8 mm around the block); the camera
        # student hovered 5-10 mm off-centre forever under the 1.5-7 mm ramp (2026-12-03)
        # 2026-12-03 hover diagnosis (scripts/diag/hover_diag.py): the student hovered at ~7 mm / 4-5 deg, right at this
        # gate, getting "stay high, centre" labels it could not act on -- build gate widened to the open jaws' tolerance
        g0, g1, gat = (0.005, 0.012, 0.007) if e.stage == 6 else (0.0015, 0.007, 0.003)
        y0, y1, yat = (4.0, 9.0, 6.0) if e.stage == 6 else (2.0, 6.0, 4.0)
        off = max(_ramp(exy, g0, g1), _ramp(abs(dyaw), np.deg2rad(y0), np.deg2rad(y1)))
        # grasp height: pad bottoms (9 mm below the TCP) 2 mm above the block's bottom face. Aiming the TCP at the
        # block centre pressed both pads into the table and the moving jaw's tip dragged instead of closing
        # (2026-11-30); it also keeps the pads off whatever block a pile block rests on.
        grasp_dz = self.PAD_BOTTOM - e.bsize[i][2] / 2 + 0.002
        z_goal = p[2] + grasp_dz + self.HOVER * off
        if e.stack:
            # (build) within 4 cm of the tower's top footprint: keep the pad bottoms 12 mm above the tower top, so the
            # open jaws can't sweep it while leaving a placement for the next block (targets keep 4.5 cm clear)
            if _rect_dist(tcp_t[:2], e._footprint(e.stack[-1])) < 0.04:
                z_goal = max(z_goal, min(self.TCP_MAX, top[2] + self.PAD_BOTTOM + 0.012))
        dz = tcp_t[2] - p[2]
        at_grasp = exy < gat and abs(dyaw) < np.deg2rad(yat) and dz < grasp_dz + 0.003
        # missed grasp (Markov: current jaw opening and speed): jaws commanded closed, well short of open, stopped, and
        # no block between both pads (a pad sitting on the block edge, or closed past it) -> open and back off up; the
        # approach rule then retries. Without this the expert sat closed on top of / beside the block for the rest of
        # the episode (~30 % of table starts, 2026-11-29).
        gap = float(np.interp(e.data.qpos[e.ids.qadr_arm[5]], *e._grip_table))
        jvel = abs(float(e.data.qvel[e.model.jnt_dofadr[e.model.joint("gripper").id]]))
        if c.grip_frac < 0.5 and gap < 0.035 and jvel < 0.05:
            a[4] = 1.0
            go(np.array([p[0], p[1], p[2] + self.PAD_BOTTOM + 0.5 * self.HOVER]), dyaw)
            self.phase = "approach"
            return a
        del p_blk
        a[4] = -1.0 if at_grasp else 1.0
        go(np.array([p[0], p[1], z_goal]), dyaw, zlim=1.0 if dz > 0.015 else 0.5)
        self.phase = "close" if at_grasp else "approach"
        return a
