"""PyTorch FK and smooth high-tilt gripper-down DLS-IK for the SO-101 arm."""
from __future__ import annotations

import mujoco
import numpy as np
import torch

from stacking.control import Kinematics
from stacking.scene import ARM_JOINTS


def _quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=np.float64))
    return R.reshape(3, 3)


def _axis_angle_rotmat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    c = torch.cos(angle)
    s = torch.sin(angle)
    omc = 1.0 - c
    x, y, z = axis[0], axis[1], axis[2]
    row0 = torch.stack([c + x * x * omc, x * y * omc - z * s, x * z * omc + y * s], dim=-1)
    row1 = torch.stack([y * x * omc + z * s, c + y * y * omc, y * z * omc - x * s], dim=-1)
    row2 = torch.stack([z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class SO101Kinematics:
    """Analytical FK & gripper-down damped-least-squares IK extracted from the SO-101 URDF."""

    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        kin = Kinematics()
        m = kin.m
        self.lo = torch.as_tensor(kin.lo, dtype=torch.float32, device=self.device)
        self.hi = torch.as_tensor(kin.hi, dtype=torch.float32, device=self.device)

        j_ids = [m.joint(j).id for j in ARM_JOINTS]
        b_ids = [int(m.jnt_bodyid[j]) for j in j_ids]
        base_bid = int(m.body_parentid[b_ids[0]])
        d0 = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d0)
        self.R_base = torch.as_tensor(d0.xmat[base_bid].reshape(3, 3), dtype=torch.float32, device=self.device)
        self.p_base = torch.as_tensor(d0.xpos[base_bid], dtype=torch.float32, device=self.device)

        self.b_pos, self.b_rot, self.j_pos, self.j_axis = [], [], [], []
        for jid, bid in zip(j_ids, b_ids):
            self.b_pos.append(torch.as_tensor(m.body_pos[bid], dtype=torch.float32, device=self.device))
            self.b_rot.append(torch.as_tensor(_quat_to_rotmat_np(m.body_quat[bid]), dtype=torch.float32, device=self.device))
            self.j_pos.append(torch.as_tensor(m.jnt_pos[jid], dtype=torch.float32, device=self.device))
            ax = m.jnt_axis[jid] / np.linalg.norm(m.jnt_axis[jid])
            self.j_axis.append(torch.as_tensor(ax, dtype=torch.float32, device=self.device))

        self.tcp_local = torch.as_tensor(m.site_pos[kin.site], dtype=torch.float32, device=self.device)
        self._eye6 = torch.eye(6, dtype=torch.float32, device=self.device)
        self._z_up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            _, _, j0, _ = self.fk(torch.zeros((1, 5), dtype=torch.float32, device=self.device))
            self.p_pan_xy = j0[0, 0, :2].clone()

    def fk(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = q.shape[0]
        R = self.R_base.unsqueeze(0).expand(B, -1, -1)
        p = self.p_base.unsqueeze(0).expand(B, -1)
        j_origs, j_axes = [], []
        for i in range(5):
            p = p + torch.einsum("bij,j->bi", R, self.b_pos[i])
            R = torch.einsum("bij,jk->bik", R, self.b_rot[i])
            p_j = p + torch.einsum("bij,j->bi", R, self.j_pos[i])
            ax_w = torch.einsum("bij,j->bi", R, self.j_axis[i])
            j_origs.append(p_j)
            j_axes.append(ax_w)
            R_j = _axis_angle_rotmat(self.j_axis[i], q[:, i])
            R = torch.einsum("bij,bjk->bik", R, R_j)
            p = p_j - torch.einsum("bij,j->bi", R, self.j_pos[i])
        p_tcp = p + torch.einsum("bij,j->bi", R, self.tcp_local)
        return p_tcp, R, torch.stack(j_origs, dim=1), torch.stack(j_axes, dim=1)

    @staticmethod
    def raw_yaw(R: torch.Tensor) -> torch.Tensor:
        return torch.atan2(R[:, 1, 1], R[:, 0, 1])

    def ik_step(
        self,
        p_target: torch.Tensor,
        yaw_target: torch.Tensor,
        q_seed: torch.Tensor,
        iters: int = 12,
        lam: float = 1e-3,
        smooth_high_tilt: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = q_seed.clamp(self.lo, self.hi)
        if smooth_high_tilt:
            tilt = ((p_target[:, 2] - 0.068) / 0.127).clamp(0.0, 1.0) * (36.0 * torch.pi / 180.0)
            dxy = p_target[:, :2] - self.p_pan_xy.unsqueeze(0)
            r_xy = torch.hypot(dxy[:, 0], dxy[:, 1]).clamp(min=1e-6)
            ux, uy = dxy[:, 0] / r_xy, dxy[:, 1] / r_xy
            st, ct = torch.sin(tilt), torch.cos(tilt)
            z_des = torch.stack([-st * ux, -st * uy, ct], dim=-1)
            t1 = torch.stack([ct * ux, ct * uy, st], dim=-1)
            t2 = torch.stack([-uy, ux, torch.zeros_like(ux)], dim=-1)
            cy_t, sy_t = torch.cos(yaw_target), torch.sin(yaw_target)
            z_y = (st / ct.clamp(min=1e-4)) * (ux * cy_t + uy * sy_t)
            y_des = torch.stack([cy_t, sy_t, z_y], dim=-1)
            y_des = y_des / torch.linalg.norm(y_des, dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            z_des = self._z_up.unsqueeze(0).expand(q.shape[0], -1)
        eye6 = self._eye6.unsqueeze(0)

        for _ in range(iters):
            p, R, j_origs, j_axes = self.fk(q)
            ep = p_target - p
            z_g = R[:, :, 2]
            ez = torch.cross(z_g, z_des, dim=-1)
            r_vec = p.unsqueeze(1) - j_origs
            Jp = torch.cross(j_axes, r_vec, dim=-1).transpose(1, 2)
            Jr = j_axes.transpose(1, 2)

            if smooth_high_tilt:
                ez_t1 = (ez * t1).sum(dim=-1, keepdim=True)
                ez_t2 = (ez * t2).sum(dim=-1, keepdim=True)
                y_g = R[:, :, 1]
                y_g_perp = y_g - (y_g * z_des).sum(dim=-1, keepdim=True) * z_des
                y_g_u = y_g_perp / torch.linalg.norm(y_g_perp, dim=-1, keepdim=True).clamp(min=1e-6)
                sin_e = (torch.cross(y_g_u, y_des, dim=-1) * z_des).sum(dim=-1)
                cos_e = (y_g_u * y_des).sum(dim=-1)
                eyaw = torch.atan2(sin_e, cos_e).unsqueeze(-1)
                e = torch.cat([ep, 0.3 * ez_t1, 0.3 * ez_t2, 0.3 * eyaw], dim=-1)
                Jr_t1 = torch.einsum("bi,bij->bj", t1, Jr).unsqueeze(1)
                Jr_t2 = torch.einsum("bi,bij->bj", t2, Jr).unsqueeze(1)
                Jr_z = torch.einsum("bi,bij->bj", z_des, Jr).unsqueeze(1)
                J = torch.cat([Jp, 0.3 * Jr_t1, 0.3 * Jr_t2, 0.3 * Jr_z], dim=1)
            else:
                yaw = torch.atan2(R[:, 1, 1], R[:, 0, 1])
                eyaw = (yaw_target - yaw + torch.pi) % (2.0 * torch.pi) - torch.pi
                e = torch.cat([ep, 0.3 * ez[:, :2], 0.3 * eyaw.unsqueeze(-1)], dim=-1)
                J = torch.cat([Jp, 0.3 * Jr[:, :2, :], 0.3 * Jr[:, 2:3, :]], dim=1)

            JJT = torch.bmm(J, J.transpose(1, 2)) + lam * eye6
            dq = torch.bmm(J.transpose(1, 2), torch.linalg.solve(JJT, e.unsqueeze(-1))).squeeze(-1)
            q = (q + dq.clamp(-0.25, 0.25)).clamp(self.lo, self.hi)

        p_fin, _, _, _ = self.fk(q)
        err = torch.linalg.norm(p_target - p_fin, dim=-1)
        return q, err
