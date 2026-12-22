"""Workspace limits, smooth safety barrier, step scaling, and gripper gap mapping for SO-101."""
from __future__ import annotations

import math

import torch

IMG_SIZE = 96
MAX_DXY = 0.012
MAX_DZ = 0.012
MAX_DYAW = math.radians(14.0)
GRIP_MIN = -0.15
GRIP_MAX = 0.85

Z_MIN = 0.0115
Z_MAX = 0.195
MAX_DXY_HIGH = 0.030
MAX_DZ_HIGH = 0.024
DQ_LIM_LOW_DEG = (8.0, 8.0, 8.0, 8.0, 14.0)
DQ_LIM_HIGH_DEG = (18.0, 14.0, 14.0, 14.0, 18.0)
YAW_LEAD_DEG = 15.0
HOLD_STEPS = 5
PICK_MAX_STEPS = 110
PLACE_MAX_STEPS = 95

TORQUE_SCALE_MIN = 0.090
TORQUE_SCALE_MAX = 0.550

# Reachable radial corridor [r_lo(z), r_hi(z)] for gripper-down SO-101 IK.
_Z_KNOTS = (0.0115, 0.0680, 0.0950, 0.1250, 0.1600, 0.1950)
_RLO_KNOTS = (0.1220, 0.1220, 0.1420, 0.1620, 0.1880, 0.2050)
_RHI_KNOTS = (0.3080, 0.2750, 0.2780, 0.2820, 0.2880, 0.2950)

# Inner pad-to-pad gap (m) vs URDF gripper joint angle (rad).
_GRIP_ANG = [-0.15, 0.00, 0.20, 0.40, 0.60, 0.80, 1.00]
_GRIP_GAP = [0.0058, 0.0158, 0.0293, 0.0424, 0.0548, 0.0658, 0.0750]


def grip_rad_to_width_m(rad: float) -> float:
    x = float(rad)
    if x <= _GRIP_ANG[0]:
        return _GRIP_GAP[0]
    if x >= _GRIP_ANG[-1]:
        return _GRIP_GAP[-1]
    for i in range(len(_GRIP_ANG) - 1):
        if _GRIP_ANG[i] <= x <= _GRIP_ANG[i + 1]:
            t = (x - _GRIP_ANG[i]) / (_GRIP_ANG[i + 1] - _GRIP_ANG[i])
            return _GRIP_GAP[i] + t * (_GRIP_GAP[i + 1] - _GRIP_GAP[i])
    return _GRIP_GAP[-1]


def r_bounds_torch(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    zc = z.clamp(_Z_KNOTS[0], _Z_KNOTS[-1])
    r_lo = torch.full_like(zc, _RLO_KNOTS[0])
    r_hi = torch.full_like(zc, _RHI_KNOTS[0])
    for k in range(len(_Z_KNOTS) - 1):
        z0, z1 = _Z_KNOTS[k], _Z_KNOTS[k + 1]
        t = ((zc - z0) / (z1 - z0)).clamp(0.0, 1.0)
        lo_seg = _RLO_KNOTS[k] + t * (_RLO_KNOTS[k + 1] - _RLO_KNOTS[k])
        hi_seg = _RHI_KNOTS[k] + t * (_RHI_KNOTS[k + 1] - _RHI_KNOTS[k])
        in_seg = (zc >= z0) if k == len(_Z_KNOTS) - 2 else ((zc >= z0) & (zc < z1))
        r_lo = torch.where(in_seg, lo_seg, r_lo)
        r_hi = torch.where(in_seg, hi_seg, r_hi)
    return r_lo, r_hi


def step_scaling(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hi_s = ((z - 0.105) / 0.045).clamp(0.0, 1.0)
    step_xy = MAX_DXY + (MAX_DXY_HIGH - MAX_DXY) * hi_s
    step_z = MAX_DZ + (MAX_DZ_HIGH - MAX_DZ) * hi_s
    max_lead = 0.016 + 0.020 * hi_s
    return hi_s, step_xy, step_z, max_lead


def apply_high_yaw_coupling(
    p_meas: torch.Tensor,
    p_cand: torch.Tensor,
    y_cand: torch.Tensor,
    hi_s: torch.Tensor,
) -> torch.Tensor:
    pan_m = torch.atan2(p_meas[:, 1], p_meas[:, 0])
    pan_c = torch.atan2(p_cand[:, 1], p_cand[:, 0])
    d_pan = (pan_c - pan_m + math.pi) % (2.0 * math.pi) - math.pi
    return (y_cand + hi_s * d_pan + math.pi) % (2.0 * math.pi) - math.pi


def clamp_workspace(p_next: torch.Tensor) -> torch.Tensor:
    p = p_next.clone()
    p[:, 0] = p[:, 0].clamp(0.095, 0.315)
    p[:, 1] = p[:, 1].clamp(-0.185, 0.185)
    p[:, 2] = p[:, 2].clamp(Z_MIN, Z_MAX)
    r_xy = torch.hypot(p[:, 0], p[:, 1]).clamp(min=1e-6)
    r_lo, r_hi = r_bounds_torch(p[:, 2])
    sc_r = r_xy.clamp(r_lo, r_hi) / r_xy
    p[:, 0] = p[:, 0] * sc_r
    p[:, 1] = p[:, 1] * sc_r
    return p


def smooth_safety_barrier(
    p_meas: torch.Tensor,
    p_cand: torch.Tensor,
    y_cand: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """C2-smooth action-space cushion near the table floor, robot base keep-out, and outer reach dome."""
    dp = p_cand - p_meas
    p_out = p_cand.clone()

    u_z = ((Z_MIN + 0.012 - p_meas[:, 2]) / 0.012).clamp(0.0, 1.0)
    s_z = u_z * u_z * (3.0 - 2.0 * u_z)
    dz_soft = torch.where(dp[:, 2] < 0.0, dp[:, 2] * (1.0 - 0.85 * s_z), dp[:, 2])
    p_out[:, 2] = p_meas[:, 2] + dz_soft

    r_m = torch.hypot(p_meas[:, 0], p_meas[:, 1]).clamp(min=1e-6)
    ux, uy = p_meas[:, 0] / r_m, p_meas[:, 1] / r_m
    dr = dp[:, 0] * ux + dp[:, 1] * uy
    dt_x = dp[:, 0] - dr * ux
    dt_y = dp[:, 1] - dr * uy

    r_lo, r_hi = r_bounds_torch(p_out[:, 2])
    u_in = ((r_lo + 0.022 - r_m) / 0.022).clamp(0.0, 1.0)
    s_in = u_in * u_in * (3.0 - 2.0 * u_in)
    u_out = ((r_m - (r_hi - 0.018)) / 0.018).clamp(0.0, 1.0)
    s_out = u_out * u_out * (3.0 - 2.0 * u_out)

    dr_soft = torch.where(dr < 0.0, dr * (1.0 - 0.85 * s_in), dr)
    dr_soft = torch.where(dr_soft > 0.0, dr_soft * (1.0 - 0.85 * s_out), dr_soft)
    dr_soft = dr_soft + 0.006 * (u_in * u_in)

    p_out[:, 0] = p_meas[:, 0] + dr_soft * ux + dt_x
    p_out[:, 1] = p_meas[:, 1] + dr_soft * uy + dt_y
    p_out = clamp_workspace(p_out)

    u_yaw = ((0.155 - r_m) / 0.030).clamp(0.0, 1.0)
    s_yaw = u_yaw * u_yaw * (3.0 - 2.0 * u_yaw)
    yaw_safe = torch.atan2(p_meas[:, 1], p_meas[:, 0])
    dy_safe = (yaw_safe - y_cand + math.pi) % (2.0 * math.pi) - math.pi
    y_out = (y_cand + 0.35 * s_yaw * dy_safe + math.pi) % (2.0 * math.pi) - math.pi
    return p_out, y_out
