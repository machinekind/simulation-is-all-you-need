"""Pure Depth-Only (3-channel [depth/0.45, local_relief_5cm, valid_mask], ZERO RGB!) closed-loop Grasp + Gentle-Lift policy.

Deployable actor inputs (100% available on real SO-101 + zip-tied Orbbec Gemini 305, ZERO RGB, ZERO Kinect, ZERO extrinsics):
  - depth   : (3, 96, 96) float32 [metric_depth / 0.45 m, (d_bg75 - d) / 0.05 m relief, valid_mask]
  - proprio : (24,) float32 [q_meas(6), dq_meas(6)*0.2, q_cmd(6), prev_action(6)]

Action space (6-D in [-1, 1]^6 at 10 Hz, gripper-frame Cartesian -> 100% pan & yaw invariant!):
  - a[0], a[1] : horizontal TCP delta in GRIPPER XY frame (+-12 mm/step)
  - a[2]       : vertical TCP delta (+-12 mm/step, 0-deg top-down pitch)
  - a[3]       : tool yaw delta (+-14 deg/step)
  - a[4]       : absolute gripper jaw target ([-0.15, +0.85] rad -> 5.8..65.8 mm)
  - a[5]       : STS3215 gripper Torque_Limit ([0.075, 0.360] N*m)
"""
from __future__ import annotations

import torch
import torch.nn as nn

DEPTH_IN_CH = 3
DEPTH_PROPRIO_DIM = 24
DEPTH_ACT_DIM = 6
DEPTH_PRIV_DIM = 24


class DepthOnlyEncoder(nn.Module):
    """Orthogonal-init 4-stage ReLU spatial CNN preserving exact (u, v) object & jaw locations from pure depth."""

    def __init__(self, in_ch: int = DEPTH_IN_CH, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2),   # 48x48
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),      # 24x24
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),     # 12x12
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, stride=2, padding=1),     # 6x6x64 = 2304 exact spatial grid!
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 * 6 * 6, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=1.41421356)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(depth).flatten(1))


class DepthGraspPolicy(nn.Module):
    """Compact depth-only recurrent eye-in-hand Grasp + Gentle-Lift actor."""

    def __init__(self, proprio_dim: int = DEPTH_PROPRIO_DIM, act_dim: int = DEPTH_ACT_DIM,
                 vis_dim: int = 256, hid_dim: int = 256):
        super().__init__()
        self.hid_dim = hid_dim
        self.vis_enc = DepthOnlyEncoder(in_ch=DEPTH_IN_CH, out_dim=vis_dim)
        self.prop_enc = nn.Sequential(
            nn.LayerNorm(proprio_dim),
            nn.Linear(proprio_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        self.gru = nn.GRU(vis_dim + 128, hid_dim, num_layers=1, batch_first=True)
        self.act_head = nn.Sequential(
            nn.LayerNorm(hid_dim),
            nn.Linear(hid_dim, 128),
            nn.SiLU(),
            nn.Linear(128, act_dim),
        )
        # Healthy exploration std (higher on grip & torque for PPO contact discovery)
        self.log_std = nn.Parameter(torch.tensor([-2.0, -2.0, -2.0, -1.9, -1.35, -1.35]))
        # Sim-only aux head DIRECTLY on vis_enc (prevents proprio shortcut -> forces crisp 3D depth perception!)
        self.aux_head = nn.Sequential(
            nn.Linear(vis_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hid_dim, device=device)

    def forward_seq(self, depth: torch.Tensor, proprio: torch.Tensor,
                    dones: torch.Tensor, h0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = depth.shape[:2]
        vis = self.vis_enc(depth.reshape(B * T, *depth.shape[2:]))
        prop = self.prop_enc(proprio.reshape(B * T, -1))
        tok = torch.cat([vis, prop], dim=-1).reshape(B, T, -1)
        if T == 1 or not dones[:, :-1].any():
            h_seq, _ = self.gru(tok, h0.to(tok.dtype))
        else:
            h = h0.to(tok.dtype).clone()
            hs = []
            for t in range(T):
                if t > 0:
                    h = h * (~dones[:, t - 1]).to(h.dtype).view(1, B, 1)
                out, h = self.gru(tok[:, t:t + 1], h)
                hs.append(out[:, 0])
            h_seq = torch.stack(hs, dim=1)
        mu = torch.tanh(self.act_head(h_seq))
        aux = self.aux_head(vis).reshape(B, T, 6)
        return mu, h_seq, aux

    def step(self, depth: torch.Tensor, proprio: torch.Tensor, h: torch.Tensor,
             deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vis = self.vis_enc(depth)
        prop = self.prop_enc(proprio)
        tok = torch.cat([vis, prop], dim=-1).unsqueeze(1)
        h_seq, hn = self.gru(tok, h.to(tok.dtype))
        h_last = h_seq[:, 0].float()
        mu = torch.tanh(self.act_head(h_seq[:, 0])).float()
        std = self.log_std.exp().clamp(0.03, 0.55).float().unsqueeze(0).expand_as(mu)
        if deterministic:
            act = mu
            logp = torch.zeros(mu.shape[0], device=mu.device, dtype=torch.float32)
        else:
            dist = torch.distributions.Normal(mu, std)
            act = dist.sample().clamp(-1.0, 1.0)
            logp = dist.log_prob(act).sum(dim=-1)
        return act, logp, mu, h_last, hn.float()


class DepthAsymmetricCritic(nn.Module):
    """Asymmetric value network V(priv, proprio, h_actor.detach()) — sim-only for PPO."""

    def __init__(self, priv_dim: int = DEPTH_PRIV_DIM, proprio_dim: int = DEPTH_PROPRIO_DIM, hid_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(priv_dim + proprio_dim + hid_dim),
            nn.Linear(priv_dim + proprio_dim + hid_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, priv: torch.Tensor, proprio: torch.Tensor, h_actor: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([priv, proprio, h_actor.detach()], dim=-1)).squeeze(-1)
