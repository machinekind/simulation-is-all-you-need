"""Pure-inference recurrent depth-only policy for SO-101 + wrist Orbbec Gemini 305."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

DEPTH_IN_CH = 3
BASE_PROPRIO_DIM = 24
PROPRIO_DIM = 36
ACT_DIM = 6


class DepthOnlyEncoder(nn.Module):
    """4-stage spatial CNN mapping (B, 3, 96, 96) depth observations -> (B, 256) embedding."""

    def __init__(self, in_ch: int = DEPTH_IN_CH, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 * 6 * 6, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(depth).flatten(1))


class DepthPolicy(nn.Module):
    """Inference-only recurrent eye-in-hand depth policy (depth + proprio -> 6-D action)."""

    def __init__(
        self,
        proprio_dim: int = PROPRIO_DIM,
        act_dim: int = ACT_DIM,
        vis_dim: int = 256,
        hid_dim: int = 256,
    ):
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.act_dim = int(act_dim)
        self.hid_dim = int(hid_dim)
        self.vis_enc = DepthOnlyEncoder(in_ch=DEPTH_IN_CH, out_dim=vis_dim)
        self.prop_enc = nn.Sequential(
            nn.LayerNorm(BASE_PROPRIO_DIM),
            nn.Linear(BASE_PROPRIO_DIM, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        self.prop_extra: nn.Sequential | None = None
        if self.proprio_dim > BASE_PROPRIO_DIM:
            extra_dim = self.proprio_dim - BASE_PROPRIO_DIM
            self.prop_extra = nn.Sequential(
                nn.Linear(extra_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 128),
            )
        self.gru = nn.GRU(vis_dim + 128, hid_dim, num_layers=1, batch_first=True)
        self.act_head = nn.Sequential(
            nn.LayerNorm(hid_dim),
            nn.Linear(hid_dim, 128),
            nn.SiLU(),
            nn.Linear(128, act_dim),
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hid_dim, device=device)

    def _encode_proprio(self, proprio: torch.Tensor) -> torch.Tensor:
        out = self.prop_enc(proprio[:, :BASE_PROPRIO_DIM])
        if self.prop_extra is not None:
            out = out + self.prop_extra(proprio[:, BASE_PROPRIO_DIM:])
        return out

    @torch.no_grad()
    def step(
        self,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vis = self.vis_enc(depth)
        prop = self._encode_proprio(proprio)
        tok = torch.cat([vis, prop], dim=-1).unsqueeze(1)
        h_seq, hn = self.gru(tok, h.to(tok.dtype))
        act = torch.tanh(self.act_head(h_seq[:, 0])).float()
        return act, hn.float()


def load_depth_policy(ckpt_path: str | Path, device: torch.device) -> tuple[DepthPolicy, dict]:
    """Load stripped inference-only weights for the pure-depth pick or place policy."""
    ck = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    cfg = ck["config"]
    policy = DepthPolicy(
        proprio_dim=int(cfg.get("proprio_dim", PROPRIO_DIM)),
        act_dim=int(cfg.get("act_dim", ACT_DIM)),
        vis_dim=int(cfg.get("vis_dim", 256)),
        hid_dim=int(cfg.get("hid_dim", 256)),
    ).to(device)
    policy.load_state_dict(ck["state_dict"], strict=True)
    policy.eval()
    return policy, dict(ck.get("runtime", {}))
