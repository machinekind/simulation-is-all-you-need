"""Pure-inference depth policy loader for the SO-101 Jenga block-stacking arm."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    def __init__(self, dim: int, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


class DepthEncoder(nn.Module):
    def __init__(self, in_ch: int, size: int, out: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ELU(),
        )
        with torch.no_grad():
            n = self.net(torch.zeros(1, in_ch, size, size)).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, out), nn.ELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(x))


class ResNetSmallEncoder(nn.Module):
    """Truncated ResNet-18 (up to layer2) adapted to depth input channels."""

    def __init__(self, in_ch: int, size: int, out: int = 256):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=None)
        conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.trunk = nn.Sequential(conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
        self.head = nn.Sequential(nn.Conv2d(128, 64, 3, 2, 1), nn.ELU())
        with torch.no_grad():
            n = self.head(self.trunk(torch.zeros(1, in_ch, size, size))).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, out), nn.ELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.head(self.trunk(x)))


def _make_encoder(kind: str, in_ch: int, size: int) -> nn.Module:
    return ResNetSmallEncoder(in_ch, size) if kind == "r18s" else DepthEncoder(in_ch, size)


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class JengaDepthPolicy(nn.Module):
    """Inference-only depth policy mapping (proprio, goal, cam, depth[, wrist, hist]) -> 5-D action."""

    def __init__(
        self,
        proprio_dim: int = 29,
        goal_dim: int = 8,
        cam_dim: int = 17,
        depth_shape: tuple[int, int, int] = (2, 96, 96),
        wrist_shape: tuple[int, int, int] | None = (1, 96, 96),
        hist_dim: int = 0,
        act_dim: int = 5,
        enc: str = "r18s",
        hidden: tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        self.actor_vec_keys = ["proprio", "goal", "cam"]
        self.has_wrist = wrist_shape is not None
        self.has_hist = hist_dim > 0
        norm_dims = {"proprio": proprio_dim, "goal": goal_dim, "cam": cam_dim}
        if self.has_hist:
            norm_dims["hist"] = hist_dim
        self.norms = nn.ModuleDict({k: RunningNorm(d) for k, d in norm_dims.items()})
        c, s, _ = depth_shape
        self.encoder = _make_encoder(enc, c, s)
        a_in = proprio_dim + goal_dim + cam_dim + 256
        if self.has_wrist:
            wc, ws, _ = wrist_shape
            self.wrist_encoder = _make_encoder(enc, wc, ws)
            a_in += 256
        if self.has_hist:
            a_in += hist_dim
        self.actor = _mlp(a_in, hidden, act_dim)

    @torch.no_grad()
    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        feats = [self.norms[k](obs[k]) for k in self.actor_vec_keys]
        feats.append(self.encoder(obs["depth"]))
        if self.has_wrist:
            feats.append(self.wrist_encoder(obs["wrist"]))
        if self.has_hist:
            feats.append(self.norms["hist"](obs["hist"]))
        return self.actor(torch.cat(feats, dim=-1))


def load_jenga_policy(ckpt_path: str | Path, device: str | torch.device = "cpu"):
    """Load stripped inference-only Jenga policy weights and return a callable act(obs_np) -> action(5,)."""
    ck = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    cfg = ck["config"]
    model = JengaDepthPolicy(
        proprio_dim=int(cfg.get("proprio_dim", 29)),
        goal_dim=int(cfg.get("goal_dim", 8)),
        cam_dim=int(cfg.get("cam_dim", 17)),
        depth_shape=tuple(cfg.get("depth_shape", (2, 96, 96))),
        wrist_shape=tuple(cfg["wrist_shape"]) if cfg.get("wrist_shape") else None,
        hist_dim=int(cfg.get("hist_dim", 0)),
        act_dim=int(cfg.get("act_dim", 5)),
        enc=str(cfg.get("enc", "r18s")),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    rt = ck.get("runtime", {})

    def act(obs: dict[str, np.ndarray]) -> np.ndarray:
        with torch.no_grad():
            inp = {k: torch.as_tensor(v, dtype=torch.float32, device=device)[None] for k, v in obs.items() if k in ("proprio", "goal", "cam", "depth", "wrist", "hist")}
            return model(inp)[0].cpu().numpy()

    act.model = model
    act.wrist_size = int(cfg["wrist_shape"][-1]) if cfg.get("wrist_shape") else 0
    act.n_hist = int(rt.get("n_hist", 0))
    act.ctrl_i = float(rt.get("ctrl_i", 0.0))
    act.grip = str(rt.get("grip", "absolute"))
    act.da_px = int(rt.get("da_px", 0))
    act.da_wrist_px = rt.get("da_wrist_px")
    act.wrist_rgb_px = int(rt.get("wrist_rgb_px", 128))
    act.viewpoint_agnostic = bool(rt.get("viewpoint_agnostic", True))
    return act
