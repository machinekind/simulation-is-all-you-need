"""Frozen Depth Anything V2 inference processor for hardware depth hole-filling and wrist depth."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

REPO = {"small": "depth-anything/Depth-Anything-V2-Small-hf"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DAProcessor:
    """Runs Depth Anything V2 Small to produce wrist inverse depth and fill Kinect depth holes."""

    def __init__(
        self,
        device: str | None = None,
        px: int = 196,
        model: str = "small",
        S: int = 96,
        wrist_px: int | None = None,
        wrist_S: int | None = None,
    ):
        from transformers import AutoModelForDepthEstimation
        self.dev = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.half = self.dev in ("cuda", "mps")
        try:
            self.net = AutoModelForDepthEstimation.from_pretrained(REPO[model], attn_implementation="sdpa")
        except (TypeError, ValueError):
            self.net = AutoModelForDepthEstimation.from_pretrained(REPO[model])
            try:
                from transformers.models.dinov2 import modeling_dinov2 as md
                for m_ in self.net.modules():
                    if type(m_) is md.Dinov2SelfAttention:
                        m_.__class__ = md.Dinov2SdpaSelfAttention
            except (ImportError, AttributeError):
                pass
        self.net = self.net.to(self.dev).eval()
        if self.half:
            self.net = self.net.half()
        self.net = self.net.to(memory_format=torch.channels_last)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.px, self.S = px, S
        self.wrist_S = wrist_S or S
        self.wrist_px = wrist_px or px
        self.mean, self.std = MEAN.to(self.dev), STD.to(self.dev)

    @torch.no_grad()
    def rel_inv(self, rgb: np.ndarray, chunk: int = 64, px: int | None = None, out: int | None = None) -> torch.Tensor:
        """(N, 3, H, W) uint8 -> (N, S, S) float32 relative inverse depth (larger = nearer)."""
        outs = []
        for i in range(0, len(rgb), chunk):
            x = torch.as_tensor(rgb[i:i + chunk], device=self.dev).float() / 255.0
            p_ = px or self.px
            x = F.interpolate(x, (p_, p_), mode="bilinear", align_corners=False, antialias=True)
            x = (x - self.mean) / self.std
            if self.half:
                x = x.half()
            x = x.contiguous(memory_format=torch.channels_last)
            d = self.net(pixel_values=x).predicted_depth.float()
            o_ = out or self.S
            outs.append(F.interpolate(d[:, None], (o_, o_), mode="bilinear", align_corners=False,
                                      antialias=True)[:, 0])
        return torch.cat(outs)

    @staticmethod
    def normalize(x: torch.Tensor) -> torch.Tensor:
        """(x - median) / (p90 - p10), clipped to +-5."""
        f = x.flatten(1)
        med = f.median(1).values
        q = torch.quantile(f, torch.tensor([0.1, 0.9], device=x.device), dim=1)
        return ((x - med[:, None, None]) / (q[1] - q[0]).clamp_min(1e-6)[:, None, None]).clamp(-5, 5)

    @staticmethod
    def fill(depth: torch.Tensor, rel: torch.Tensor, min_valid: int = 50) -> torch.Tensor:
        """Fill missing depth pixels (mask == 0) using a robust quadratic fit to monocular relative depth."""
        val, m = depth[:, 0], (depth[:, 1] > 0.5).float()
        N = val.shape[0]
        r = rel / rel.flatten(1).std(1).clamp_min(1e-6)[:, None, None]
        r = r - r.flatten(1).mean(1)[:, None, None]
        A = torch.stack([torch.ones_like(r), r, r * r], -1).reshape(N, -1, 3)
        y = val.reshape(N, -1, 1)
        w = m.reshape(N, -1, 1)
        coef = torch.zeros(N, 3, 1, device=val.device)
        for _ in range(3):
            Aw = A * w
            lhs = Aw.transpose(1, 2) @ A + 1e-4 * torch.eye(3, device=val.device)
            coef = torch.linalg.solve(lhs, Aw.transpose(1, 2) @ y)
            res = (A @ coef - y).abs()
            scale = (res * (w > 0)).sum(1, keepdim=True) / (w > 0).sum(1, keepdim=True).clamp_min(1) + 1e-3
            w = m.reshape(N, -1, 1) / torch.maximum(res, scale)
        pred = (A @ coef).reshape(N, *val.shape[1:])
        resid = (val - pred) * m
        k = 9
        g = torch.exp(-torch.linspace(-2, 2, 2 * k + 1, device=val.device) ** 2)
        g = (g / g.sum()).view(1, 1, 1, -1)

        def blur(x):
            x = F.conv2d(F.pad(x[:, None], (k, k, 0, 0), mode="replicate"), g)
            return F.conv2d(F.pad(x, (0, 0, k, k), mode="replicate"), g.transpose(2, 3))[:, 0]

        corr = blur(resid) / blur(m).clamp_min(1e-3)
        filled = torch.where(m > 0.5, val, pred + corr * (blur(m) > 0.05).float())
        ok = (m.flatten(1).sum(1) >= min_valid)[:, None, None]
        out = depth.clone()
        out[:, 0] = torch.where(ok, filled, val)
        return out

    def __call__(self, obs: dict) -> dict:
        if "wrist_rgb" in obs:
            obs["wrist"] = self.normalize(
                self.rel_inv(obs.pop("wrist_rgb"), px=self.wrist_px, out=self.wrist_S)
            )[:, None].cpu().numpy().astype(np.float32)
        keys = [k for k in obs if k.startswith("kinect_rgb")]
        if keys:
            n = len(obs[keys[0]])
            rel = self.rel_inv(np.concatenate([obs.pop(k) for k in keys]))
            for j, key in enumerate(keys):
                sfx = key[len("kinect_rgb"):]
                d = torch.as_tensor(obs["depth" + sfx], device=self.dev).float()
                blank = d[:, 1].flatten(1).sum(1) == 0
                out = self.fill(d, rel[j * n:(j + 1) * n])
                out[blank] = 0
                obs["depth" + sfx] = out.cpu().numpy().astype(np.float32)
        return obs

    def single(self, obs: dict) -> dict:
        b = {k: v[None] for k, v in obs.items()}
        b = self(b)
        return {k: v[0] for k, v in b.items()}
