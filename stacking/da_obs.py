"""Frozen Depth Anything V2 on the policy's camera inputs: ONE code path for simulation and hardware.

Inputs (batched numpy, from StackingEnv(da=True) or HardwareRobot):
  wrist_rgb      (N, 3, WR, WR) uint8   square wrist image (sim: rendered through the episode's lens; hardware:
                                         centre square of the camera frame, resized to WR)
  kinect_rgb*    (N, 3, R, R)  uint8    RGB of exactly the Kinect crop (sim: rendered with the crop's pinhole;
                                         hardware: colour sampled for every depth pixel via the Kinect registration)
  depth*         (N, 2, S, S)  float32  policy Kinect input [normalised depth, valid mask], with gaps
Outputs (in place): wrist (N, 1, S, S) = normalised Depth Anything inverse depth (wrist.normalize);
  depth*[:, 0] filled where the mask is 0 (the mask channel stays = measured), RGB keys removed.

Kinect hole fill: per image, robust fit of the depth channel as a quadratic in Depth Anything's relative inverse
depth over the valid pixels (covers the unknown scale/shift and the inverse-depth curvature over the crop's depth
range), then the fit's residual is spread from valid pixels into the holes (normalised convolution) so the fill
meets the measured depth at hole borders.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

REPO = {"small": "depth-anything/Depth-Anything-V2-Small-hf"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DAProcessor:
    def __init__(self, device: str | None = None, px: int = 266, model: str = "small", S: int = 96,
                 wrist_px: int | None = None, compile: bool = False, trt: bool = False, coreml: bool = False,
                 wrist_S: int | None = None):
        from transformers import AutoModelForDepthEstimation
        self.dev = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.half = self.dev in ("cuda", "mps")
        try:                                            # fused attention kernels (same math, faster)
            self.net = AutoModelForDepthEstimation.from_pretrained(REPO[model], attn_implementation="sdpa")
        except (TypeError, ValueError):                 # transformers < 4.48 refuses sdpa for Depth Anything...
            self.net = AutoModelForDepthEstimation.from_pretrained(REPO[model])
            try:                                        # ...but its DINOv2 backbone has the fused class: swap it in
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
        if compile and self.dev == "cuda":              # kernel fusion + CUDA graphs; first calls are slow (compiling)
            torch.backends.cudnn.benchmark = True
            # default mode: "max-autotune" spent >5 min autotuning convolutions in the benchmark before training
            self.net = torch.compile(self.net, dynamic=True)
        for p in self.net.parameters():
            p.requires_grad_(False)                     # frozen: the same function in sim and on the robot
        self.px, self.S = px, S
        self.wrist_S = wrist_S or S         # wrist output size (build experiments: finer than the Kinect's S)
        self.wrist_px = wrist_px or px      # wrist: higher resolution (thin white jaws vanish at low resolution)
        self.mean, self.std = MEAN.to(self.dev), STD.to(self.dev)
        # TensorRT (training box only): fp16 engines for the recurring static batch shapes, 1.45x faster than eager
        # on a 3090, mean output difference 0.1 % of scale. A shape gets an engine once seen 3 times (one-off shapes,
        # e.g. the first reset over all envs, stay eager); engines are cached on disk (~3 min build each).
        self.trt = bool(trt and self.dev == "cuda")
        self.engines, self.seen = {}, {}
        # Core ML (Mac): fixed-shape fp16 programs from scripts/diag/da_coreml.py (runs/coreml_cache), ~1.3x faster than
        # eager MPS at the wrist size; mean output difference 0.05 % of scale. Shapes without a program stay eager.
        self.coreml = bool(coreml and self.dev == "mps")
        self.cml = {}

    def _coreml_model(self, shape):
        if shape not in self.cml:
            from pathlib import Path
            p = Path(__file__).resolve().parent.parent / "runs" / "coreml_cache" / f"da_small_{shape[0]}x{shape[2]}.mlpackage"
            m = None
            if p.exists():
                import coremltools as ct
                m = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.ALL)
            self.cml[shape] = m
        return self.cml[shape]

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        if self.coreml:
            m = self._coreml_model(tuple(x.shape))
            if m is not None:
                out = m.predict({"x": x.float().contiguous().cpu().numpy()})["depth"]
                return torch.from_numpy(out).to(self.dev)
        if self.trt:
            key = tuple(x.shape)
            self.seen[key] = self.seen.get(key, 0) + 1
            if key not in self.engines and self.seen[key] == 3:
                self.engines[key] = self._build(key)
            if self.engines.get(key) is not None:
                return self.engines[key](x.contiguous())         # engines take standard (NCHW) strides
        return self.net(pixel_values=x).predicted_depth

    def _build(self, shape):
        import os
        import time
        try:
            import torch_tensorrt
        except ImportError:
            print("DAProcessor: torch_tensorrt not installed, staying eager", flush=True)
            self.trt = False
            return None
        path = os.path.expanduser(f"~/.cache/da_trt/{'x'.join(map(str, shape))}.ep")
        try:
            if os.path.exists(path):
                return torch.export.load(path).module()
            t0 = time.time()
            class Wrap(torch.nn.Module):               # the network must be a registered submodule for export
                def __init__(self, n):
                    super().__init__()
                    self.n = n

                def forward(self, x):
                    return self.n(pixel_values=x).predicted_depth
            ex = torch.zeros(shape, device=self.dev, dtype=torch.half)
            eng = torch_tensorrt.compile(Wrap(self.net).eval(), ir="dynamo", inputs=[ex], enabled_precisions={torch.half},
                                         min_block_size=1, truncate_double=True)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                torch_tensorrt.save(eng, path, inputs=[ex])
            except Exception as e:  # noqa: BLE001
                print("DAProcessor: could not cache TensorRT engine:", repr(e)[:200], flush=True)
            print(f"DAProcessor: TensorRT engine for {shape} built in {time.time() - t0:.0f} s", flush=True)
            return eng
        except Exception as e:  # noqa: BLE001
            print(f"DAProcessor: TensorRT build for {shape} failed, eager for this shape:", repr(e)[:300], flush=True)
            return None

    @torch.no_grad()
    def rel_inv(self, rgb: np.ndarray, chunk: int = 64, px: int | None = None, out: int | None = None) -> torch.Tensor:
        """(N, 3, H, W) uint8 -> (N, S, S) float32 relative inverse depth (larger = nearer), on device."""
        outs = []
        chunk = max(chunk, len(rgb)) if self.dev == "cuda" else chunk     # one fixed-shape batch on CUDA
        for i in range(0, len(rgb), chunk):
            x = torch.as_tensor(rgb[i:i + chunk], device=self.dev).float() / 255.0
            p_ = px or self.px
            x = F.interpolate(x, (p_, p_), mode="bilinear", align_corners=False, antialias=True)
            x = (x - self.mean) / self.std
            if self.half:
                x = x.half()
            x = x.contiguous(memory_format=torch.channels_last)
            d = self._run(x).float()                                       # (n, px, px)
            o_ = out or self.S
            outs.append(F.interpolate(d[:, None], (o_, o_), mode="bilinear", align_corners=False,
                                      antialias=True)[:, 0])
        return torch.cat(outs)

    @staticmethod
    def normalize(x: torch.Tensor) -> torch.Tensor:
        """Batched wrist.normalize: (x - median) / (p90 - p10), clipped to +-5."""
        f = x.flatten(1)
        med = f.median(1).values
        q = torch.quantile(f, torch.tensor([0.1, 0.9], device=x.device), dim=1)
        return ((x - med[:, None, None]) / (q[1] - q[0]).clamp_min(1e-6)[:, None, None]).clamp(-5, 5)

    @staticmethod
    def fill(depth: torch.Tensor, rel: torch.Tensor, min_valid: int = 50) -> torch.Tensor:
        """depth (N, 2, S, S) [value, mask], rel (N, S, S) -> value channel filled where mask == 0."""
        val, m = depth[:, 0], (depth[:, 1] > 0.5).float()
        N = val.shape[0]
        r = rel / rel.flatten(1).std(1).clamp_min(1e-6)[:, None, None]
        r = r - r.flatten(1).mean(1)[:, None, None]
        A = torch.stack([torch.ones_like(r), r, r * r], -1).reshape(N, -1, 3)      # (N, P, 3)
        y = val.reshape(N, -1, 1)
        w = m.reshape(N, -1, 1)
        coef = torch.zeros(N, 3, 1, device=val.device)
        for _ in range(3):                                                         # IRLS (robust to outliers)
            Aw = A * w
            lhs = Aw.transpose(1, 2) @ A + 1e-4 * torch.eye(3, device=val.device)
            coef = torch.linalg.solve(lhs, Aw.transpose(1, 2) @ y)
            res = (A @ coef - y).abs()
            scale = (res * (w > 0)).sum(1, keepdim=True) / (w > 0).sum(1, keepdim=True).clamp_min(1) + 1e-3
            w = m.reshape(N, -1, 1) / torch.maximum(res, scale)
        pred = (A @ coef).reshape(N, *val.shape[1:])
        # residual correction: spread measured-minus-fit from valid pixels into holes (normalised convolution)
        resid = (val - pred) * m
        k = 9
        g = torch.exp(-torch.linspace(-2, 2, 2 * k + 1, device=val.device) ** 2)
        g = (g / g.sum()).view(1, 1, 1, -1)
        def blur(x):
            x = F.conv2d(F.pad(x[:, None], (k, k, 0, 0), mode="replicate"), g)
            return F.conv2d(F.pad(x, (0, 0, k, k), mode="replicate"), g.transpose(2, 3))[:, 0]
        corr = blur(resid) / blur(m).clamp_min(1e-3)
        filled = torch.where(m > 0.5, val, pred + corr * (blur(m) > 0.05).float())
        ok = (m.flatten(1).sum(1) >= min_valid)[:, None, None]                     # too few points: leave as is
        out = depth.clone()
        out[:, 0] = torch.where(ok, filled, val)
        return out

    def __call__(self, obs: dict) -> dict:
        """Batched obs dict (numpy) -> same dict with wrist / filled depth, RGB keys removed."""
        if "wrist_rgb" in obs:
            obs["wrist"] = self.normalize(self.rel_inv(obs.pop("wrist_rgb"), px=self.wrist_px, out=self.wrist_S))[:, None].cpu().numpy().astype(np.float32)
        keys = [k for k in obs if k.startswith("kinect_rgb")]
        if keys:                                        # every Kinect view in ONE batched forward pass
            n = len(obs[keys[0]])
            rel = self.rel_inv(np.concatenate([obs.pop(k) for k in keys]))
            for j, key in enumerate(keys):
                sfx = key[len("kinect_rgb"):]
                d = torch.as_tensor(obs["depth" + sfx], device=self.dev).float()
                blank = d[:, 1].flatten(1).sum(1) == 0                              # Kinect blanked: keep zeros
                out = self.fill(d, rel[j * n:(j + 1) * n])
                out[blank] = 0
                obs["depth" + sfx] = out.cpu().numpy().astype(np.float32)
        return obs

    def single(self, obs: dict) -> dict:
        """Unbatched convenience (hardware loop, evaluation)."""
        b = {k: v[None] for k, v in obs.items()}
        b = self(b)
        return {k: v[0] for k, v in b.items()}
