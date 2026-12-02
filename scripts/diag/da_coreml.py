"""Convert the frozen Depth Anything V2 Small to Core ML (fixed batch/size) so the Mac's Neural Engine runs it in
parallel with the GPU, then check it matches the PyTorch (MPS, fp16) output and time it.

  .venv/bin/python scripts/diag/da_coreml.py --shapes 6x196 6x364 12x196 12x364
Writes runs/coreml_cache/da_small_<B>x<px>.mlpackage (used by stacking/da_obs.py when coreml=True).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stacking.da_obs import DAProcessor  # noqa: E402

OUT = Path(__file__).resolve().parent.parent.parent / "runs" / "coreml_cache"


def freeze_pos_encoding(net):
    """DINOv2 resizes its position embeddings with bicubic interpolation (no Core ML op). For a fixed input size the
    result is a constant: compute it once with the original function and return the cached tensor afterwards."""
    from transformers.models.dinov2 import modeling_dinov2 as md
    orig = md.Dinov2Embeddings.interpolate_pos_encoding
    cache = {}

    def cached(self, embeddings, height, width):
        key = (int(height), int(width), int(embeddings.shape[-1]), str(embeddings.device), embeddings.dtype)   # traced shapes are tensors: int() them
        if key not in cache:
            cache[key] = orig(self, embeddings[:1], height, width).detach()
        return cache[key].expand(embeddings.shape[0], -1, -1) if cache[key].shape[0] == 1 else cache[key]
    md.Dinov2Embeddings.interpolate_pos_encoding = cached
    return cache


class Wrap(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return self.n(pixel_values=x).predicted_depth


def main():
    import coremltools as ct
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["6x196", "6x364"])
    ap.add_argument("--units", default="ALL", choices=["ALL", "CPU_AND_NE", "CPU_AND_GPU"])
    args = ap.parse_args()
    dap = DAProcessor(device="mps", px=196, S=96, wrist_px=364)
    ref = dap.net
    cpu = DAProcessor(device="cpu", px=196, S=96, wrist_px=364).net.float().eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for spec in args.shapes:
        B, px = (int(v) for v in spec.split("x"))
        path = OUT / f"da_small_{B}x{px}.mlpackage"
        ex = torch.rand(B, 3, px, px)
        if not path.exists():
            t0 = time.time()
            freeze_pos_encoding(cpu)
            with torch.no_grad():
                Wrap(cpu)(ex)                       # fills the position-encoding cache for this size
            traced = torch.jit.trace(Wrap(cpu).eval(), ex)
            m = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=ex.shape)], outputs=[ct.TensorType(name="depth")],
                           convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                           minimum_deployment_target=ct.target.macOS15)
            m.save(str(path))
            print(f"{spec}: converted in {time.time() - t0:.0f} s", flush=True)
        m = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, args.units))
        x = (torch.rand(B, 3, px, px) - 0.45) / 0.226
        out = m.predict({"x": x.numpy().astype(np.float32)})["depth"]
        with torch.no_grad():
            r = ref(pixel_values=x.to("mps").half().contiguous(memory_format=torch.channels_last)).predicted_depth.float().cpu().numpy()
        rel = np.abs(out - r).mean() / (np.abs(r).mean() + 1e-6)
        for _ in range(2):
            m.predict({"x": x.numpy().astype(np.float32)})
        t = time.time()
        for _ in range(8):
            m.predict({"x": x.numpy().astype(np.float32)})
        tc = (time.time() - t) / 8 * 1000
        xm = x.to("mps").half().contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            for _ in range(2):
                ref(pixel_values=xm).predicted_depth
            torch.mps.synchronize(); t = time.time()
            for _ in range(8):
                ref(pixel_values=xm).predicted_depth
            torch.mps.synchronize()
        tm = (time.time() - t) / 8 * 1000
        print(f"{spec}: Core ML ({args.units}) {tc:.0f} ms vs MPS fp16 {tm:.0f} ms | mean |diff| {rel * 100:.2f} % of scale",
              flush=True)


if __name__ == "__main__":
    main()
