"""TensorRT (fp16, static shapes) vs eager fp16 for the Depth Anything V2 Small network.
   python scripts/diag/bench_trt.py"""
import time
import torch
import torch_tensorrt
from transformers import AutoModelForDepthEstimation

import sys
sys.path.insert(0, "/root/soarm101")
from stacking.da_obs import DAProcessor
eager_net = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").cuda().eval().half()
net = DAProcessor("cuda").net                # fp16, channels_last, fused attention swapped in

class Wrap(torch.nn.Module):
    def __init__(self, n):
        super().__init__(); self.n = n
    def forward(self, x):
        return self.n(pixel_values=x).predicted_depth

w = Wrap(net).eval()

def T(f, x, k=20):
    with torch.no_grad():
        for _ in range(3): f(x)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(k): y = f(x)
        torch.cuda.synchronize()
    return (time.time() - t) / k * 1000, y

for (b, px) in ((22, 364), (44, 196)):
    x = torch.randn(b, 3, px, px, device="cuda").half()
    t_old, y_old = T(Wrap(eager_net).eval(), x)
    te, ye = T(w, x)
    print(f"{b}x{px}: unfused attention {t_old:.1f} ms -> fused {te:.1f} ms, max diff {float((ye.float() - y_old.float()).abs().max()):.4f}", flush=True)
    t0 = time.time()
    trt = torch_tensorrt.compile(w, ir="dynamo", inputs=[torch_tensorrt.Input((b, 3, px, px), dtype=torch.half)],
                                 enabled_precisions={torch.half}, min_block_size=1, truncate_double=True)
    tc = time.time() - t0
    tt, yt = T(trt, x)
    d = (yt.float() - ye.float()).abs()
    print(f"{b}x{px}: eager {te:.1f} ms | TensorRT {tt:.1f} ms ({te / tt:.2f}x, build {tc:.0f} s) | "
          f"max diff {float(d.max()):.4f}, mean diff {float(d.mean()):.5f}, output scale {float(ye.float().abs().mean()):.3f}", flush=True)
