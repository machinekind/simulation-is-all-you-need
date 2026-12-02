"""Which parts of Depth Anything V2 Small cost the time (backbone / neck / head) at 22x364, fp16."""
import sys, time
import torch
sys.path.insert(0, "/root/soarm101")
from stacking.da_obs import DAProcessor
net = DAProcessor("cuda").net
x = torch.randn(22, 3, 364, 364, device="cuda").half().contiguous(memory_format=torch.channels_last)
tm = {}
def hook(name):
    def pre(m, i): torch.cuda.synchronize(); tm[name + "_t0"] = time.time()
    def post(m, i, o): torch.cuda.synchronize(); tm[name] = tm.get(name, 0) + time.time() - tm[name + "_t0"]
    return pre, post
for name, mod in (("backbone", net.backbone), ("neck", net.neck), ("head", net.head)):
    a, b = hook(name); mod.register_forward_pre_hook(a); mod.register_forward_hook(b)
with torch.no_grad():
    for _ in range(3): net(pixel_values=x)
    tm.clear()
    for _ in range(10): net(pixel_values=x)
print({k: f"{v / 10 * 1000:.1f} ms" for k, v in tm.items() if not k.endswith("_t0")})
print(net.head)
