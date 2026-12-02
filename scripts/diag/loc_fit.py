"""Supervised test: how precisely can the depth crop locate the nearest block relative to the TCP?
  fit.py <data prefix> <arch: flat|kp|noimg> [epochs]"""
import sys, time, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/Users/maciek/Repos/soarm101")
from stacking.ppo import DepthEncoder
prefix, arch = sys.argv[1], sys.argv[2]
EP = int(sys.argv[3]) if len(sys.argv) > 3 else 25
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)
tr, te = np.load(prefix + "_train.npz"), np.load(prefix + "_test.npz")
def vec(d): return np.concatenate([d["proprio"], d["cam"]], 1).astype(np.float32)
mu, sd = vec(tr).mean(0), vec(tr).std(0) + 1e-6
Xd, Xv, Y = torch.from_numpy(tr["depth"]), torch.from_numpy((vec(tr) - mu) / sd), torch.from_numpy(tr["y"] * 100).float()
Td, Tv, TY = torch.from_numpy(te["depth"]), torch.from_numpy((vec(te) - mu) / sd), torch.from_numpy(te["y"] * 100).float()
C, S = Xd.shape[1], Xd.shape[2]

class SpatialSoftmax(nn.Module):
    def forward(self, f):
        B, K, H, W = f.shape
        p = F.softmax(f.flatten(2), -1).view(B, K, H, W)
        ys, xs = torch.linspace(-1, 1, H, device=f.device), torch.linspace(-1, 1, W, device=f.device)
        return torch.cat([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        nv = Xv.shape[1]
        if arch == "flat":
            self.enc, ne = DepthEncoder(C, S), 256
        elif arch == "kp":
            st = [2, 1, 1, 1] if S <= 96 else [2, 2, 1, 1]
            self.enc = nn.Sequential(nn.Conv2d(C, 32, 5, st[0], 2), nn.ELU(), nn.Conv2d(32, 64, 3, st[1], 1), nn.ELU(),
                                     nn.Conv2d(64, 64, 3, st[2], 1), nn.ELU(), nn.Conv2d(64, 32, 3, st[3], 1), SpatialSoftmax())
            ne = 64
        else:
            self.enc, ne = None, 0
        self.head = nn.Sequential(nn.Linear(ne + nv, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 3))
    def forward(self, d, v):
        z = [v] if self.enc is None else [self.enc(d), v]
        return self.head(torch.cat(z, -1))

net = Net().to(dev)
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
B = 128
steps = EP * (len(Y) // B)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
def evaluate():
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(TY), 512):
            out.append(net(Td[i:i+512].float().to(dev), Tv[i:i+512].to(dev)).cpu())
    net.train(); P = torch.cat(out)
    e3 = (P - TY).norm(dim=1).numpy(); exy = (P - TY)[:, :2].norm(dim=1).numpy(); dist = TY.norm(dim=1).numpy()
    near = dist < 5
    return {"med3d_cm": float(np.median(e3)), "mean3d_cm": float(e3.mean()), "p90_3d_cm": float(np.percentile(e3, 90)),
            "medxy_cm": float(np.median(exy)), "med3d_near5cm": float(np.median(e3[near])), "n_near": int(near.sum())}
t0 = time.time()
for ep in range(EP):
    perm = torch.randperm(len(Y))
    for i in range(0, len(perm) - B + 1, B):
        idx = perm[i:i+B]
        loss = F.smooth_l1_loss(net(Xd[idx].float().to(dev), Xv[idx].to(dev)), Y[idx].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep % 5 == 4 or ep == EP - 1:
        print(f"{prefix.split('/')[-1]} {arch} ep {ep+1} train_loss {loss.item():.3f} test {evaluate()} {time.time()-t0:.0f}s", flush=True)
r = evaluate(); r.update(data=prefix.split('/')[-1], arch=arch, label_median_dist_cm=float(np.median(TY.norm(dim=1).numpy())))
open(prefix.rsplit('/', 1)[0] + "/results.jsonl", "a").write(json.dumps(r) + "\n")
print("FINAL", r)
