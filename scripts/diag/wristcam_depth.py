"""Run monocular depth models on a wrist-cam frame and save a side-by-side figure.
   .venv/bin/python scripts/diag/wristcam_depth.py reports/wristcam/FRAME.png"""
import sys, numpy as np, torch, cv2, time
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]
res = {}
for name, repo, kind in [("Depth Anything V2 Large (relative)", "depth-anything/Depth-Anything-V2-Large-hf", "disp"),
                         ("Depth Pro (metric, m)", "apple/DepthPro-hf", "depth")]:
    proc = AutoImageProcessor.from_pretrained(repo); m = AutoModelForDepthEstimation.from_pretrained(repo).to("mps").eval()
    x = {k: v.to("mps") for k, v in proc(images=img, return_tensors="pt").items()}
    with torch.no_grad():
        m(**x); torch.mps.synchronize(); t = time.time(); o = m(**x); torch.mps.synchronize(); dt = time.time() - t
    p = o.predicted_depth.reshape(1, 1, *o.predicted_depth.shape[-2:]).float()
    res[name] = (torch.nn.functional.interpolate(p, size=(H, W), mode="bicubic")[0, 0].cpu().numpy(), kind, dt)
    print(f"{name}: {dt*1000:.0f} ms/frame, range {res[name][0].min():.3f}..{res[name][0].max():.3f}")
    del m; torch.mps.empty_cache()
np.savez_compressed(sys.argv[1].replace(".png", "_depth.npz"), **{k.split(" (")[0]: v[0] for k, v in res.items()})
fig, ax = plt.subplots(1, 3, figsize=(21, 4.6))
ax[0].imshow(img); ax[0].set_title("wrist cam RGB")
for a, (name, (d, kind, dt)) in zip(ax[1:], res.items()):
    im = a.imshow(d if kind == "depth" else d, cmap="turbo_r" if kind == "depth" else "turbo")
    a.set_title(f"{name}  {dt*1000:.0f} ms"); plt.colorbar(im, ax=a, fraction=0.03)
for a in ax: a.axis("off")
out = sys.argv[1].replace(".png", "_depth.png"); plt.tight_layout(); plt.savefig(out, dpi=80); print(out)
