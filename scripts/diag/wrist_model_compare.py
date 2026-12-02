"""Which monocular depth model sees the gripper jaws? Runs the cached models on one wrist frame.
   .venv/bin/python scripts/diag/wrist_model_compare.py reports/wristcam/model_cmp_frame.jpg"""
import sys, numpy as np, cv2, torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]; sq = img[:, (w - h) // 2:(w - h) // 2 + h]
small = cv2.resize(sq, (128, 128), interpolation=cv2.INTER_AREA)
dev = "mps"
T = 220
def turbo(x):
    x = (x - np.percentile(x, 1)) / (np.percentile(x, 99) - np.percentile(x, 1) + 1e-6)
    return cv2.resize(cv2.applyColorMap(np.clip(x * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO), (T, T))
def lab(im, t):
    for c, wd in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(im, t, (5, 15), 0, 0.42, c, wd)
    return im
tiles = [lab(cv2.resize(cv2.cvtColor(sq, cv2.COLOR_RGB2BGR), (T, T)), "wrist RGB (360 px square)")]
def run(repo, src, px, kind, name):
    proc = AutoImageProcessor.from_pretrained(repo)
    m = AutoModelForDepthEstimation.from_pretrained(repo).to(dev).eval()
    kw = {"size": {"height": px, "width": px}, "do_resize": True} if px else {}
    try:
        x = proc(images=src, return_tensors="pt", **kw)
    except TypeError:
        x = proc(images=src, return_tensors="pt")
    with torch.no_grad():
        out = m(**{k: v.to(dev) for k, v in x.items()}).predicted_depth
    d = out[0].float().cpu().numpy() if out.ndim == 3 else out.float().cpu().numpy()
    d = cv2.resize(d, (T, T))
    inv = d if kind == "disp" else 1.0 / np.maximum(d, 1e-3)          # show everything as inverse depth (near = hot)
    tiles.append(lab(turbo(inv), name))
    del m
run("depth-anything/Depth-Anything-V2-Small-hf", small, 196, "disp", "DA2 Small, 128->196 (policy)")
run("depth-anything/Depth-Anything-V2-Small-hf", sq, 518, "disp", "DA2 Small, 360->518")
run("depth-anything/Depth-Anything-V2-Large-hf", small, 196, "disp", "DA2 Large, 128->196")
run("depth-anything/Depth-Anything-V2-Large-hf", sq, 518, "disp", "DA2 Large, 360->518")
run("apple/DepthPro-hf", sq, None, "depth", "Depth Pro (metric)")
cv2.imwrite("reports/wrist_model_compare.png", np.hstack(tiles)); print("saved")
