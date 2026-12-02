"""RGB-guided hole filling of Kinect v2 depth. Held-out test: hide some VALID Kinect pixels, fill, compare."""
import numpy as np, torch, cv2, json, sys
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
D = sys.argv[1]
r = np.load(f"{D}/scene_cd.npz"); cd = r["color_depth"]; color = r["color"]
v = np.isfinite(cd) & (cd > 0)
gt = np.where(v.sum(0) >= 5, np.nanmedian(np.where(v, cd, np.nan), 0), np.nan) / 1000.0     # m, color frame
x0, x1 = 280, 1830
gt, rgb = gt[:, x0:x1], color[:, x0:x1]
H, W = 504, 728
rgb_s = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
def down(dep, h, w):
    m = np.isfinite(dep).astype(np.float32); z = np.nan_to_num(dep)
    num = cv2.resize(z * m, (w, h), interpolation=cv2.INTER_AREA); den = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    return np.where(den > 0.6, num / np.maximum(den, 1e-6), np.nan)
gt_s = down(gt, H, W)
real_valid = np.isfinite(gt_s)
# held-out mask: smooth random blobs (~20% of valid) + a box over the wooden block (bottom right)
rng = np.random.default_rng(0)
f = cv2.GaussianBlur(rng.normal(size=(H, W)).astype(np.float32), (0, 0), 12)
hold = (f > np.quantile(f, 0.8)) & real_valid
bx = (slice(int(930 / 1080 * H), H), slice(int((1400 - x0) / (x1 - x0) * W), int((1530 - x0) / (x1 - x0) * W)))
block_box = np.zeros((H, W), bool); block_box[bx] = True; block_box &= real_valid
hold |= block_box
known = real_valid & ~hold
dev = "mps"
out = {}
# A) Depth Anything V2 small (relative) + affine fit in inverse depth to the known Kinect pixels (global and local)
proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(dev).eval()
with torch.no_grad():
    pr = m(**{k: v_.to(dev) for k, v_ in proc(images=rgb_s, return_tensors="pt").items()}).predicted_depth
rel = torch.nn.functional.interpolate(pr[None], size=(H, W), mode="bicubic")[0, 0].cpu().numpy()
inv = 1 / gt_s
def fit(mask):
    A = np.c_[rel[mask], np.ones(mask.sum())]; c, *_ = np.linalg.lstsq(A, inv[mask], rcond=None)
    for _ in range(3):                      # robust re-weighting
        res = np.abs(A @ c - inv[mask]); w = 1 / np.maximum(res, np.median(res))
        c, *_ = np.linalg.lstsq(A * w[:, None], inv[mask] * w, rcond=None)
    return c
c = fit(known); out["dav2_global"] = 1 / np.maximum(c[0] * rel + c[1], 1e-3)
# local affine: fit in overlapping windows, blend
loc = np.zeros((H, W)); wsum = np.zeros((H, W)); S_ = 96
for yy in range(0, H, S_ // 2):
    for xx in range(0, W, S_ // 2):
        win = np.zeros((H, W), bool); win[yy:yy + S_, xx:xx + S_] = True
        mk = win & known
        if mk.sum() < 200: continue
        cc = fit(mk); g = np.zeros((H, W)); g[yy:yy + S_, xx:xx + S_] = 1
        g = cv2.GaussianBlur(g, (0, 0), S_ / 4) * win
        loc += g * (1 / np.maximum(cc[0] * rel + cc[1], 1e-3)); wsum += g
out["dav2_local"] = np.where(wsum > 1e-3, loc / np.maximum(wsum, 1e-9), out["dav2_global"])
# B) Prompt Depth Anything: RGB + low-res metric prompt (holes inpainted from neighbours first)
proc2 = AutoImageProcessor.from_pretrained("depth-anything/prompt-depth-anything-vits-hf")
m2 = AutoModelForDepthEstimation.from_pretrained("depth-anything/prompt-depth-anything-vits-hf").to(dev).eval()
pk = np.where(known, gt_s, np.nan); ph, pw = 192, 280
p_lo = down(pk, ph, pw); miss = ~np.isfinite(p_lo)
from scipy import ndimage
_, (iy, ix) = ndimage.distance_transform_edt(miss, return_indices=True)
p_in = np.nan_to_num(p_lo)[iy, ix].astype(np.float32)            # nearest-valid fill of prompt holes (m)
inp = proc2(images=rgb_s, prompt_depth=(p_in * 1000.0).astype(np.float32), return_tensors="pt")
with torch.no_grad():
    pd = m2(**{k: v_.to(dev) for k, v_ in inp.items()}).predicted_depth
out["prompt_da"] = torch.nn.functional.interpolate(pd.reshape(1, 1, *pd.shape[-2:]), size=(H, W), mode="bicubic")[0, 0].cpu().numpy()
out["inpaint_only"] = cv2.resize(p_in, (W, H), interpolation=cv2.INTER_LINEAR)     # baseline: no RGB at all
res = {}
for k, pred in out.items():
    e = np.abs(pred - gt_s) * 1000
    res[k] = {"heldout_median_mm": float(np.median(e[hold])), "heldout_p90_mm": float(np.percentile(e[hold], 90)),
              "block_box_median_mm": float(np.median(e[block_box])), "known_median_mm": float(np.median(e[known]))}
    print(f"{k:13s} held-out median {res[k]['heldout_median_mm']:5.1f} mm  p90 {res[k]['heldout_p90_mm']:5.1f}  block box {res[k]['block_box_median_mm']:5.1f}  on known px {res[k]['known_median_mm']:5.1f}")
np.savez_compressed(f"{D}/fill_out.npz", rgb=rgb_s, gt=gt_s, hold=hold, block_box=block_box, known=known, **out)
