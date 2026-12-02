"""Solve the wrist-camera mount correction from views of ONE static block (wrist_handeye_collect.py): find the small
camera-frame rotation + translation that makes the block's top-face centre and yaw agree across all views.
  .venv/bin/python scripts/diag/wrist_handeye_solve.py DIR X_CM Y_CM Z_TOP_CM [--save]"""
import sys, json
from pathlib import Path
import numpy as np, cv2
from scipy.optimize import least_squares
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stacking.obstacles import ArmModel
from stacking.wrist_locate import WristCam, blocks_in_view
d = Path(sys.argv[1]); x0, y0, zt = (float(v) / 100 for v in sys.argv[2:5])
Q = np.load(d / "q6.npy")
ims = [cv2.imread(str(d / f"v{k:02d}.png")) for k in range(len(Q))]
wc = WristCam(ArmModel(), 0.0206)
wc.set_correction(np.zeros(3), np.zeros(3))


def feats(params, verbose=False):
    wc.set_correction(params[:3], params[3:])
    out = []
    for q, im in zip(Q, ims):
        bl, _ = blocks_in_view(wc, q, im, zt, roi=(x0, y0, 0.0, 0.06, 0.04))
        bl = [b for b in bl if b["n"] >= 1500 and 0.05 <= b["L"] <= 0.11]
        if not bl:
            out.append(None); continue
        b = min(bl, key=lambda b: np.linalg.norm(b["xy_top"] - [x0, y0]))
        if np.linalg.norm(b["xy_top"] - [x0, y0]) > 0.03:
            out.append(None); continue
        out.append((b["xy_top"], b["yaw"]))
    return out


def resid(params):
    f = feats(params)
    ok = [v for v in f if v is not None]
    xy = np.array([v[0] for v in ok]); yw = np.array([v[1] for v in ok])
    ref = np.angle(np.mean(np.exp(2j * yw))) / 2
    dyaw = (yw - ref + np.pi / 2) % np.pi - np.pi / 2
    miss = np.full(2 * (len(f) - len(ok)), 0.03)                   # a view that loses the block costs 3 cm
    r = np.concatenate([(xy - xy.mean(0)).ravel(), 0.03 * dyaw, miss, 0.05 * params[:3], 0.5 * params[3:]])
    full = np.zeros(2 * len(Q) + len(Q) + 6)
    full[:len(r)] = r
    return full


p0 = np.zeros(6)
f0 = feats(p0)
ok0 = [v for v in f0 if v is not None]
xy0 = np.array([v[0] for v in ok0])
print(f"{len(ok0)}/{len(Q)} views with the block; nominal spread (std) {xy0.std(0) * 1000} mm, "
      f"mean {xy0.mean(0) * 100} cm, yaw std {np.rad2deg(np.std([v[1] for v in ok0])):.1f} deg")
from scipy.optimize import minimize
scale = np.array([0.03, 0.03, 0.03, 0.006, 0.006, 0.006])          # ~2 deg, 6 mm per unit
res = minimize(lambda u: float(np.sum(resid(u * scale) ** 2)), np.zeros(6), method="Powell",
               options=dict(xtol=0.05, ftol=1e-6, maxfev=400))
class _S: pass
sol = _S(); sol.x = res.x * scale
print(f"cost {np.sum(resid(p0)**2):.5f} -> {res.fun:.5f} in {res.nfev} evaluations")
f1 = feats(sol.x)
ok1 = [v for v in f1 if v is not None]
xy1 = np.array([v[0] for v in ok1])
print(f"solved: rotvec {np.round(np.rad2deg(sol.x[:3]), 2)} deg, t {np.round(sol.x[3:] * 1000, 1)} mm")
print(f"after: {len(ok1)} views, spread (std) {xy1.std(0) * 1000} mm, mean {xy1.mean(0) * 100} cm, "
      f"yaw std {np.rad2deg(np.std([v[1] for v in ok1])):.1f} deg")
for k, (a, b) in enumerate(zip(f0, f1)):
    if a is not None and b is not None:
        print(f"  v{k:02d}: {np.round(a[0]*100,1)} -> {np.round(b[0]*100,1)}")
if "--save" in sys.argv:
    (ROOT / "calibration/wristcam/mount_correction.json").write_text(json.dumps(
        {"rotvec": sol.x[:3].tolist(), "t_m": sol.x[3:].tolist(), "views": len(ok1),
         "spread_mm_before": (xy0.std(0) * 1000).tolist(), "spread_mm_after": (xy1.std(0) * 1000).tolist(),
         "how": "scripts/diag/wrist_handeye_solve.py, static block from 36 wrist poses, 2026-12-01"}, indent=1))
    print("saved calibration/wristcam/mount_correction.json")
