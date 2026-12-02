"""Analyse Kinect v2 calibration recordings: noise, invalid pixels, edges, bias, drift, latency, and
whether a 13 mm height step is reliably resolvable at the working distance.

  .venv/bin/python scripts/kinect_analyze.py            # all calibration sessions
  .venv/bin/python scripts/kinect_analyze.py --split heldout --no-fit   # evaluate the fitted model only

Writes reports/kinect/analysis.json and reports/kinect/fitted_sensor_params.yaml (a PROPOSAL; copy the
values into a new config/randomization_vN.yaml with status: measured and the session ids as source).
Geometry is in the depth-camera frame (factory intrinsics), so it needs no camera-to-robot calibration.
Repeatability (frame-to-frame and re-placement spread) is reported separately from absolute accuracy.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage, optimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402
from stacking.recording import DATA, list_sessions  # noqa: E402

OUT = ROOT / "reports" / "kinect"
LEVEL = 13.0  # mm


def backproject(d_mm, intr):
    h, w = d_mm.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = np.where(d_mm > 0, d_mm, np.nan)
    return np.stack([(u - intr["depth_cx"]) / intr["depth_fx"] * z, (v - intr["depth_cy"]) / intr["depth_fy"] * z, z], -1)


def fit_plane_ransac(P, iters=300, thr=3.0, rng=np.random.default_rng(0)):
    P = P[np.isfinite(P).all(1)]
    best, best_in = None, 0
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        d = -n @ s[0]
        inl = np.abs(P @ n + d) < thr
        if inl.sum() > best_in:
            best_in, best = inl.sum(), (n, d)
    n, d = best
    inl = np.abs(P @ n + d) < thr
    c = P[inl].mean(0)
    _, _, vt = np.linalg.svd(P[inl] - c)
    n = vt[2] * np.sign(vt[2] @ n)
    if n[2] > 0:           # normal towards the camera (camera looks along +z)
        n = -n
    return n, -n @ c


def heights(P, plane):
    n, d = plane
    return P @ n + d      # mm above the table plane (towards camera = positive)


def temporal_stats(D):
    """D: (N,H,W) mm. Per-pixel mean/std over frames where the pixel is always valid."""
    valid = (D > 0).all(0)
    mean = np.where(valid, D.mean(0), 0)
    std = np.where(valid, D.std(0), np.nan)
    dev = D - mean[None]
    a, b = dev[:-1][:, valid], dev[1:][:, valid]
    rho = float(np.mean(np.sum(a * b, 0) / np.maximum(np.sqrt(np.sum(a * a, 0) * np.sum(b * b, 0)), 1e-9)))
    return mean, std, valid, rho


def fit_noise(mean, std, valid):
    z = mean[valid] / 1000
    s = std[valid] / 1000
    bins = np.linspace(np.percentile(z, 2), np.percentile(z, 98), 12)
    zc, sc = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (z >= lo) & (z < hi)
        if m.sum() > 200:
            zc.append(z[m].mean())
            sc.append(np.median(s[m]))
    zc, sc = np.array(zc), np.array(sc)
    if len(zc) < 3:
        return {"a_m": float(np.median(s)), "b_per_m": 0.0, "bins": []}
    A = np.stack([np.ones_like(zc), zc ** 2], 1)
    (a, b), *_ = np.linalg.lstsq(A, sc, rcond=None)
    return {"a_m": float(max(a, 0)), "b_per_m": float(max(b, 0)), "bins": [[float(x), float(y)] for x, y in zip(zc, sc)]}


def spatial_corr_sigma(D, mean, valid):
    """Gaussian-filter sigma (px) of per-frame noise from its lag-1 spatial autocorrelation."""
    cs = []
    for f in D[: min(len(D), 30)]:
        r = np.where(valid, f - mean, np.nan)
        a, b = r[:, :-1], r[:, 1:]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() > 1000:
            cs.append(np.corrcoef(a[m], b[m])[0, 1])
    c = float(np.clip(np.mean(cs), 1e-3, 0.999)) if cs else 1e-3
    return float(np.sqrt(-1 / (4 * np.log(c)))) if c > 0.02 else 0.0, c


def invalid_stats(D, mean):
    inv = D <= 0
    frac = float(inv.mean())
    sizes = []
    for f in inv[: min(len(inv), 20)]:
        lab, n = ndimage.label(f)
        if n:
            sizes += list(np.bincount(lab.ravel())[1:])
    persist = float((inv[1:] & inv[:-1]).sum() / max(inv[:-1].sum(), 1))
    gy, gx = np.gradient(np.where(mean > 0, mean, np.nan))
    edge = np.nan_to_num(np.hypot(gx, gy), nan=1e9) > 8.0           # > 8 mm per px: discontinuity
    edge_inv = float(inv[:, edge].mean()) if edge.any() else float("nan")
    # flying pixels: valid edge pixels far from both the local min and max of the mean image
    lo = ndimage.minimum_filter(np.where(mean > 0, mean, 1e9), 3)
    hi = ndimage.maximum_filter(mean, 3)
    jump = hi - lo
    fly = []
    for f in D[: min(len(D), 20)]:
        m = edge & (f > 0) & (jump > 20)
        if m.any():
            x = (f[m] - lo[m]) / jump[m]
            fly.append(np.mean((x > 0.2) & (x < 0.8)))
    return {"invalid_frac": frac, "blob_size_median_px": float(np.median(sizes)) if sizes else 0.0,
            "blob_size_p90_px": float(np.percentile(sizes, 90)) if sizes else 0.0, "persistence": persist,
            "edge_invalid_prob": edge_inv, "flying_pixel_prob": float(np.mean(fly)) if fly else float("nan")}


def load_depth(s, max_frames=None):
    D = s.array("depth_mm")
    return D[:max_frames] if max_frames else D


def analyse_table(s, intr):
    D = load_depth(s)
    mean, std, valid, rho = temporal_stats(D)
    analyse_table.background = np.where((D > 0).mean(0) > 0.5, np.where(D > 0, D, 0).sum(0) / np.maximum((D > 0).sum(0), 1), 0)
    P = backproject(mean, intr)
    h, w = mean.shape
    roi = np.zeros_like(valid)
    roi[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    plane = fit_plane_ransac(P[valid & roi])
    hgt = heights(P, plane)
    res = np.where(valid & roi & (np.abs(hgt) < 10), hgt, np.nan)
    sm = ndimage.gaussian_filter(np.nan_to_num(res), 6) / np.maximum(ndimage.gaussian_filter((~np.isnan(res)).astype(float), 6), 1e-3)
    sigma_px, c1 = spatial_corr_sigma(D, mean, valid & roi)
    out = {"frames": len(D), "temporal_rho": rho, "noise": fit_noise(mean, std, valid & roi),
           "spatial_sigma_px": sigma_px, "spatial_lag1_corr": c1,
           "flatness_residual_std_mm": float(np.nanstd(res)), "bias_field_std_mm": float(np.nanstd(np.where(np.isnan(res), np.nan, sm))),
           "table_distance_mm": float(np.nanmedian(mean[valid & roi])), "plane": [list(map(float, plane[0])), float(plane[1])],
           "invalid": invalid_stats(D, mean)}
    return out, plane


def analyse_steps(s, intr, plane, background):
    """stack_steps / stack2 / stack6 / single_blocks: top-face height per frame. Objects are found by
    background subtraction against the empty-table recording (same mount), so the arm, robot base and
    other furniture are ignored; the largest new blob is the stack/block."""
    D, reps = load_depth(s), s.array("repeat")
    labels = s.array("label")
    rows = []
    for r in np.unique(reps):
        Dr = D[reps == r]
        lab = str(labels[reps == r][0])
        per_frame = []
        for f in Dr:
            P = backproject(f, intr)
            H = heights(P, plane)
            fg = (f > 0) & (background > 0) & (background - f > 5.0) & np.isfinite(H) & (H > 3.0) & (H < 150.0)
            lab_img, n = ndimage.label(ndimage.binary_opening(fg, iterations=1))
            sizes = np.bincount(lab_img.ravel())[1:] if n else np.array([0])
            if sizes.max() < 40:                      # only scattered noise changed: table level
                per_frame.append(0.0)
                continue
            hgt = H[lab_img == (1 + int(np.argmax(sizes)))]
            top = np.percentile(hgt, 95)
            per_frame.append(float(np.median(hgt[np.abs(hgt - top) < 4])))
        per_frame = np.array(per_frame)
        rows.append({"repeat": int(r), "label": lab, "top_mm_mean": float(np.nanmean(per_frame)),
                     "top_mm_frame_std": float(np.nanstd(per_frame)), "n": int(np.isfinite(per_frame).sum())})
    return rows


def step_feasibility(rows):
    """Group by k (label), report accuracy (mean - 13k), repeatability (frame std, re-placement std), d'."""
    by = {}
    for r in rows:
        try:
            k = int(str(r["label"]).strip().split()[0])
        except (ValueError, IndexError):
            continue
        by.setdefault(k, []).append(r)
    res = {}
    for k, rs in sorted(by.items()):
        tops = np.array([r["top_mm_mean"] for r in rs])
        res[k] = {"expected_mm": LEVEL * k, "measured_mm": float(np.nanmean(tops)),
                  "abs_error_mm": float(np.nanmean(tops) - LEVEL * k),
                  "frame_std_mm": float(np.nanmean([r["top_mm_frame_std"] for r in rs])),
                  "replace_std_mm": float(np.nanstd(tops)) if len(tops) > 1 else None}
    if not res:
        return {"verdict": "no labelled stack_steps data"}
    fs = np.nanmean([v["frame_std_mm"] for v in res.values()])
    err = np.nanmax([abs(v["abs_error_mm"]) for v in res.values()])
    dprime = LEVEL / max(fs, 1e-6)
    ok = dprime > 8 and err < LEVEL / 4
    return {"levels": res, "single_frame_dprime": float(dprime), "max_abs_error_mm": float(err),
            "verdict": "FEASIBLE: 13 mm steps resolvable" if ok else
            "NOT FEASIBLE at this mount: try a closer/steeper mount, temporal filtering, or report sensor failure"}


def analyse_warmup(s, intr):
    D = load_depth(s)
    t = s.array("wall_time")
    t = t - t[0]
    h, w = D.shape[1:]
    patch = D[:, h // 2 - 20: h // 2 + 20, w // 2 - 20: w // 2 + 20]
    m = np.array([np.median(p[p > 0]) if (p > 0).any() else np.nan for p in patch])
    f = lambda tt, a, tau, c: a * np.exp(-tt / tau) + c
    try:
        (a, tau, c), _ = optimize.curve_fit(f, t, m, p0=[m[0] - m[-1], 300, m[-1]], maxfev=5000)
    except Exception:  # noqa: BLE001
        a, tau, c = float(m[0] - m[-1]), float("nan"), float(m[-1])
    return {"drift_mm": float(a), "tau_s": float(tau), "final_mm": float(c), "duration_s": float(t[-1])}


def analyse_latency(s):
    """Lag between joint motion (servo readings) and depth change (no extrinsics needed)."""
    D = load_depth(s)
    q = s.array("q6")
    tq = s.array("q6_time")
    tw = s.array("wall_time")
    if np.isnan(q).all():
        return {"note": "no arm log"}
    motion_d = np.array([np.nanmean(np.abs(np.where((a > 0) & (b > 0), a - b, np.nan))) for a, b in zip(D[1:], D[:-1])])
    motion_q = np.linalg.norm(np.diff(q[:, :5], axis=0), axis=1)
    td, tqm = tw[1:], tq[1:]
    grid = np.arange(max(td[0], tqm[0]), min(td[-1], tqm[-1]), 0.005)
    a = np.interp(grid, td, motion_d)
    b = np.interp(grid, tqm, motion_q)
    a, b = (a - a.mean()) / (a.std() + 1e-9), (b - b.mean()) / (b.std() + 1e-9)
    lags = np.arange(-60, 61)
    xc = [np.mean(a[max(0, L):len(a) + min(0, L)] * b[max(0, -L):len(b) - max(0, L)]) for L in lags]
    best = lags[int(np.argmax(xc))] * 0.005
    return {"depth_minus_joint_lag_s": float(best), "xcorr_peak": float(np.max(xc)),
            "note": "positive = depth change appears after the joint reading; host-arrival clocks"}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--no-fit", action="store_true")
    ap.add_argument("--root", default=None, help="session root (default data/kinect; data/kinect_synthetic = pipeline test)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sess = list_sessions(split=args.split, root=Path(args.root) if args.root else DATA)
    if args.root:
        OUT = OUT / Path(args.root).name
        OUT.mkdir(parents=True, exist_ok=True)
    if not sess:
        print(f"No {args.split} sessions in data/kinect/. Record them with scripts/kinect_record.py.")
        return
    report = {"split": args.split, "sessions": [s.meta["session_id"] for s in sess]}
    intr = sess[0].meta["kinect"]["intrinsics"]
    report["driver_config"] = sess[0].meta["kinect"]["config"]
    plane = None
    for s in sess:
        p = s.meta["protocol"]
        print("analysing", s.meta["session_id"])
        if p in ("empty_table", "stationary"):
            report[p], pl = analyse_table(s, intr)
            if p == "empty_table":
                plane, background = pl, analyse_table.background
        elif p == "warmup":
            report[p] = analyse_warmup(s, intr)
        elif p in ("occlusion_moving", "heldout_occlusion"):
            report[p] = analyse_latency(s)
    for s in sess:
        if s.meta["protocol"] in ("stack_steps", "stack2", "stack6", "single_blocks") and plane is not None:
            report[s.meta["protocol"]] = analyse_steps(s, intr, plane, background)
    if "stack_steps" in report:
        report["feasibility_13mm"] = step_feasibility(report["stack_steps"])
    (OUT / f"analysis_{args.split}.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report.get("feasibility_13mm", {}), indent=1, default=float))
    if args.no_fit or args.split != "calibration" or "empty_table" not in report:
        return
    t = report["empty_table"]
    src = ",".join(report["sessions"])
    prop = {"version": "fitted_from_" + report["sessions"][0], "status": "measured (proposal)", "source": src,
            "sensor": {
                "noise_a_m": t["noise"]["a_m"], "noise_b_per_m": t["noise"]["b_per_m"],
                "noise_ar1_rho": t["temporal_rho"], "noise_spatial_sigma_px": t["spatial_sigma_px"],
                "bias_field_amp_m": t["bias_field_std_mm"] / 1000, "invalid_patch_rate": t["invalid"]["invalid_frac"],
                "invalid_patch_persist": t["invalid"]["persistence"],
                "edge_invalid_prob": t["invalid"]["edge_invalid_prob"], "flying_pixel_prob": t["invalid"]["flying_pixel_prob"]}}
    if "warmup" in report:
        prop["sensor"]["bias_drift_tau_s"] = report["warmup"]["tau_s"]
    if "occlusion_moving" in report and "depth_minus_joint_lag_s" in report["occlusion_moving"]:
        prop["timing"] = {"depth_minus_joint_lag_s": report["occlusion_moving"]["depth_minus_joint_lag_s"]}
    (OUT / "fitted_sensor_params.yaml").write_text(yaml.safe_dump(prop, sort_keys=False))
    print("wrote", OUT / "fitted_sensor_params.yaml")


if __name__ == "__main__":
    main()
