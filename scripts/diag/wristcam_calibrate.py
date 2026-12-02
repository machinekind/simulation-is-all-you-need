"""Wrist-cam lens (intrinsics) calibration from ChArUco frames.
   .venv/bin/python scripts/diag/wristcam_calibrate.py reports/wristcam/intr [--min-corners 12]
Board: calibration/wristcam/charuco_9x6_20mm_A4.pdf (9x6 squares, 20 mm square, 15 mm marker, DICT_5X5_100).
Writes calibration/wristcam/intrinsics.json and an undistortion preview next to the frames."""
import sys, glob, json, os, numpy as np, cv2
folder = sys.argv[1]
MIN = int(sys.argv[sys.argv.index("--min-corners") + 1]) if "--min-corners" in sys.argv else 12
board = cv2.aruco.CharucoBoard((9, 6), 0.020, 0.015, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
det = cv2.aruco.CharucoDetector(board)
obj_all, img_all, used, size = [], [], [], None
for f in sorted(glob.glob(os.path.join(folder, "*.png"))):
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE); size = g.shape[::-1]
    cc, ids, _, _ = det.detectBoard(g)
    if ids is None or len(ids) < MIN: continue
    o, i = board.matchImagePoints(cc, ids)
    obj_all.append(o.astype(np.float32)); img_all.append(i.astype(np.float32)); used.append(f)
print(f"{len(used)} usable frames of {len(glob.glob(os.path.join(folder, '*.png')))}")
if len(used) < 8: sys.exit("need at least 8 frames with the board visible (aim for 20+, varied angles)")
flags = cv2.CALIB_RATIONAL_MODEL if "--rational" in sys.argv else 0   # 5-coef model is plenty for a 72 deg lens
rms, K, dist, rv, tv = cv2.calibrateCamera(obj_all, img_all, size, None, None, flags=flags)
# per-frame error; drop outliers (> 2.5x median) and refit once
errs = [np.sqrt(np.mean(np.sum((cv2.projectPoints(o, r, t, K, dist)[0].reshape(-1, 2) - i.reshape(-1, 2)) ** 2, 1)))
        for o, i, r, t in zip(obj_all, img_all, rv, tv)]
keep = [k for k, e in enumerate(errs) if e < 2.5 * np.median(errs)]
if len(keep) < len(used):
    print(f"dropping {len(used) - len(keep)} outlier frames: {[os.path.basename(used[k]) for k in range(len(used)) if k not in keep]}")
    obj_all = [obj_all[k] for k in keep]; img_all = [img_all[k] for k in keep]; used = [used[k] for k in keep]
    rms, K, dist, rv, tv = cv2.calibrateCamera(obj_all, img_all, size, None, None, flags=flags)
fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
hfov, vfov = [np.degrees(2 * np.arctan(s / (2 * f))) for s, f in ((size[0], fx), (size[1], fy))]
dfov = np.degrees(2 * np.arctan(np.hypot(size[0] / (2 * fx), size[1] / (2 * fy))))
# board distance range seen, as a coverage check
dists = [float(np.linalg.norm(t)) for t in tv]
print(f"RMS reprojection error {rms:.3f} px  (good: < 0.5)")
print(f"fx {fx:.1f} fy {fy:.1f} cx {cx:.1f} cy {cy:.1f}  (image {size[0]}x{size[1]})")
print(f"FOV horizontal {hfov:.1f} deg, vertical {vfov:.1f}, diagonal {dfov:.1f}")
print(f"distortion {np.round(dist.ravel(), 4).tolist()}")
print(f"board distance seen: {min(dists)*100:.0f}-{max(dists)*100:.0f} cm")
os.makedirs("calibration/wristcam", exist_ok=True)
json.dump({"image_size": list(size), "K": K.tolist(), "dist": dist.ravel().tolist(), "rms_px": rms,
           "fov_deg": {"h": hfov, "v": vfov, "d": dfov}, "n_frames": len(used), "model": "rational" if flags else "standard",
           "board": "charuco 9x6 20mm/15mm DICT_5X5_100", "frames": [os.path.basename(u) for u in used]},
          open("calibration/wristcam/intrinsics.json", "w"), indent=1)
img = cv2.imread(used[len(used) // 2]); und = cv2.undistort(img, K, dist)
cv2.imwrite(os.path.join(folder, "_undistort_preview.jpg"), np.hstack([img, und]))
print("saved calibration/wristcam/intrinsics.json")
