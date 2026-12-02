"""Where does the Kinect v2 return no depth? Fits the table plane from valid pixels, then measures the
invalid fraction on the table vs. incidence angle and distance (the inputs of the simulator's gap model).
   .venv/bin/python scripts/diag/kinect_gap_analyze.py data/kinect_gaps/scene_now.npz"""
import sys, ast, numpy as np, cv2
r = np.load(sys.argv[1]); D = r["depth_mm"] / 1000.0; RGB = r["registered"]
I = ast.literal_eval(str(r["intr"]))
fx, fy, cx, cy = I["depth_fx"], I["depth_fy"], I["depth_cx"], I["depth_cy"]
H, W = D.shape[1:]
valid_frac = (D > 0).mean(0)                     # per pixel: fraction of frames with depth
d = np.where((D > 0).sum(0) > 0, np.nanmedian(np.where(D > 0, D, np.nan), 0), 0)
u, v = np.meshgrid(np.arange(W), np.arange(H))
ray = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1)
ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
P = np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], -1)
# RANSAC table plane in the lower half (the table is the dominant plane there)
cand = (d > 0.3) & (d < 1.2) & (v > H * 0.4) & (u > W * 0.3) & (u < W * 0.85)
pts = P[cand]; rng = np.random.default_rng(0); best = (0, None)
for _ in range(400):
    s = pts[rng.choice(len(pts), 3, replace=False)]
    n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
    if nn < 1e-9: continue
    n /= nn; off = -n @ s[0]
    if abs(n[1]) < 0.5: continue                   # table: normal mostly along camera -y (looking down at it)
    inl = np.abs(pts @ n + off) < 0.006
    if inl.sum() > best[0]: best = (inl.sum(), (n, off))
n, off = best[1]
if n[1] > 0: n, off = -n, -off                      # normal points up, toward the camera side
# ray-plane intersection for EVERY pixel (where would the table be)
t = -off / (ray @ n)
hit = ray * t[..., None]
inc = np.degrees(np.arccos(np.clip(np.abs(ray @ n), 0, 1)))        # 0 = looking straight at the table
on_plane_valid = (d > 0) & (np.abs(P @ n + off) < 0.01)
# table mask: pixels whose measured point is on the plane OR invalid pixels surrounded by table (closing)
tm = cv2.morphologyEx(on_plane_valid.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)).astype(bool)
tm |= on_plane_valid
tm &= (t > 0)
table_invalid = tm & (valid_frac < 0.5)
print(f"table plane normal {np.round(n, 3)}, camera height above table {abs(off):.3f} m, "
      f"camera tilt {np.degrees(np.arccos(abs(n[2]))):.0f} deg from straight down")
print(f"table pixels {tm.sum()}, invalid {table_invalid.sum()} ({table_invalid.sum() / tm.sum():.0%})")
dist = np.linalg.norm(hit, axis=-1)
print("invalid fraction on the table by incidence angle:")
for a0 in range(0, 90, 5):
    m = tm & (inc >= a0) & (inc < a0 + 5)
    if m.sum() > 200: print(f"  {a0:2d}-{a0 + 5:2d} deg: {table_invalid[m].mean():5.0%}  (n={m.sum()}, dist {np.median(dist[m]):.2f} m)")
print("by distance:")
for d0 in np.arange(0.3, 1.4, 0.1):
    m = tm & (dist >= d0) & (dist < d0 + 0.1)
    if m.sum() > 200: print(f"  {d0:.1f}-{d0 + 0.1:.1f} m: {table_invalid[m].mean():5.0%}  (n={m.sum()}, inc {np.median(inc[m]):.0f} deg)")
# brightness of the surface in RGB (glossy hot spot?) where invalid vs valid
g = cv2.cvtColor(RGB[0], cv2.COLOR_RGB2GRAY).astype(float)
print(f"RGB brightness on table: invalid {np.median(g[table_invalid]):.0f}, valid {np.median(g[tm & ~table_invalid]):.0f}")
# flicker: pixels valid in some frames only
print(f"intermittent pixels on table (valid in 10-90% of frames): {(tm & (valid_frac > 0.1) & (valid_frac < 0.9)).mean() / tm.mean():.0%}")
vis = cv2.applyColorMap(np.clip(inc / 90 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
vis[~tm] //= 4; vis[table_invalid] = (0, 0, 0)
cv2.imwrite(sys.argv[1].replace(".npz", "_gaps.png"), np.hstack([vis, cv2.cvtColor(RGB[0], cv2.COLOR_RGB2BGR)]))
np.savez(sys.argv[1].replace(".npz", "_stats.npz"), inc=inc, dist=dist, tm=tm, invalid=table_invalid, valid_frac=valid_frac)
