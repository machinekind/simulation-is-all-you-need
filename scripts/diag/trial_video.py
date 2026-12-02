"""Video of one real trial from its step log (policy steps + scripted release), at real speed.
   .venv/bin/python scripts/diag/trial_video.py [TRIAL_DIR (default: newest pick_replace trial)] [NAME]
Panels: Kinect colour (if logged) | wrist camera | wrist depth (policy input) | Kinect depth crop (raw)."""
import glob
import subprocess
import sys

import cv2
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("data/hw_eval/pilot/pick_replace/*"))[-1]
name = sys.argv[2] if len(sys.argv) > 2 else "real_" + d.rstrip("/").split("/")[-1]
P = [dict(np.load(f, allow_pickle=True)) for f in sorted(glob.glob(d + "/chunk_*.npz"))]
keys = set.intersection(*[set(p) for p in P])
C = {k: np.concatenate([p[k] for p in P]) for k in keys}
H = 270


def lab(img, s, y=18):
    for c, w in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, w)
    return img


full = sorted(glob.glob(d + "/rgb/kinect_*.jpg"))      # full-resolution Kinect colour, one per step
frames = []
for t in range(len(C["q6"])):
    panels = []
    if t < len(full):
        kc = cv2.imread(full[t])
        panels.append(lab(cv2.resize(kc, (480, H), interpolation=cv2.INTER_AREA), "Kinect colour (human view)"))
    elif "kinect_rgb_small" in C:
        panels.append(lab(cv2.resize(cv2.cvtColor(C["kinect_rgb_small"][t], cv2.COLOR_RGB2BGR), (480, H)), "Kinect colour (human view)"))
    w = C["wrist_rgb_small"][t]
    panels.append(lab(cv2.resize(cv2.cvtColor(w, cv2.COLOR_RGB2BGR), (480, H)), "wrist camera (human view)"))
    panels.append(lab(cv2.resize(cv2.applyColorMap(np.clip((C["wrist_obs"][t][0] + 1.5) / 4.5 * 255, 0, 255).astype(np.uint8),
                                                   cv2.COLORMAP_TURBO), (H, H), interpolation=cv2.INTER_NEAREST), "wrist depth (policy)"))
    r = C["depth_roi_m"][t]; ok = r > 0
    lo, hi = (np.percentile(r[ok], 2), np.percentile(r[ok], 98)) if ok.any() else (0.4, 1.2)
    k = cv2.applyColorMap(np.clip((r - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO); k[~ok] = 0
    panels.append(lab(cv2.resize(k, (H, H), interpolation=cv2.INTER_NEAREST), "Kinect depth (raw)"))
    img = np.hstack(panels)
    if t < len(full):                                   # full-quality Kinect view as its own row underneath
        big = cv2.imread(full[t])
        bh = int(img.shape[1] * big.shape[0] / big.shape[1]) // 2 * 2          # even height (yuv420)
        big = cv2.resize(big, (img.shape[1], bh), interpolation=cv2.INTER_AREA)
        img = np.vstack([img, big])
    tcp = C["tcp"][t] * 100
    phase = "SCRIPTED RELEASE" if "phase" in C and C["phase"][t] == 1 else "policy"
    lab(img, f"step {t}  [{phase}]  TCP ({tcp[0]:.1f}, {tcp[1]:.1f}, {tcp[2]:.1f}) cm  grip {C['q6'][t][5]:.2f} rad  "
             f"{'CLOSING' if C['action'][t][4] < 0 else 'opening'}", img.shape[0] - 8)
    frames.append(img)
out = f"reports/videos/{name}.mp4"
hh, ww = frames[0].shape[:2]
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ww}x{hh}",
                      "-r", "3.33", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", out], stdin=subprocess.PIPE)
for f in frames:
    p.stdin.write(f.tobytes())
p.stdin.close(); p.wait()
print(out, len(frames), "steps")
