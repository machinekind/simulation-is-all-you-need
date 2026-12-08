"""Hero clip of the real 3-block tower (2026-12-03): one scripted_tower.py run recording, time-compressed.

The continued run (RUN_B) placed a 4th block, but the wrist camera cable pulled it off the tower, so it is left out.

Top row: Kinect colour | wrist camera. Bottom row: Kinect depth | wrist depth. The Kinect depth is the raw sensor,
but the run only saved it during self-calibration (10 frames), so after that the last frame is held. The builder never
computes wrist depth (it is colour-only); the wrist depth row is Depth Anything V2 run on the recording afterwards,
for the viewer only (cached in the run folder as wrist_da.npz).

Surveys, retries and self-calibration are fast-forwarded and tagged; grasp -> place -> squeeze plays slower; a tower
counter ticks up after each placement. Segment times are wall-clock seconds from the first video frame, read off the
burned-in clock and the timestamps of the run's saved survey / refine snapshots (data/hw_eval/scripted_tower/<run>/).

  python scripts/media/make_tower_hero.py --profile gif     # docs/media/tower_3blocks_hero.gif (README opener)
  python scripts/media/make_tower_hero.py --profile social  # docs/media/tower_3blocks_hero.mp4 (slower, 1080 wide)
"""
import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data/hw_eval/scripted_tower"
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"

# run id -> (recorded frames per wall-clock second). The recorder aimed at 5 fps but ran a little slower.
RUN_A, RUN_B = "20261203_231423", "20261203_232048"     # blocks 1-3 (10 tries) | block 4 (placed, then the cable pulled it off)
FPW = {RUN_A: 1270 / 259, RUN_B: 659 / 133}

# (run, wall start s, wall end s, kind, label, tower height after the segment)
SEGS = [
    (RUN_A, 0, 67, "cal", "KINECT SELF-CALIBRATION", 0),
    (RUN_A, 67, 80, "survey", "SURVEY", 0),
    (RUN_A, 80, 99, "retry", "MISSED - RETRY", 0),
    (RUN_A, 99, 116, "place", "PICK - PLACE", 1),
    (RUN_A, 116, 120, "retry", "BLOCK LOST - RETRY", 1),
    (RUN_A, 120, 134, "survey", "SURVEY", 1),
    (RUN_A, 134, 158, "retry", "MISSED - RETRY", 1),
    (RUN_A, 158, 173, "survey", "SURVEY", 1),
    (RUN_A, 173, 198, "place", "PICK - PLACE - SQUEEZE", 2),
    (RUN_A, 198, 212, "survey", "SURVEY", 2),
    (RUN_A, 212, 220, "sweep", "FLATTEN SWEEP", 2),
    (RUN_A, 220, 233, "survey", "SURVEY", 2),
    (RUN_A, 233, 259, "place", "PICK - PLACE - SQUEEZE", 3),
]
TOTAL = SEGS[-1][-1]
STYLE = {  # tag colour (RGB)
    "survey": (255, 184, 28), "place": (80, 220, 120), "retry": (170, 170, 170), "cal": (110, 170, 255),
    "sweep": (255, 120, 90),
}
PROFILES = {
    # speeds per kind, output fps, output width, end hold s
    "gif": dict(speed={"cal": 60, "survey": 6, "retry": 40, "sweep": 8, "place": 8}, fps=8, width=560, hold=2.5, colours=128),
    "social": dict(speed={"cal": 30, "survey": 4, "retry": 20, "sweep": 4, "place": 3}, fps=25, width=1080, hold=3.0),
}


def load(run):
    cap = cv2.VideoCapture(str(RUNS / run / "run_h264.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames


RUN_A_START = time.mktime(time.strptime("2026-12-03 23:14:24", "%Y-%m-%d %H:%M:%S"))  # clock on video frame 0


def turbo(v):
    """0..1 nearness -> turbo colour (BGR)."""
    return cv2.applyColorMap((255 * np.clip(v, 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)


def kinect_depth():
    """The 10 raw Kinect depth frames saved during self-calibration (arm sweep + final solve): un-mirrored, cropped to
    robot + table, near = red, far = blue. Black = no return: the ToF holes on the white table are real."""
    out = []
    for name in ("selfcal_poses_231442.npz", "selfcal_231531.npz"):
        for f in np.load(RUNS / RUN_A / name)["depth"]:
            f = f[100:387, ::-1][:, 40:320]
            c = turbo(1 - (f - 0.4) / 0.8)
            c[f <= 0] = 0
            out.append(c)
    return out


def wrist_depth(frames):
    """Depth Anything V2 (small) relative inverse depth of every wrist frame, near = red. Computed once, cached."""
    cache = RUNS / RUN_A / "wrist_da.npz"
    if not cache.exists():
        import torch
        from transformers import AutoModelForDepthEstimation
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        net = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(dev).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        out = []
        with torch.no_grad():
            for i in range(0, len(frames), 32):
                rgb = np.stack([cv2.resize(f[:, 480:960, ::-1], (518, 294), interpolation=cv2.INTER_AREA)
                                for f in frames[i:i + 32]])
                x = (torch.from_numpy(rgb).to(dev).permute(0, 3, 1, 2).float() / 255 - mean) / std
                d = net(pixel_values=x).predicted_depth[:, None]
                d = torch.nn.functional.interpolate(d, (135, 240), mode="bilinear", align_corners=False)[:, 0]
                lo = torch.quantile(d.flatten(1), 0.02, dim=1).view(-1, 1, 1)
                hi = torch.quantile(d.flatten(1), 0.98, dim=1).view(-1, 1, 1)
                out.append((255 * ((d - lo) / (hi - lo + 1e-6)).clamp(0, 1)).byte().cpu().numpy())
                print(f"wrist depth {i + len(rgb)}/{len(frames)}", end="\r")
        np.savez_compressed(cache, d=np.concatenate(out))
    return np.load(cache)["d"]


def snapshots():
    """(wall s from video start, image) of every survey view the run saved, with the blocks it found painted green."""
    snaps = [(p.stat().st_mtime - RUN_A_START, p) for p in (RUNS / RUN_A).glob("*survey*.jpg")]
    return sorted((t, cv2.imread(str(p))) for t, p in snaps)


def row(k, w, H):
    k = cv2.resize(k, (round(240 * H / 246), H), interpolation=cv2.INTER_CUBIC)
    w = cv2.resize(w, (round(480 * H / 270), H), interpolation=cv2.INTER_CUBIC)
    return np.hstack([k, np.full((H, max(2, H // 135), 3), 20, np.uint8), w]), k.shape[1]


def compose(src, H, kdepth, wdepth, right=None):
    """960x270 recorder frame -> 2 rows of height H: Kinect crop (robot + table, no clock, no bystander) | wrist camera
    (or `right`, the wrist detections), then Kinect depth | wrist depth."""
    top, kw = row(src[24:270, 10:250], src[:, 480:960] if right is None else right, H)
    bot, _ = row(kdepth, wdepth, H)
    return np.vstack([top, np.full((max(2, H // 135), top.shape[1], 3), 20, np.uint8), bot]), kw


def pill(d, xy, text, font, fg, bg=(0, 0, 0, 170), pad=None):
    pad = pad or font.size // 3
    x0, y0, x1, y1 = d.textbbox(xy, text, font=font)
    d.rounded_rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), radius=pad, fill=bg)
    d.text(xy, text, font=font, fill=fg)


def overlay(img, kw, seg, speed, height, H, caps):
    """caps = (Kinect colour, wrist colour, Kinect depth, wrist depth) pane captions."""
    _, _, _, kind, label, _ = seg
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    big = ImageFont.truetype(FONT, max(12, H // 12))
    small = ImageFont.truetype(FONT, max(9, H // 22))
    m = H // 28
    tag = f"{label}   {speed}x" if speed > 1 else label          # what is happening + how fast
    pill(d, (kw + m * 2, m * 2), tag, big, STYLE[kind] + (255,))
    pill(d, (m * 2, m * 2), f"TOWER {height}/{TOTAL}", big, (255, 255, 255, 255))
    y2 = img.shape[0] - m * 2 - small.size                         # bottom of the lower row
    y1 = y2 - (img.shape[0] - H)                                   # same spot in the upper row
    for (x, y), c in zip([(m * 2, y1), (kw + m * 2, y1), (m * 2, y2), (kw + m * 2, y2)], caps):
        pill(d, (x, y), c, small, (220, 220, 220, 255))
    return cv2.cvtColor(np.array(Image.alpha_composite(im, layer).convert("RGB")), cv2.COLOR_RGB2BGR)


CAPS = ("Kinect v2 colour", "single RGB wrist camera", "Kinect v2 depth (raw; black = no data)",
        "wrist depth (Depth Anything, viewer only)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=PROFILES, default="gif")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P = PROFILES[a.profile]
    out = Path(a.out) if a.out else ROOT / "docs/media" / ("tower_3blocks_hero" + (".gif" if a.profile == "gif" else ".mp4"))
    H0 = 300                                    # height of one row before the final resize
    vids = {r: load(r) for r in (RUN_A, RUN_B)}
    kdep, wdep, snaps = kinect_depth(), wrist_depth(vids[RUN_A]), snapshots()
    tmp = Path(tempfile.mkdtemp())
    n, height, last = 0, 0, None
    for seg in SEGS:
        run, w0, w1, kind, _, h_after = seg
        speed = P["speed"][kind]
        step = speed * FPW[run] / P["fps"]           # source frames per output frame
        i, i1 = w0 * FPW[run], min(w1 * FPW[run], len(vids[run]) - 1)
        while i < i1:
            w, right, caps = i / FPW[run], None, list(CAPS)
            if kind == "cal":           # raw Kinect depth: step through the saved frames over the calibration
                kd = kdep[min(len(kdep) - 1, int(len(kdep) * (w - w0) / (w1 - w0)))]
            else:
                kd, caps[2] = kdep[-1], "Kinect v2 depth (saved at calibration only)"
            if kind == "survey" and run == RUN_A:   # latest saved survey view within this survey
                seen = [im for t, im in snaps if w0 - 3 <= t <= w]
                if seen:
                    right, caps[1] = seen[-1], "wrist camera: blocks found (green)"
            img, kw = compose(vids[run][int(i)], H0, kd, turbo(wdep[int(i)] / 255), right)
            last = (img, kw, seg, speed, caps)
            cv2.imwrite(str(tmp / f"{n:05d}.png"), overlay(img, kw, seg, speed, height, H0, caps))
            n, i = n + 1, i + step
        height = h_after
    img, kw, seg, _, caps = last
    end = (*seg[:3], "place", f"{TOTAL}-BLOCK TOWER", TOTAL)
    for _ in range(int(P["hold"] * P["fps"])):
        cv2.imwrite(str(tmp / f"{n:05d}.png"), overlay(img, kw, end, 1, TOTAL, H0, caps))
        n += 1
    print(f"{n} frames = {n / P['fps']:.1f} s at {P['fps']} fps")
    seq = ["-framerate", str(P["fps"]), "-i", str(tmp / "%05d.png")]
    scale = f"scale={P['width']}:-2:flags=lanczos"
    if out.suffix == ".gif":
        cmd = [FFMPEG, "-y", "-loglevel", "error", *seq, "-vf",
               f"hqdn3d=4:4:8:8,{scale},split[a][b];[a]palettegen=max_colors=P_COLOURS:stats_mode=diff[p];"
               f"[b][p]paletteuse=dither=none:diff_mode=rectangle".replace("P_COLOURS", str(P["colours"])), str(out)]
    else:
        cmd = [FFMPEG, "-y", "-loglevel", "error", *seq, "-vf", scale, "-c:v", "libx264", "-crf", str(P.get("crf", 20)),
               "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp)
    print(f"{out}  {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
