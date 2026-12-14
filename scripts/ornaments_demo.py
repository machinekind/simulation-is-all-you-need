"""End-to-end simulation demo: SO-101 + Orbbec Gemini 305 high-scan picking of Christmas ornaments into a box.

Usage:
  .venv/bin/python scripts/ornaments_demo.py                     # default 6 ornaments + MP4 video
  .venv/bin/python scripts/ornaments_demo.py --all-ornaments     # all 8 festive ornament types
  .venv/bin/python scripts/ornaments_demo.py --general           # mixed ornaments + unseen random shapes
  .venv/bin/python scripts/ornaments_demo.py --ziptie-offset     # simulate uncalibrated trytytka mount offset!
"""
import argparse
import sys
from pathlib import Path
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from picking.scene import build_picking_scene
from picking.orbbec import SimOrbbec305
from picking.controller import OrnamentPickPlaceController, VideoRecorder


def main():
    ap = argparse.ArgumentParser(description="SO-101 + Orbbec Gemini 305 arbitrary-object pick-and-box-place demo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all-ornaments", action="store_true", help="Spawn all 8 festive ornament types")
    ap.add_argument("--pierniki", action="store_true",
                    help="Spawn brittle gingerbread cookies (pierniki) + ornaments")
    ap.add_argument("--general", action="store_true", help="Mix ornaments + unseen random procedural shapes")
    ap.add_argument("--firm-grip", action="store_true",
                    help="Disable gentle force-limited gripping (demonstrates brittle pierniki cracking!)")
    ap.add_argument("--ziptie-offset", action="store_true",
                    help="Simulate uncalibrated zip-tie (trytytka) mount error (8 mm, 2.5 deg)")
    ap.add_argument("--video", type=str, default=str(ROOT / "reports/ornaments_pick_demo.mp4"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--max-attempts", type=int, default=14)
    args = ap.parse_args()

    if args.pierniki:
        kinds = ["piernik_heart", "piernik_man", "piernik_katarzynka", "bauble_red", "star", "tree", "candy_cane"]
    elif args.all_ornaments:
        kinds = ["bauble_red", "star", "tree", "gift", "bell", "candy_cane", "pinecone", "snowman"]
    elif args.general:
        kinds = ["bauble_gold", "star", "candy_cane", "random_l", "random_cyl", "random_box"]
    else:
        kinds = ["bauble_red", "star", "tree", "gift", "candy_cane", "snowman"]

    m, ids = build_picking_scene(kinds=kinds, seed=args.seed)
    d = mujoco.MjData(m)

    off_t = np.array([0.005, -0.004, 0.004]) if args.ziptie_offset else None
    off_rv = np.deg2rad([1.5, -1.5, 1.0]) if args.ziptie_offset else None
    orb = SimOrbbec305(m, d, width=320, height=240,
                       believed_offset_t=off_t, believed_offset_rotvec=off_rv, seed=args.seed)

    rec = None
    if not args.no_video:
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        rec = VideoRecorder(m, d, orb, out_path=args.video, fps=20)

    ctrl = OrnamentPickPlaceController(m, d, ids, orb, recorder=rec, gentle=not args.firm_grip, verbose=True)
    res = ctrl.clear_table_into_box(max_attempts=args.max_attempts)

    if rec is not None:
        rec.close()
    orb.close()

    print("\n" + "=" * 68)
    print(f"RESULT (seed={args.seed}, gentle={not args.firm_grip}, ziptie={args.ziptie_offset}): "
          f"{res.n_in_box}/{res.n_total} INTACT in box | broken={len(res.broken_names)} | "
          f"REWARD={res.total_reward:+.1f} ({len(res.attempts)} attempts, {res.sim_time_s:.1f}s)")
    print(f"  IN BOX (intact): {res.in_box_names}")
    if res.broken_names:
        print(f"  BROKEN         : {res.broken_names}")
    if res.missed_names:
        print(f"  MISSED         : {res.missed_names}")
    if res.fragile_stats:
        print("  FRAGILE FORCES :")
        for fs in res.fragile_stats:
            tag = f"BROKEN ({fs['reason']})" if fs["broken"] else "INTACT"
            print(f"    {fs['name']:24s} max_squeeze={fs['max_squeeze_n']:4.2f}N  "
                  f"max_impact={fs['max_impact_n']:4.2f}N  -> {tag}")
    if not args.no_video:
        print(f"  VIDEO          : {args.video}")
    print("=" * 68)


if __name__ == "__main__":
    main()
