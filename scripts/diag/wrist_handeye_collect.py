"""Hover over one STATIC block from many wrist yaws / heights / offsets and save (q6, image) pairs for the wrist-camera
mount calibration (scripts/diag/wrist_handeye_solve.py).
  .venv/bin/python scripts/diag/wrist_handeye_collect.py X_CM Y_CM OUT_DIR"""
import sys, time
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from stacking.hw import HardwareRobot, HwLimits, SafetyStop
from stacking.wrist_locate import grab
from hw_eval import home
from scripted_tower import Mover
x, y, out = float(sys.argv[1]) / 100, float(sys.argv[2]) / 100, Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
robot = HardwareRobot(limits=HwLimits(), require_calibration=False, viewpoint_agnostic=True, wrist_size=0, da_px=0,
                      n_hist=0, obstacle_map=True)
robot.ctrl.i_gain = 0.3; robot.ctrl.grip_binary = True
mv = Mover(robot)
recs = []
try:
    home(robot); robot.reset_controller()
    k = 0
    for z in (0.085, 0.10):
        for dxy in ((0, 0), (0.02, 0.0), (0.0, 0.025)):
            for yaw in np.deg2rad(np.arange(-80, 100, 30)):
                p = (x + dxy[0], y + dxy[1], z)
                yr = mv.safe_raw(yaw, [p], margin=0.012)
                if yr is None:
                    continue
                r = mv.go(p, yr, True, 70, tol=0.004)
                mv.hold(True, 8)
                q = robot.q6(); im = grab(n=3)
                cv2.imwrite(str(out / f"v{k:02d}.png"), im)
                recs.append(q)
                print(f"view {k}: TCP target {np.round(np.array(p)*100,1)} yaw {np.rad2deg(yaw):.0f} {r[0]}", flush=True)
                k += 1
    np.save(out / "q6.npy", np.array(recs))
except SafetyStop as e:
    print("[SAFETY STOP]", e)
    np.save(out / "q6.npy", np.array(recs))
finally:
    robot.stopped = False
    try: home(robot)
    except SafetyStop as e: print("home refused", e)
    robot.close(limp=False)
