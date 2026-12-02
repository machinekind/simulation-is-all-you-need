"""Move the TCP to a few hover poses, back-project the wood blobs seen by the wrist camera onto the block-top plane
and print their positions: a correct camera model gives the same block position from every pose."""
import sys, time
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from stacking.hw import HardwareRobot, HwLimits, SafetyStop
from stacking.wrist_locate import WristCam, grab, blocks_in_view
from hw_eval import home
from scripted_tower import Mover
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp")
POSES = [(0.17, 0.04, 0.09), (0.17, 0.08, 0.09), (0.20, 0.04, 0.09), (0.17, 0.04, 0.07), (0.20, 0.08, 0.10)]
robot = HardwareRobot(limits=HwLimits(), require_calibration=False, viewpoint_agnostic=True, wrist_size=0, da_px=0,
                      n_hist=0, obstacle_map=True)
robot.ctrl.i_gain = 0.3; robot.ctrl.grip_binary = True
mv = Mover(robot)
wc = WristCam(robot.obst.arm if robot.obst is not None else None, robot.table_dz)
try:
    home(robot); robot.reset_controller()
    for k, p in enumerate(POSES):
        r = mv.go(p, None, True, 60, tol=0.004)
        mv.hold(True, 8)
        q = robot.q6(); im = grab(n=3)
        bl, m = blocks_in_view(wc, q, im, 0.013)
        tcp = robot.kin.fk(q[:5])[0]
        print(f"pose {k} target {np.round(np.array(p)*100,1)} {r[0]} tcp {np.round(tcp*100,1)}", flush=True)
        for b in bl:
            if not b["border"]:
                print(f"   blob ({b['xy'][0]*100:5.1f}, {b['xy'][1]*100:5.1f}) yaw {np.rad2deg(b['yaw']):4.0f} L {b['L']*100:.1f} W {b['W']*100:.1f} n {b['n']}", flush=True)
        ov = im.copy(); ov[m > 0] = (0, 255, 0)
        cv2.imwrite(str(OUT / f"wc_{k}.png"), cv2.addWeighted(im, 0.6, ov, 0.4, 0))
except SafetyStop as e:
    print("[SAFETY STOP]", e)
finally:
    robot.stopped = False
    try: home(robot)
    except SafetyStop as e: print("home refused", e)
    robot.close(limp=False)
