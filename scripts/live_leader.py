"""Live readout of the SO-101 leader arm's joints (degrees; gripper 0-100). Ctrl-C to quit."""
import sys
import time

from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig

SHORT = {"shoulder_pan.pos": "pan", "shoulder_lift.pos": "lift", "elbow_flex.pos": "elbow",
         "wrist_flex.pos": "wflex", "wrist_roll.pos": "wroll", "gripper.pos": "grip"}
PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/tty.usbmodem5B901033731"

arm = SOLeader(SOLeaderTeleopConfig(port=PORT, id="my_leader"))
arm.connect(calibrate=False)  # uses the saved my_leader calibration
try:
    while True:
        a = arm.get_action()
        line = " | ".join(f"{SHORT.get(k, k)} {v:6.1f}" for k, v in a.items())
        print("\r\x1b[2K" + line, end="", flush=True)
        time.sleep(0.05)
except KeyboardInterrupt:
    print()
finally:
    arm.disconnect()
