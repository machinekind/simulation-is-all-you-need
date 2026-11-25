"""(1) Position move via LeRobot's SO-101 follower driver. (2) Step-mode semantics: two quick +100 commands."""
import time
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
r = SOFollower(SOFollowerRobotConfig(port="/dev/tty.usbmodem5B901033731", id="my_follower")); r.connect(calibrate=False)
b = r.bus; j = "wrist_roll"
try:
    obs = r.get_observation(); a = {k: v for k, v in obs.items() if k.endswith(".pos")}
    a0 = a[f"{j}.pos"]; a[f"{j}.pos"] = a0 + 10
    b.enable_torque(); r.send_action(a); time.sleep(0.8)
    print("FOLLOWER driver +10 deg:", round(a0,1), "->", round(r.get_observation()[f"{j}.pos"],1)); b.disable_torque()

    b.set_operating_mode("step", j); b.enable_torque(j); time.sleep(0.1)
    s0 = b.read("Present_Position", j, normalize=False)
    b.write("Goal_Position", j, 100, normalize=False); time.sleep(0.05)
    mid = b.read("Present_Position", j, normalize=False)
    b.write("Goal_Position", j, 100, normalize=False); time.sleep(0.8)
    s1 = b.read("Present_Position", j, normalize=False)
    print(f"STEP twice +100 (2nd sent at {mid - s0}): {s0} -> {s1}  (relative-to-goal would be +200)")
    b.write("Goal_Position", j, s0 - s1, normalize=False); time.sleep(0.8)
    print("STEP back:", b.read("Present_Position", j, normalize=False))
finally:
    b.disable_torque(); b.set_operating_mode("position", j); r.disconnect()
