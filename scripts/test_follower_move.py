"""Small verified move: wrist_roll +10 deg and back, using the follower driver."""
import sys, time
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/tty.usbmodem5B901033731"
arm = SOFollower(SOFollowerRobotConfig(port=PORT, id="my_follower"))
arm.connect(calibrate=False)
bus = arm.bus
try:
    raw0 = bus.sync_read("Present_Position", normalize=False)["wrist_roll"]
    pos = bus.sync_read("Present_Position")
    bus.sync_write("Goal_Position", pos)
    bus.enable_torque()
    for delta in (10, 0):
        bus.write("Goal_Position", "wrist_roll", pos["wrist_roll"] + delta)
        time.sleep(1.2)
        raw = bus.sync_read("Present_Position", normalize=False)["wrist_roll"]
        cur = bus.sync_read("Present_Current", normalize=False)["wrist_roll"]
        print(f"goal +{delta:>2} deg -> raw {raw} (start {raw0}, moved {raw - raw0} steps = {(raw - raw0) * 360 / 4096:.1f} deg), current {cur}")
finally:
    bus.disable_torque()
    arm.disconnect()
