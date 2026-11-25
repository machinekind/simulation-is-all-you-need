"""wrist_roll in step mode (relative moves); also try position mode after Torque_Enable=128 is NOT used. Restores position mode."""
import time
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
arm = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B901033731", id="my_leader")); arm.connect(calibrate=False)
b = arm.bus; j = "wrist_roll"
try:
    b.disable_torque(j); b.set_operating_mode("step", j); b.enable_torque(j)
    p = b.read("Present_Position", j, normalize=False)
    b.write("Goal_Position", j, 150, normalize=False); time.sleep(0.8)
    print("STEP +150:", p, "->", b.read("Present_Position", j, normalize=False), "cur", b.read("Present_Current", j, normalize=False))
    p = b.read("Present_Position", j, normalize=False)
    b.write("Goal_Position", j, -150, normalize=False); time.sleep(0.8)
    print("STEP -150:", p, "->", b.read("Present_Position", j, normalize=False))
finally:
    b.disable_torque(j); b.set_operating_mode("position", j); arm.disconnect()
