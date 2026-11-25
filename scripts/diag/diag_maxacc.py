"""Position move on wrist_roll with different Maximum_Acceleration (reg 85) values; 85 applies after a write to 41."""
import time
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
arm = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B901033731", id="my_leader")); arm.connect(calibrate=False)
b = arm.bus; j = "wrist_roll"
try:
    for maxacc, acc in [(254, 254), (0, 0), (0, 254), (50, 50), (50, 0)]:
        b.write("Maximum_Acceleration", j, maxacc, normalize=False); b.write("Acceleration", j, acc, normalize=False)
        p = b.read("Present_Position", j, normalize=False)
        b.write("Goal_Position", j, p, normalize=False); b.enable_torque(j); time.sleep(0.1)
        b.write("Goal_Position", j, p + 150, normalize=False); time.sleep(0.7)
        q = b.read("Present_Position", j, normalize=False); c = b.read("Present_Current", j, normalize=False)
        b.write("Goal_Position", j, p, normalize=False); time.sleep(0.7); b.disable_torque(j)
        print(f"reg85={maxacc:3d} reg41={acc:3d}: {p} -> {q} (goal {p+150}) cur={c}")
finally:
    b.disable_torque(j); arm.disconnect()
