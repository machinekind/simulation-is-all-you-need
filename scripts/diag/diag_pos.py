"""Position-mode moves on wrist_roll with different speed/accel settings."""
import time
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
arm = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B901033731", id="my_leader")); arm.connect(calibrate=False)
b = arm.bus; j = "wrist_roll"
print("limits", b.read("Min_Position_Limit", j, normalize=False), b.read("Max_Position_Limit", j, normalize=False),
      "mode", b.read("Operating_Mode", j, normalize=False), "homing", b.read("Homing_Offset", j, normalize=False))
try:
    for speed, acc in [(0, 0), (0, 254), (400, 0), (1000, 50)]:
        b.write("Goal_Velocity", j, speed, normalize=False); b.write("Acceleration", j, acc, normalize=False)
        p = b.read("Present_Position", j, normalize=False)
        b.write("Goal_Position", j, p, normalize=False); b.enable_torque(j); time.sleep(0.1)
        b.write("Goal_Position", j, p + 200, normalize=False); time.sleep(0.6)
        q = b.read("Present_Position", j, normalize=False)
        print(f"speed={speed:4d} acc={acc:3d}: {p} -> {q}  (goal {p+200})  cur={b.read('Present_Current', j, normalize=False)} load={b.read('Present_Load', j, normalize=False)}")
        b.write("Goal_Position", j, p, normalize=False); time.sleep(0.6); b.disable_torque(j)
finally:
    b.disable_torque(j); b.write("Goal_Velocity", j, 400, normalize=False); arm.disconnect()
