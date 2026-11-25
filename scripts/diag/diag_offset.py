"""Position move on wrist_roll with Homing_Offset temporarily 0 (restored after)."""
import time
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
arm = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B901033731", id="my_leader")); arm.connect(calibrate=False)
b = arm.bus; j = "wrist_roll"
H0 = b.read("Homing_Offset", j, normalize=False)
def trial(tag):
    p = b.read("Present_Position", j, normalize=False)
    b.write("Goal_Position", j, p, normalize=False); b.enable_torque(j); time.sleep(0.1)
    b.write("Goal_Position", j, p + 150, normalize=False); time.sleep(0.7)
    q = b.read("Present_Position", j, normalize=False); c = b.read("Present_Current", j, normalize=False)
    b.write("Goal_Position", j, p, normalize=False); time.sleep(0.7); b.disable_torque(j)
    print(f"{tag}: offset={b.read('Homing_Offset', j, normalize=False)} {p} -> {q} (goal {p+150}) cur={c}")
try:
    trial("calibrated offset")
    b.write("Homing_Offset", j, 0, normalize=False); trial("offset 0        ")
finally:
    b.disable_torque(j); b.write("Homing_Offset", j, H0, normalize=False)
    print("restored offset", b.read("Homing_Offset", j, normalize=False)); arm.disconnect()
