"""Position mode on wrist_roll: small steps and lower P gain; restore P afterwards."""
import time
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
arm = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B901033731", id="my_leader")); arm.connect(calibrate=False)
b = arm.bus; j = "wrist_roll"
P0 = b.read("P_Coefficient", j, normalize=False)
try:
    for P in [32, 8]:
        b.write("P_Coefficient", j, P, normalize=False)
        for d in [10, 30, 80, -80]:
            p = b.read("Present_Position", j, normalize=False)
            b.write("Goal_Position", j, p, normalize=False); b.enable_torque(j); time.sleep(0.1)
            b.write("Goal_Position", j, p + d, normalize=False)
            rows = []
            for _ in range(12):
                time.sleep(0.04); rows.append((b.read("Present_Position", j, normalize=False) - p, b.read("Present_Current", j, normalize=False), b.read("Present_Load", j, normalize=False)))
            print(f"P={P:2d} d={d:+4d}: moved/cur/load", rows[1], rows[4], rows[-1])
            b.disable_torque(j); time.sleep(0.1)
finally:
    b.disable_torque(j); b.write("P_Coefficient", j, P0, normalize=False); arm.disconnect()
