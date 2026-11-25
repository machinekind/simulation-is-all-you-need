import time
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
arm = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B901033731", id="my_leader")); arm.connect(calibrate=False)
b = arm.bus
for j, d in [("wrist_roll", 200), ("gripper", 150)]:
    p = b.read("Present_Position", j, normalize=False)
    b.write("Goal_Position", j, p, normalize=False); b.write("Torque_Enable", j, 1)
    b.write("Goal_Position", j, p + d, normalize=False)
    for _ in range(6):
        time.sleep(0.2)
        print(j, {r: b.read(r, j, normalize=False) for r in ["Present_Position","Present_Current","Present_Load","Present_Voltage","Moving","Status"]})
    b.write("Goal_Position", j, p, normalize=False); time.sleep(1); b.write("Torque_Enable", j, 0)
arm.disconnect()
