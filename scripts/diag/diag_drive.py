"""Drive wrist_roll directly in velocity mode, then in open-loop PWM mode; sample position and current."""
import time
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
arm = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B901033731", id="my_leader")); arm.connect(calibrate=False)
b = arm.bus; j = "wrist_roll"
LIVE = ["Present_Position","Present_Speed","Present_Load","Present_Current","Present_Voltage","Status"]
def sample(label, secs=0.5):
    t0 = time.time(); rows = []
    while time.time() - t0 < secs:
        rows.append(tuple(b.read(r, j, normalize=False) for r in LIVE)); time.sleep(0.03)
    print(label, "(pos, speed, load, current, volt, status)"); [print("  ", r) for r in rows[::3]]
try:
    b.disable_torque(j); b.set_operating_mode("velocity", j); b.enable_torque(j)
    b.write("Goal_Velocity", j, 400, normalize=False); sample("VELOCITY +400")
    b.write("Goal_Velocity", j, 0, normalize=False); time.sleep(0.2)
    b.disable_torque(j); b.set_operating_mode("pwm", j); b.enable_torque(j)
    b.write("Goal_Time", j, 600, normalize=False); sample("PWM 60%")
    b.write("Goal_Time", j, 0, normalize=False)
finally:
    b.disable_torque(j); b.set_operating_mode("position", j); b.write("Goal_Velocity", j, 400, normalize=False)
    print("restored: mode", b.read("Operating_Mode", j, normalize=False), "torque", b.read("Torque_Enable", j, normalize=False))
    arm.disconnect()
