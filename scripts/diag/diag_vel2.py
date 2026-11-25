"""Verify velocity-mode motion is physical: absolute position (position mode) before/after a 0.4 s spin."""
import time
from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
names = {"shoulder_pan": 1, "wrist_roll": 5}
b = SerialMotorsBus("/dev/tty.usbmodem5B901033731", {n: Motor(i, "sts3215", MotorNormMode.RANGE_M100_100) for n, i in names.items()}); b.connect(handshake=False)
try:
    for j, v in [("wrist_roll", 400), ("wrist_roll", -400), ("shoulder_pan", 300), ("shoulder_pan", -300)]:
        a0 = b.read("Present_Position", j, normalize=False)
        b.set_operating_mode("velocity", j); b.write("Torque_Enable", j, 1)
        b.write("Goal_Velocity", j, v, normalize=False); time.sleep(0.4)
        cur = b.read("Present_Current", j, normalize=False)
        b.write("Goal_Velocity", j, 0, normalize=False); time.sleep(0.2)
        b.write("Torque_Enable", j, 0); b.set_operating_mode("position", j); time.sleep(0.05)
        a1 = b.read("Present_Position", j, normalize=False)
        print(f"{j:12s} v={v:+d}: absolute {a0} -> {a1} (moved {a1-a0:+d}) current={cur}")
finally:
    for j in names: b.write("Torque_Enable", j, 0); b.set_operating_mode("position", j)
    b._close()
