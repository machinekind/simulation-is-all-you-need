"""Verify step-mode moves are physical: absolute position before/after a +300 step (read in position mode)."""
import time
from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
b = SerialMotorsBus("/dev/tty.usbmodem5B901033731", {"wrist_roll": Motor(5, "sts3215", MotorNormMode.RANGE_M100_100)}); b.connect(handshake=False); j = "wrist_roll"
try:
    a0 = b.read("Present_Position", j, normalize=False)
    b.set_operating_mode("step", j); b.write("Torque_Enable", j, 1); time.sleep(0.1)
    b.write("Goal_Position", j, 300, normalize=False)
    tr = []
    for _ in range(8): time.sleep(0.05); tr.append((b.read("Present_Position", j, normalize=False), b.read("Present_Current", j, normalize=False)))
    print("step trace (pos, current):", tr)
    b.write("Torque_Enable", j, 0); b.set_operating_mode("position", j); time.sleep(0.1)
    a1 = b.read("Present_Position", j, normalize=False)
    print(f"absolute before {a0} after {a1}  (moved {a1 - a0}, expected ~300)")
    b.set_operating_mode("step", j); b.write("Torque_Enable", j, 1); time.sleep(0.1)
    b.write("Goal_Position", j, -300, normalize=False); time.sleep(0.8)
    b.write("Torque_Enable", j, 0); b.set_operating_mode("position", j); time.sleep(0.1)
    print("absolute after return", b.read("Present_Position", j, normalize=False))
finally:
    b.write("Torque_Enable", j, 0); b.set_operating_mode("position", j); b._close()
