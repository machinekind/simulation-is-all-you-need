"""Position move on wrist_roll with Phase bit 4 set vs cleared. Uses raw rustypot-level bus without LeRobot's configure()."""
import time
from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
b = SerialMotorsBus("/dev/tty.usbmodem5B901033731", {"wrist_roll": Motor(5, "sts3215", MotorNormMode.RANGE_M100_100)})
b.connect(handshake=False); j = "wrist_roll"
P0 = b.read("Phase", j, normalize=False)
try:
    for ph in [P0, P0 | 0x10]:
        b.write("Torque_Enable", j, 0); b.write("Phase", j, ph, normalize=False)
        p = b.read("Present_Position", j, normalize=False)
        b.write("Goal_Position", j, p, normalize=False); b.write("Torque_Enable", j, 1); time.sleep(0.1)
        b.write("Goal_Position", j, p + 150, normalize=False); time.sleep(0.7)
        q = b.read("Present_Position", j, normalize=False); c = b.read("Present_Current", j, normalize=False)
        b.write("Goal_Position", j, p, normalize=False); time.sleep(0.7); b.write("Torque_Enable", j, 0)
        print(f"phase={ph}: {p} -> {q} (goal {p+150}) cur={c}")
finally:
    b.write("Torque_Enable", j, 0); print("phase now", b.read("Phase", j, normalize=False)); b._close()
