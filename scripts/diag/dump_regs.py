"""Read every STS3215 register on all 6 servos; print rows where values differ or look unusual."""
import rustypot
from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
names = ["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"]
bus = SerialMotorsBus("/dev/tty.usbmodem5B901033731", {n: Motor(i+1, "sts3215", MotorNormMode.RANGE_M100_100) for i, n in enumerate(names)})
bus.connect(handshake=False)
_, d = rustypot.find_model("sts3215")
seen = set()
for r in sorted(d.registers(), key=lambda r: r.addr):
    if r.addr in seen: continue
    seen.add(r.addr)
    vals = []
    for n in names:
        try: vals.append(bus.read(r.name, n, normalize=False))
        except Exception as e: vals.append("ERR")
    print(f"{r.addr:3d} {r.name:36s} {r.access!s:6s} {vals}")
bus._close()
