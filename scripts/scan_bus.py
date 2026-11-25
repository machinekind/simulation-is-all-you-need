import rustypot
from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
PORT = "/dev/tty.usbmodem5B901033731"
bus = SerialMotorsBus(PORT, {"m": Motor(1, "sts3215", MotorNormMode.RANGE_M100_100)})
bus.connect(handshake=False)
d = bus._definition("m")
print("bauds", d.baudrates)
for b in [1_000_000] + [x for x in d.baudrates if x != 1_000_000]:
    bus.set_baudrate(b)
    try:
        found = bus._scan(d)
    except Exception as e:
        found = f"err {e}"
    print(b, found)
    if found and not isinstance(found, str): break
bus._close()
