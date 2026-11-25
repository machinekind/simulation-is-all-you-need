from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
PORT = "/dev/tty.usbmodem5B901033731"
names = ["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"]
bus = SerialMotorsBus(PORT, {n: Motor(i+1, "sts3215", MotorNormMode.RANGE_M100_100) for i, n in enumerate(names)})
bus.connect()
for reg in ["Present_Position","Present_Voltage","Present_Temperature","Torque_Enable","Homing_Offset","Min_Position_Limit","Max_Position_Limit"]:
    try: print(reg, bus.sync_read(reg, normalize=False) if "Position" in reg and "Limit" not in reg else {n: bus.read(reg, n, normalize=False) for n in names})
    except Exception as e: print(reg, "ERR", e)
bus.disconnect(disable_torque=False)
