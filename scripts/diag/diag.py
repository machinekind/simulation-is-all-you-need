"""Servo diagnostics: config/protection registers, then a fast-sampled commanded move per motor."""
import time
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
arm = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B901033731", id="my_leader")); arm.connect(calibrate=False)
b = arm.bus
CFG = ["Firmware_Major_Version","Firmware_Minor_Version","Phase","Unloading_Condition","LED_Alarm_Condition","P_Coefficient","D_Coefficient","I_Coefficient",
       "Minimum_Startup_Force","CW_Dead_Zone","CCW_Dead_Zone","Protection_Current","Protective_Torque","Protection_Time","Overload_Torque","Max_Torque_Limit",
       "Max_Voltage_Limit","Min_Voltage_Limit","Max_Temperature_Limit"]
for j in b.motors:
    print(j, {r: b.read(r, j, normalize=False) for r in CFG})
LIVE = ["Present_Position","Present_Speed","Present_Load","Present_Current","Present_Voltage","Status","Moving"]
for j, d in [("shoulder_pan", 150), ("wrist_flex", 150), ("gripper", 150)]:
    p = b.read("Present_Position", j, normalize=False)
    b.write("Goal_Position", j, p, normalize=False); b.write("Torque_Enable", j, 1); time.sleep(0.1)
    b.write("Goal_Position", j, p + d, normalize=False)
    t0 = time.time(); rows = []
    while time.time() - t0 < 0.6:
        rows.append(tuple(b.read(r, j, normalize=False) for r in LIVE)); time.sleep(0.02)
    print(f"\n{j} start={p} goal={p+d}  ({', '.join(LIVE)})")
    for r in rows[:6] + rows[-2:]: print("  ", r)
    b.write("Goal_Position", j, p, normalize=False); time.sleep(0.3); b.write("Torque_Enable", j, 0)
arm.disconnect()
