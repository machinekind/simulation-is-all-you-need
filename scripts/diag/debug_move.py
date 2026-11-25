import time
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
arm = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B901033731", id="my_leader")); arm.connect(calibrate=False)
b = arm.bus; j = "wrist_roll"
regs = ["Torque_Enable","Operating_Mode","Max_Torque_Limit","Torque_Limit","Goal_Speed","Goal_Velocity","Goal_Time","Acceleration","Goal_Position","Present_Position","Status","Protection_Current","Lock"]
def dump(tag): print(tag, {r: b.read(r, j, normalize=False) for r in regs})
dump("start")
p = b.read("Present_Position", j, normalize=False)
b.write("Goal_Position", j, p, normalize=False); b.write("Torque_Enable", j, 1)
dump("torque on")
b.write("Goal_Position", j, p + 120, normalize=False); time.sleep(1.5)
dump("after +120 steps")
b.write("Goal_Position", j, p, normalize=False); time.sleep(1.5)
dump("back"); b.write("Torque_Enable", j, 0); arm.disconnect()
