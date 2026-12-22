"""Small verified hardware smoke test: rotate wrist_roll +10 deg and back."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking.hw import default_port  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="SO-101 single-joint wrist_roll smoke test")
    ap.add_argument("port_pos", nargs="?", default=None, help="optional positional USB serial path")
    ap.add_argument("--port", default=None, help="USB serial device path (defaults to $SO101_PORT or auto-detect)")
    args = ap.parse_args()
    port = default_port(args.port or args.port_pos, strict=True)

    arm = SOFollower(SOFollowerRobotConfig(port=port, id="my_follower"))
    arm.connect(calibrate=False)
    bus = arm.bus
    try:
        raw0 = bus.sync_read("Present_Position", normalize=False)["wrist_roll"]
        pos = bus.sync_read("Present_Position")
        bus.sync_write("Goal_Position", pos)
        bus.enable_torque()
        for delta in (10, 0):
            bus.write("Goal_Position", "wrist_roll", pos["wrist_roll"] + delta)
            time.sleep(1.2)
            raw = bus.sync_read("Present_Position", normalize=False)["wrist_roll"]
            cur = bus.sync_read("Present_Current", normalize=False)["wrist_roll"]
            print(
                f"goal +{delta:>2} deg -> raw {raw} "
                f"(start {raw0}, moved {raw - raw0} steps = {(raw - raw0) * 360 / 4096:.1f} deg), current {cur}"
            )
    finally:
        bus.disable_torque()
        arm.disconnect()


if __name__ == "__main__":
    main()
