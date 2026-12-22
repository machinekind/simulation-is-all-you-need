"""Scan the SO-101 Feetech STS3215 serial bus for connected servo IDs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking.hw import default_port  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Scan the SO-101 STS3215 serial bus for servos")
    ap.add_argument("--port", default=None, help="USB serial device path (defaults to $SO101_PORT or auto-detect)")
    args = ap.parse_args()
    port = default_port(args.port, strict=True)
    print(f"Scanning {port}...")
    bus = SerialMotorsBus(port, {"m": Motor(1, "sts3215", MotorNormMode.RANGE_M100_100)})
    bus.connect(handshake=False)
    try:
        d = bus._definition("m")
        for b in [1_000_000] + [x for x in d.baudrates if x != 1_000_000]:
            bus.set_baudrate(b)
            try:
                found = bus._scan(d)
            except Exception as e:
                found = f"err {e}"
            print(b, found)
            if found and not isinstance(found, str):
                break
    finally:
        bus._close()


if __name__ == "__main__":
    main()
