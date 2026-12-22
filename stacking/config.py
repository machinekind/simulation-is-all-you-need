"""YAML configuration loader for hardware calibration and runtime parameters."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from . import CONFIG


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    p = Path(name) if Path(name).suffix else CONFIG / f"{name}.yaml"
    with open(p) as f:
        return yaml.safe_load(f)


def camera_config() -> dict:
    """Calibrated Kinect camera config if present, else the nominal mount."""
    cal = CONFIG / "camera_calibrated.yaml"
    return load(str(cal)) if cal.exists() else load("camera_nominal")
