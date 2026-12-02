"""Load versioned YAML configs and sample from the distribution entries in randomization_v1.yaml."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from . import CONFIG


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    p = Path(name) if Path(name).suffix else CONFIG / f"{name}.yaml"
    with open(p) as f:
        return yaml.safe_load(f)


def camera_config() -> dict:
    """Calibrated camera if it exists, else the provisional nominal mount."""
    cal = CONFIG / "camera_calibrated.yaml"
    return load(str(cal)) if cal.exists() else load("camera_nominal")


def sample(spec: dict, rng: np.random.Generator, size=None, scale: float = 1.0):
    """Draw from one config entry. `scale` shrinks the spread around the centre (0 = nominal)."""
    if "value" in spec:
        return spec["value"]
    d = spec["dist"]
    if d == "uniform":
        lo, hi = spec["low"], spec["high"]
        mid = 0.5 * (lo + hi)
        return mid + scale * (rng.uniform(lo, hi, size) - mid) if scale != 1.0 else rng.uniform(lo, hi, size)
    if d == "normal":
        return rng.normal(spec["mean"], spec["std"] * scale, size)
    if d == "loguniform":
        return np.exp(rng.uniform(np.log(spec["low"]), np.log(spec["high"]), size))
    if d == "categorical":
        return rng.choice(spec["values"], size=size, p=spec.get("probs"))
    raise ValueError(f"unknown dist {d}")


def nominal(spec: dict):
    """The no-randomization value of an entry (centre of the range, mean, or first category)."""
    if "value" in spec:
        return spec["value"]
    d = spec["dist"]
    if d in ("uniform", "loguniform"):
        return 0.5 * (spec["low"] + spec["high"])
    if d == "normal":
        return spec["mean"]
    if d == "categorical":
        return spec["values"][0]
    raise ValueError(d)
