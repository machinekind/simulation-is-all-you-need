"""Pipeline test for scripts/kinect_analyze.py: write SYNTHETIC sessions (simulated Kinect with KNOWN sensor
parameters) in the real session format, under data/kinect_synthetic/ (never mixed with real recordings).

  .venv/bin/python scripts/kinect_synth_sessions.py
  .venv/bin/python scripts/kinect_analyze.py --root data/kinect_synthetic

Then compare reports/kinect/analysis_calibration.json against the parameters printed here.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402
from stacking.camera import CameraModel, Intrinsics, look_at  # noqa: E402
from stacking.config import load  # noqa: E402
from stacking.recording import SessionWriter  # noqa: E402
from stacking.scene import build  # noqa: E402
from stacking.scene import renderer as scene_renderer  # noqa: E402
from stacking.sensor_model import KinectToFModel  # noqa: E402

TRUE = {"noise_a_m": 0.0008, "noise_b_per_m": 0.0010, "noise_ar1_rho": 0.3, "noise_spatial_sigma_px": 1.0}


def main():
    root = ROOT / "data" / "kinect_synthetic"
    cfg = load("camera_nominal")
    i = cfg["intrinsics"]
    intr = Intrinsics(i["fx"], i["fy"], i["cx"], i["cy"], 512, 424)
    ex = cfg["extrinsics"]
    cam = CameraModel(intr, look_at(ex["position_m"], ex["look_at_m"]), (0, 0, 512, 424))
    m, ids = build(cam, n_blocks=6)
    d = mujoco.MjData(m)
    r = scene_renderer(m, 424, 512, depth=True)
    rng = np.random.default_rng(0)
    rc = load("randomization_v1")
    sens_cfg = {"sensor": {k: dict(v) for k, v in rc["sensor"].items()}}
    for k, v in TRUE.items():
        sens_cfg["sensor"][k] = {"value": v}
    for k in ("depth_scale", "depth_offset_m", "bias_field_amp_m", "multipath_gain", "flying_pixel_prob"):
        sens_cfg["sensor"][k] = {"value": 1.0 if k == "depth_scale" else 0.0}
    meta = {"kinect": {"intrinsics": {"depth_fx": i["fx"], "depth_fy": i["fy"], "depth_cx": i["cx"], "depth_cy": i["cy"]},
                       "config": {"synthetic": True}, "serial": "SYNTHETIC"}, "synthetic_truth": TRUE}

    def park():
        for b in range(6):
            qa = m.jnt_qposadr[ids.block_joints[b]]
            d.qpos[qa:qa + 3] = [0.62, 0.42 - 0.04 * b, 0.0065]
            d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
        d.qpos[ids.qadr_arm[:5]] = [-1.2, -1.0, 1.2, 0.5, 0]

    def frames(n, sensor, label="", rep=0, w=None):
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera="kinect")
        clean = r.render().astype(np.float32)
        for f in range(n):
            dep = sensor(clean) * 1000.0
            w.add({"depth_mm": dep.astype(np.float32), "ir": np.zeros_like(dep), "depth_timestamp": f, "depth_sequence": f,
                   "host_time": f / 30, "wall_time": f / 30, "q6": np.full(6, np.nan), "q6_time": np.nan,
                   "repeat": rep, "label": label})

    sensor = KinectToFModel((424, 512), rng, enabled=True, cfg=sens_cfg)
    w = SessionWriter("calibration", "empty_table", meta, root=root)
    park()
    frames(60, sensor, w=w)
    print("wrote", w.close())
    w = SessionWriter("calibration", "stack_steps", meta, root=root)
    for k in range(7):
        park()
        for b in range(k):
            qa = m.jnt_qposadr[ids.block_joints[b]]
            d.qpos[qa:qa + 3] = [0.185, 0.0, 0.0065 + 0.013 * b + 1e-5 * b]
        sensor.reset()
        frames(10, sensor, label=str(k), rep=k, w=w)
    print("wrote", w.close())
    print("true sensor parameters:", TRUE)


if __name__ == "__main__":
    main()
