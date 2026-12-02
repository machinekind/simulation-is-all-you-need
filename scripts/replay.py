"""Hardware step 1: run a frozen depth policy on RECORDED real frames (no motion) and inspect its actions.

  .venv/bin/python scripts/replay.py --ckpt runs/depth_full_s0/latest.pt --session data/kinect/heldout/<id>

Uses the hardware preprocessing path (calibrated ROI crop -> DepthPreprocessor -> StackLevelEstimator ->
build_proprio/build_goal from logged joints). The Cartesian controller runs in dry-run mode (targets are
integrated but nothing is sent). Writes reports/replay/<session>.json and an annotated mp4:
policy depth input + projected measured TCP (white) and commanded target (red), action text, perceived level.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402
from stacking.camera import CameraModel  # noqa: E402
from stacking.config import camera_config, load  # noqa: E402
from stacking.control import CartesianController, Kinematics  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.obs import build_goal, build_proprio  # noqa: E402
from stacking.perception import StackLevelEstimator  # noqa: E402
from stacking.ppo import ActorCritic  # noqa: E402
from stacking.preprocess import DepthPreprocessor  # noqa: E402
from stacking.recording import Session  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--n-total", type=int, default=2)
    ap.add_argument("--stack-yaw-deg", type=float, default=0.0)
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    cfg = camera_config()
    if cfg["extrinsics"]["status"] != "measured":
        print("WARNING: camera is not calibrated (config/camera_calibrated.yaml missing); ROI/geometry are nominal.")
    task = load("task_v1")
    cam = CameraModel.from_config(cfg)
    stack_c0 = np.array(task["workspace"]["stack_region"]["center"])
    pre = DepthPreprocessor(cam, cfg["roi"]["policy_size"][0], ref_point=(*stack_c0, 0.03))
    est = StackLevelEstimator(pre)
    kin = Kinematics()
    ctrl = CartesianController.from_task(kin, task)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    probe = StackingEnv(stage=5, obs_mode="depth", rand="none")
    model = ActorCritic(probe.observation_space, 5, "depth", priv_fade=ck["args"].get("priv_fade", False), enc=ck["args"].get("enc", "cnn"), aux=ck["args"].get("aux", "v1"), pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()
    sess = Session(Path(args.session))
    dt = 1.0 / task["control"]["rate_hz"]
    yaw = np.deg2rad(args.stack_yaw_deg)
    acts, levels, lat, tcps, cmds, frames_out = [], [], [], [], [], []
    prev_q, prev_a, prev_t = None, np.zeros(5, np.float32), None
    for f in sess.frames(["depth_mm", "q6", "wall_time"]):
        if prev_t is not None and f["wall_time"] - prev_t < dt * 0.9:
            continue                                  # replay at the policy rate
        q = f["q6"].astype(float)
        if np.isnan(q).any():
            print("session has no arm log; replay needs joints")
            return
        t0 = time.perf_counter()
        if prev_q is None:
            ctrl.reset(q[:5])
            prev_q = q
        roi = pre.crop_native(f["depth_mm"] / 1000.0)
        img = pre(roi)
        tcp, _ = kin.fk(q[:5])
        lvl = est.update(roi, stack_c0, tcp)
        age = 0.0                                     # recorded frames are replayed as fresh
        obs = {"proprio": build_proprio(kin, q, ctrl, prev_a, prev_q, dt, stack_c0),
               "goal": build_goal(stack_c0, stack_c0, yaw, lvl, args.n_total, False),
               "depth": img, "cam": np.concatenate([cam.info_vector(), [age]]).astype(np.float32)}
        with torch.no_grad():
            a = model.dist({k: torch.as_tensor(v)[None] for k, v in obs.items()}).mean[0].numpy()
        ctrl.step(a, q[:5])                          # dry run: integrate the target, send nothing
        lat.append(time.perf_counter() - t0)
        acts.append(a)
        levels.append(lvl)
        tcps.append(tcp)
        cmds.append(ctrl.p_cmd.copy())
        prev_q, prev_a, prev_t = q, a.astype(np.float32), f["wall_time"]
        if args.video:
            v = cv2.applyColorMap(np.clip((img[0] + 1.5) / 3 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            v[img[1] < 0.5] = 0
            v = cv2.resize(v, (384, 384), interpolation=cv2.INTER_NEAREST)
            s = 384 / cam.roi[2]
            for p, col in ((tcp, (255, 255, 255)), (ctrl.p_cmd, (0, 0, 255))):
                uv, _ = cam.project(np.asarray(p)[None])
                u, w_ = (uv[0] - cam.roi[:2]) * s
                cv2.circle(v, (int(u), int(w_)), 5, col, 2)
            cv2.putText(v, f"a={np.round(a, 2)} lvl={lvl}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            frames_out.append(v)
    A = np.array(acts)
    rep = {"session": sess.meta["session_id"], "split": sess.meta["split"], "ckpt": args.ckpt, "steps": len(A),
           "action_mean": A.mean(0).tolist(), "action_std": A.std(0).tolist(),
           "saturation_frac": float(np.mean(np.abs(A) > 0.98)), "jitter_mean_abs_diff": float(np.abs(np.diff(A, axis=0)).mean()),
           "level_estimates": {int(k): int(v) for k, v in zip(*np.unique(levels, return_counts=True))},
           "latency_ms_p50": float(np.median(lat) * 1000), "latency_ms_p99": float(np.percentile(lat, 99) * 1000),
           "cmd_minus_tcp_final_m": (np.array(cmds[-1]) - np.array(tcps[-1])).tolist()}
    out = ROOT / "reports" / "replay"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{sess.meta['session_id']}.json").write_text(json.dumps(rep, indent=1))
    if frames_out:
        vw = cv2.VideoWriter(str(out / f"{sess.meta['session_id']}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (384, 384))
        for fr in frames_out:
            vw.write(fr)
        vw.release()
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
