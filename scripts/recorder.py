"""Record arm + Kinect episodes into a LeRobot dataset (the format SmolVLA / pi0 / ACT train on).

Each frame (at FPS):
  observation.state            6 joint positions (deg; gripper 0-100), read from the servos
  observation.images.front     Kinect RGB
  observation.images.front_depth  Kinect depth (mm), pixel-aligned with the RGB (if enabled)
  action                       6 joint targets being commanded (UI goal); with torque off
                               (arm guided by hand) the measured pose is used instead
  task                         the language instruction typed in the UI
"""
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


class Recorder:
    def __init__(self, cam, joints: list[str], read_state: Callable[[], dict[str, float]],
                 read_action: Callable[[], dict[str, float]], name: str = "soarm101_kinect", fps: int = 30):
        self.cam, self.joints, self.fps = cam, joints, fps
        self.read_state, self.read_action = read_state, read_action
        self.repo_id, self.root = f"local/{name}", DATA_ROOT / name
        self.ds: LeRobotDataset | None = None
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.status = {"recording": False, "saving": False, "frames": 0, "episodes": 0,
                       "task": "", "msg": "", "fps": 0.0, "root": str(self.root)}
        motors = {f"{j}.pos": float for j in joints}
        cams = {"front": (cam.config.height, cam.config.width, 3)}
        if cam.use_depth:
            cams["front_depth"] = (cam.config.height, cam.config.width, 1)
        self.features = {**hw_to_dataset_features(motors, "action"),
                         **hw_to_dataset_features({**motors, **cams}, "observation")}
        if (self.root / "meta/info.json").exists():
            self.status["episodes"] = LeRobotDataset(self.repo_id, root=self.root).meta.total_episodes

    def _open(self) -> LeRobotDataset:
        if self.ds is None:
            if (self.root / "meta/info.json").exists():
                self.ds = LeRobotDataset.resume(self.repo_id, root=self.root)
            else:
                self.ds = LeRobotDataset.create(self.repo_id, self.fps, features=self.features, root=self.root,
                                                robot_type="so_follower", use_videos=True,
                                                image_writer_threads=4)
        return self.ds

    def start(self, task: str) -> str:
        if self.status["recording"] or self.status["saving"]:
            return "Already recording or saving."
        if not task.strip():
            return "Type a task description first (it becomes the VLA's language instruction)."
        self._open()
        self.stop_flag.clear()
        self.status.update(recording=True, frames=0, task=task.strip(), msg="Recording…")
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return "Recording."

    def stop(self, save: bool) -> str:
        if not self.status["recording"]:
            return "Not recording."
        self.stop_flag.set()
        self.thread.join()
        ds = self.ds
        if not save or self.status["frames"] == 0:
            ds.clear_episode_buffer()
            ds.finalize()
            self.ds = None
            self.status.update(recording=False, msg="Episode discarded.")
            return self.status["msg"]
        self.status.update(recording=False, saving=True, msg="Encoding video…")

        def save_it():
            try:
                ds.save_episode(parallel_encoding=False)  # no process pool: workers would re-import the UI (and the arm)
                ds.finalize()  # close the parquet files now, so a crash later can't corrupt them
                self.ds = None  # the next episode reopens with resume()
                self.status["episodes"] += 1
                self.status["msg"] = f"Saved episode {self.status['episodes'] - 1} ({self.status['frames']} frames)."
            except Exception as e:
                self.status["msg"] = f"Save failed: {e}"
            self.status["saving"] = False

        threading.Thread(target=save_it, daemon=True).start()
        return "Saving."

    def _loop(self) -> None:
        period, n, t_start = 1 / self.fps, 0, time.perf_counter()
        next_t = t_start
        while not self.stop_flag.is_set():
            try:
                state = self.read_state()
                action = self.read_action() or state
                obs = {f"{j}.pos": state[j] for j in self.joints}
                obs["front"] = self.cam.read_latest(max_age_ms=300)
                if self.cam.use_depth:
                    obs["front_depth"] = self.cam.read_latest_depth(max_age_ms=300)
                act = {f"{j}.pos": action.get(j, state[j]) for j in self.joints}
                frame = {**build_dataset_frame(self.features, obs, "observation"),
                         **build_dataset_frame(self.features, act, "action"), "task": self.status["task"]}
                self.ds.add_frame(frame)
                n += 1
                self.status["frames"] = n
                self.status["fps"] = round(n / max(1e-6, time.perf_counter() - t_start), 1)
            except Exception as e:
                self.status["msg"] = f"Frame skipped: {e}"
            next_t += period
            time.sleep(max(0.0, next_t - time.perf_counter()))

    def close(self) -> None:
        if self.status["recording"]:
            self.stop(save=True)
        while self.status["saving"]:
            time.sleep(0.1)
        if self.ds is not None:
            self.ds.finalize()
            self.ds = None
