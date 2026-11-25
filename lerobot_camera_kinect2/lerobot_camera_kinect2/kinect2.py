"""LeRobot Camera for the Kinect v2 (libfreenect2). A background thread keeps the newest frame."""
import time
from threading import Event, Lock, Thread
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from lerobot.cameras.camera import Camera
from lerobot.cameras.configs import ColorMode

from . import pykinect2
from .config_kinect2 import Kinect2CameraConfig


class Kinect2Camera(Camera):
    def __init__(self, config: Kinect2CameraConfig):
        super().__init__(config)
        self.config = config
        self.use_depth = config.use_depth
        self.use_rgb = True
        self._dev: Any = None
        self._thread: Thread | None = None
        self._stop = Event()
        self._new = Event()
        self._lock = Lock()
        self._color: NDArray | None = None
        self._depth: NDArray | None = None
        self._stamp = 0.0
        self._error: Exception | None = None

    def __str__(self) -> str:
        return f"Kinect2Camera({self.config.view})"

    @property
    def is_connected(self) -> bool:
        return self._dev is not None

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        try:
            k = pykinect2.Kinect()
        except RuntimeError:
            return []
        serial = k.serial
        k.close()
        return [{"type": "kinect2", "id": serial, "name": "Kinect v2"}]

    def connect(self, warmup: bool = True) -> None:
        if self.is_connected:
            return
        for attempt in range(4):  # enumeration on macOS occasionally misses the device; retry
            try:
                self._dev = pykinect2.Kinect(self.config.pipeline)
                break
            except RuntimeError:
                if attempt == 3:
                    raise
                time.sleep(1.5)
        self.intrinsics = self._dev.intrinsics
        self._stop.clear()
        self._thread = Thread(target=self._loop, daemon=True, name=str(self))
        self._thread.start()
        deadline = time.time() + max(5.0, self.config.warmup_s)
        while self._color is None and time.time() < deadline:
            time.sleep(0.02)
        if self._color is None:
            self.disconnect()
            raise TimeoutError(f"{self}: no frames ({self._error}). Is it on a USB 3 port with power?")
        if warmup:
            time.sleep(self.config.warmup_s)

    def _process(self, f: dict) -> tuple[NDArray, NDArray | None]:
        c = self.config
        if c.view == "registered":
            img = f["registered"]
            depth = f["depth"] if c.use_depth else None
        else:
            img = f["color"]
            if (img.shape[1], img.shape[0]) != (c.width, c.height):
                img = cv2.resize(img, (c.width, c.height), interpolation=cv2.INTER_AREA)
            depth = None
            if c.use_depth:  # nearest-neighbour keeps edges honest (no mixed-depth pixels)
                depth = cv2.resize(f["color_depth"], (c.width, c.height), interpolation=cv2.INTER_NEAREST)
        if c.color_mode == ColorMode.BGR:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if depth is not None:
            depth = np.where(np.isfinite(depth), depth, 0)  # libfreenect2 marks "no reading" as inf
            depth = np.clip(depth, 0, 65535).astype(np.uint16)[..., None]
        return np.ascontiguousarray(img), depth

    def _loop(self) -> None:
        want_cd = self.config.use_depth and self.config.view == "color"
        while not self._stop.is_set():
            try:
                f = self._dev.get(2000, want_cd)
                img, depth = self._process(f)
                with self._lock:
                    self._color, self._depth, self._stamp = img, depth, time.perf_counter()
                self._new.set()
                self._error = None
            except Exception as e:  # keep trying; read_latest() reports staleness
                self._error = e
                time.sleep(0.05)

    def read(self, color_mode: ColorMode | None = None) -> NDArray[Any]:
        return self.async_read(timeout_ms=2000)

    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")
        if not self._new.wait(timeout_ms / 1000):
            raise TimeoutError(f"{self}: no new frame within {timeout_ms} ms ({self._error})")
        with self._lock:
            self._new.clear()
            return self._color

    def read_latest(self, max_age_ms: int = 500) -> NDArray[Any]:
        return self._latest(max_age_ms)[0]

    def read_latest_depth(self, max_age_ms: int = 500) -> NDArray[Any]:
        if not self.use_depth:
            raise RuntimeError(f"{self}: depth is off (use_depth=false).")
        return self._latest(max_age_ms)[1]

    def _latest(self, max_age_ms: int) -> tuple[NDArray, NDArray | None]:
        if not self.is_connected:
            raise RuntimeError(f"{self} is not connected.")
        with self._lock:
            if self._color is None:
                raise RuntimeError(f"{self}: no frame yet.")
            age = (time.perf_counter() - self._stamp) * 1000
            if age > max_age_ms:
                raise TimeoutError(f"{self}: newest frame is {age:.0f} ms old ({self._error})")
            return self._color, self._depth

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None
        if self._dev is not None:
            self._dev.close()
            self._dev = None
