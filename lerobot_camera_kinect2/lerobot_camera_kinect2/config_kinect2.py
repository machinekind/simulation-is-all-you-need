from dataclasses import dataclass

from lerobot.cameras.configs import CameraConfig, ColorMode


@CameraConfig.register_subclass("kinect2")
@dataclass
class Kinect2CameraConfig(CameraConfig):
    """Kinect v2 through libfreenect2.

    view:
        "color"      - the 1920x1080 RGB camera, resized to width x height (default 640x360).
        "registered" - RGB resampled onto the depth camera's 512x424 grid, pixel-aligned with depth.
    use_depth: also expose `<key>_depth` (uint16 mm, 0 = no reading). Aligned to `view`
        ("color": depth projected into the color image; "registered": native depth grid).
    pipeline: "cpu" (works everywhere, ~25 fps on Apple silicon) or "gl".
    """

    fps: int | None = 30
    width: int | None = 640
    height: int | None = 360
    view: str = "color"
    use_depth: bool = False
    color_mode: ColorMode = ColorMode.RGB
    pipeline: str = "cpu"
    warmup_s: float = 1.0

    def __post_init__(self) -> None:
        self.color_mode = ColorMode(self.color_mode)
        if self.view not in ("color", "registered"):
            raise ValueError(f"view must be 'color' or 'registered', got {self.view!r}")
        if self.view == "registered":
            self.width, self.height = 512, 424
