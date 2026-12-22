"""Host-side STS3215 goal smoother for smooth 100 Hz streaming between 10 Hz policy steps."""
from __future__ import annotations

import numpy as np


class GoalFilter:
    """First-order pre-filter + critically damped second-order smoother across joints."""

    def __init__(self, q0: np.ndarray):
        self.reset(q0)

    def reset(self, q0):
        q0 = np.asarray(q0, float)
        self.x, self.v, self.y = q0.copy(), np.zeros_like(q0), q0.copy()

    def run(self, q_goal, duration: float, rate_hz: float, lo=None, hi=None):
        """Yield smoothed joint goals at `rate_hz` over `duration` seconds."""
        h = 1.0 / rate_hz
        wn = 3.5 / max(duration, 0.05)
        q_goal = np.asarray(q_goal, float)
        for _ in range(int(round(duration * rate_hz))):
            self.y = self.y + (q_goal - self.y) * min(1.0, 1.5 * wn * h)
            a_ = wn * wn * (self.y - self.x) - 2.0 * wn * self.v
            self.v = self.v + a_ * h
            self.x = self.x + self.v * h
            if lo is not None:
                self.x = np.clip(self.x, lo, hi)
            yield self.x.copy()
