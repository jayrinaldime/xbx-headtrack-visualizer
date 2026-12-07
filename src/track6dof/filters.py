"""Low-latency velocity-adaptive One-Euro filter for 6DoF head tracking.

Reference: Casiez, Roussel, Vogel (CHI 2012), "1€ Filter: A Simple Speed-based
Low-pass Filter for Noisy Input in Interactive Systems".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


def _smoothing_alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroScalar:
    """1D One-Euro filter with optional angular wrap-around handling (degrees)."""

    def __init__(
        self,
        min_cutoff_hz: float = 1.2,
        beta: float = 0.08,
        d_cutoff_hz: float = 1.0,
        is_angle_deg: bool = False,
    ) -> None:
        self.min_cutoff_hz = min_cutoff_hz
        self.beta = beta
        self.d_cutoff_hz = d_cutoff_hz
        self.is_angle_deg = is_angle_deg
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0

    def reset(self, value: Optional[float] = None) -> None:
        self._x_prev = value
        self._dx_prev = 0.0

    @staticmethod
    def _wrap_deg(delta: float) -> float:
        return (delta + 180.0) % 360.0 - 180.0

    def update(self, x: float, dt: float) -> float:
        if self._x_prev is None or dt <= 0.0:
            self._x_prev = x
            self._dx_prev = 0.0
            return x

        diff = self._wrap_deg(x - self._x_prev) if self.is_angle_deg else (x - self._x_prev)
        dx = diff / dt

        a_d = _smoothing_alpha(self.d_cutoff_hz, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff_hz + self.beta * abs(dx_hat)
        a = _smoothing_alpha(cutoff, dt)
        x_hat = self._x_prev + a * diff
        if self.is_angle_deg:
            x_hat = self._wrap_deg(x_hat)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


@dataclass(frozen=True)
class OneEuroConfig:
    """Separate tuning for rotational axes (deg) and translational axes (mm)."""

    rot_min_cutoff_hz: float = 1.2
    rot_beta: float = 0.08
    rot_d_cutoff_hz: float = 1.0
    pos_min_cutoff_hz: float = 1.5
    pos_beta: float = 0.03
    pos_d_cutoff_hz: float = 1.0


class OneEuro6DoF:
    """Applies independent One-Euro filters to (yaw, pitch, roll, x, y, z)."""

    def __init__(self, config: Optional[OneEuroConfig] = None) -> None:
        self.config = config or OneEuroConfig()
        c = self.config
        self._yaw = OneEuroScalar(c.rot_min_cutoff_hz, c.rot_beta, c.rot_d_cutoff_hz, is_angle_deg=True)
        self._pitch = OneEuroScalar(c.rot_min_cutoff_hz, c.rot_beta, c.rot_d_cutoff_hz, is_angle_deg=True)
        self._roll = OneEuroScalar(c.rot_min_cutoff_hz, c.rot_beta, c.rot_d_cutoff_hz, is_angle_deg=True)
        self._x = OneEuroScalar(c.pos_min_cutoff_hz, c.pos_beta, c.pos_d_cutoff_hz)
        self._y = OneEuroScalar(c.pos_min_cutoff_hz, c.pos_beta, c.pos_d_cutoff_hz)
        self._z = OneEuroScalar(c.pos_min_cutoff_hz, c.pos_beta, c.pos_d_cutoff_hz)

    def reset(self, values: Optional[tuple[float, float, float, float, float, float]] = None) -> None:
        if values is None:
            for f in (self._yaw, self._pitch, self._roll, self._x, self._y, self._z):
                f.reset()
        else:
            for f, v in zip((self._yaw, self._pitch, self._roll, self._x, self._y, self._z), values):
                f.reset(v)

    def update(
        self,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        x_mm: float,
        y_mm: float,
        z_mm: float,
        dt: float,
    ) -> tuple[float, float, float, float, float, float]:
        return (
            self._yaw.update(yaw_deg, dt),
            self._pitch.update(pitch_deg, dt),
            self._roll.update(roll_deg, dt),
            self._x.update(x_mm, dt),
            self._y.update(y_mm, dt),
            self._z.update(z_mm, dt),
        )
