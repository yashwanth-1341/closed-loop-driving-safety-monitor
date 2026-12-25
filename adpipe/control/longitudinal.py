"""Speed control: curvature-aware target speed plus IDM car-following."""
import numpy as np

from .. import config as C
from ..planning.geometry import curvature_profile

ACCEL_AT_FULL_THROTTLE = 2.76  # m/s^2, measured in MetaDrive
DECEL_PER_BRAKE = 16.0  # m/s^2 per unit of brake pedal, measured for light braking


def pedal(accel: float) -> float:
    """Acceleration in m/s^2 -> MetaDrive throttle (+) / brake (-) in [-1, 1]."""
    u = accel / ACCEL_AT_FULL_THROTTLE if accel >= 0 else accel / DECEL_PER_BRAKE
    return float(np.clip(u, -1.0, 1.0))


class SpeedController:
    A_MAX, B_COMFORT, GAP_MIN, HEADWAY = 1.8, 2.5, 4.0, 1.5
    A_LATERAL = 2.0  # m/s^2 allowed in bends
    B_CURVE = 1.2  # m/s^2, gentle braking ahead of a bend
    PREVIEW = 45.0  # m

    def __init__(self, cruise: float = 9.0):
        self.cruise = cruise
        self.target: float | None = None
        self._trend = 0.0  # filtered rate of change of the target speed [m/s^2]

    def curve_speed(self, trajectory: np.ndarray) -> float:
        """Highest speed now from which gentle braking still reaches every upcoming bend slowly enough.

        A bend of curvature k allows v_k = sqrt(A_LATERAL / k). Seen from distance s, that permits
        v = sqrt(v_k^2 + 2 * B_CURVE * s), so the target falls smoothly instead of dropping at the bend.
        """
        s, k = curvature_profile(trajectory, self.PREVIEW)
        s = np.maximum(s - 4.0, 0.0)  # curvature is measured over 3 m chords, so a bend may start earlier
        return float(np.sqrt((self.A_LATERAL / np.maximum(k, 1e-3) + 2 * self.B_CURVE * s).min()))

    def __call__(self, trajectory: np.ndarray, speed: float, gap: float, closing: float,
                 speed_cap: float = np.inf) -> float:
        """-> acceleration command in m/s^2."""
        v0 = max(min(self.cruise, speed_cap, self.curve_speed(trajectory)), 0.5)
        if self.target is not None:
            self._trend += 0.3 * (float(np.clip((v0 - self.target) / C.DT, -2.0, 0.0)) - self._trend)
        self.target = v0
        if speed <= v0 - 0.3:
            free = self.A_MAX * (1 - (speed / v0) ** 4)
        else:  # feed-forward of the falling target, otherwise the car always lags behind it
            free = float(np.clip(self._trend - 1.2 * (speed - v0), -self.B_COMFORT, 0.3))
        if np.isfinite(gap):
            want = self.GAP_MIN + max(0.0, speed * self.HEADWAY
                                      + speed * closing / (2 * np.sqrt(self.A_MAX * self.B_COMFORT)))
            free = min(free, self.A_MAX * (1 - (speed / v0) ** 4 - (want / max(gap, 0.3)) ** 2))
        return float(np.clip(free, -8.0, self.A_MAX))
