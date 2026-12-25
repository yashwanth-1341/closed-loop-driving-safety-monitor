"""Pure-pursuit steering: drive the circular arc that meets the trajectory one look-ahead distance away."""
import numpy as np

from .. import config as C
from ..planning.geometry import curvature_profile

MAX_STEER = np.radians(40.0)


class PurePursuit:
    """Trajectory in the vehicle-centred ego frame, positive steering is left. Output is normalised to [-1, 1].

    The arc starts at the rear axle, the only point that moves exactly where the car points. Starting it at the vehicle
    centre steers too much and cuts tight turns by several decimetres.
    """

    def __init__(self, base: float = 3.5, per_speed: float = 0.55, max_step: float = 0.12):
        self.base, self.per_speed, self.max_step = base, per_speed, max_step
        self.steer = 0.0

    CUT = 0.12  # m; a chord of length L cuts a bend of curvature k by about k * L^2 / 8

    def lookahead(self, speed: float, curvature: float = 0.0) -> float:
        far = np.clip(self.base + self.per_speed * speed, 5.0, 14.0)
        return float(min(far, max(3.5, np.sqrt(8 * self.CUT / max(curvature, 1e-3)))))

    def __call__(self, trajectory: np.ndarray, speed: float) -> float:
        from_axle = trajectory + [C.WHEELBASE / 2, 0.0]
        ahead = from_axle[from_axle[:, 0] > 0]
        d = np.linalg.norm(ahead, axis=1)
        if not len(d) or d.max() < 2:
            return self.steer
        ld = self.lookahead(speed, float(curvature_profile(trajectory, 12.0)[1].max()))
        x, y = ahead[np.argmax(d >= ld)] if d.max() >= ld else ahead[-1]
        curvature = 2 * y / (x * x + y * y)
        want = np.arctan(C.WHEELBASE * curvature) / MAX_STEER
        self.steer = float(np.clip(np.clip(want, self.steer - self.max_step, self.steer + self.max_step), -1, 1))
        return self.steer
