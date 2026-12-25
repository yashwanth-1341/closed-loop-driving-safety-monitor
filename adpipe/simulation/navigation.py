"""Navigation route with GPS-like error, the only map information the stack receives."""
import numpy as np

from .. import config as C


def metadrive_route(env) -> np.ndarray:
    """Centre line of the leftmost lane along the planned route, one point per metre, in world coordinates."""
    nav = env.agent.navigation
    g, pts = nav.map.road_network.graph, []
    for a, b in zip(nav.checkpoints[:-1], nav.checkpoints[1:]):
        lane = g[a][b][0]
        pts += [lane.position(t, 0) for t in np.arange(0, lane.length, 1.0)]
    pts.append(lane.position(lane.length, 0))
    return np.array(pts)


class NavRoute:
    """Reference line of the planned route with GPS-like error: slowly drifting bias plus jitter."""

    def __init__(self, world: np.ndarray, rng):
        self.world, self.i, self.rng = world, 0, rng
        self.bias, self.head = rng.normal(0, 0.4, 2), rng.normal(0, 0.01)

    def _to_ego(self, pos, th, i0, i1):
        c, s = np.cos(th), np.sin(th)
        return (self.world[i0:i1] - pos) @ np.array([[c, -s], [s, c]])

    def observe(self, ego) -> tuple[np.ndarray, np.ndarray]:
        """-> (noisy route for the stack, exact route for scoring), both in the ego frame."""
        w = self.world[self.i:self.i + 15]
        self.i += int(np.linalg.norm(w - np.asarray(ego.position), axis=1).argmin())
        k = C.DT / 20.0  # Ornstein-Uhlenbeck drift, 20 s time constant, 0.4 m / 0.6 deg sigma
        self.bias += -k * self.bias + self.rng.normal(0, 0.4 * np.sqrt(2 * k), 2)
        self.head += -k * self.head + self.rng.normal(0, 0.01 * np.sqrt(2 * k))
        i0, i1 = max(self.i - 8, 0), self.i + 60
        pos, th = np.asarray(ego.position), ego.heading_theta
        return (self._to_ego(pos + self.bias + self.rng.normal(0, 0.03, 2), th + self.head, i0, i1),
                self._to_ego(pos, th, i0, i1))


def crash_side(speed: float, others: list) -> str:
    """Geometry of a collision from the positions (x ahead, y left) of the other vehicles: 'ego_stopped', 'rear' (ego was
    hit from behind), 'side' or 'front'."""
    if speed < 0.3:
        return "ego_stopped"
    x, y = min(((float(x), float(y)) for x, y in others), key=lambda p: np.hypot(*p), default=(0.0, 0.0))
    if abs(y) > 0.8 * C.EGO_WIDTH and abs(x) < C.EGO_LENGTH:
        return "side"
    return "front" if x > 0 else "rear"
