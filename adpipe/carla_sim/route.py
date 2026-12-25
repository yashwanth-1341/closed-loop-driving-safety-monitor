"""Routes from CARLA's road network. A route follows one lane; at junctions it turns or goes straight as asked."""
import numpy as np


def _yaw_change(a, b) -> float:
    return (b.transform.rotation.yaw - a.transform.rotation.yaw + 180) % 360 - 180


def _branch(options: list, here, style: str, rng):
    """Pick one of several lanes that continue from `here`. style: 'straight' or 'random'."""
    if len(options) == 1:
        return options[0]
    turns = []
    for o in options:  # look to the end of the junction: all branches start in the same direction
        far = o.next(25.0)
        turns.append(abs(_yaw_change(here, far[0])) if far else 360.0)
    good = [o for o, t in zip(options, turns) if t < 360.0] or options
    return options[int(np.argmin(turns))] if style == "straight" else good[int(rng.integers(len(good)))]


def follow(start, length: float, style: str = "random", rng=None) -> list:
    """-> waypoints one metre apart along the lane centre, at most `length` metres."""
    rng = rng or np.random.default_rng(0)
    route = [start]
    while len(route) < length:
        options = route[-1].next(1.0)
        if not options:
            break
        route.append(_branch(options, route[-1], style, rng))
    return route


def line(waypoints: list) -> np.ndarray:
    """-> (N, 2) in the stack's right-handed world coordinates."""
    return np.array([[w.transform.location.x, -w.transform.location.y] for w in waypoints])


def tightest_radius(points: np.ndarray, step: int = 4) -> float:
    p = points[::step]
    h = np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1]))
    k = np.abs(np.diff(h)) / step
    return float(1 / max(k.max(), 1e-6)) if len(k) else np.inf


def pick(carla_map, points: list, seed: int, length: float, style: str) -> tuple[object, list]:
    """Reproducible route: the first of the start transforms `points`, in an order given by the seed, whose route is long enough, can be
    steered and does not double back over itself."""
    rng = np.random.default_rng(seed)
    for i in rng.permutation(len(points)):
        way = follow(carla_map.get_waypoint(points[i].location), length, style, rng)
        p = line(way)
        if len(way) < length or tightest_radius(p) < 4.5:
            continue
        far = np.linalg.norm(p[::5, None] - p[None, ::5], axis=2)
        apart = np.abs(np.subtract.outer(np.arange(len(far)), np.arange(len(far)))) > 6
        if (far[apart] > 3.0).all():
            return points[i], way
    raise RuntimeError(f"no {length:.0f} m route in {carla_map.name} for seed {seed}")
