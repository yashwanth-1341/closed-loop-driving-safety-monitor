"""Lidar object tracks and crossing-traffic prediction."""
from dataclasses import dataclass, field

import numpy as np

from .. import config as C
from ..planning.geometry import path_coords

FRONT = C.EGO_LENGTH / 2


@dataclass
class Track:
    pos: np.ndarray  # ego frame [m]
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))  # over ground, in ego axes [m/s]
    hits: int = 1
    missed: int = 0


def clusters(points: np.ndarray, max_step: float = 1.6) -> list[np.ndarray]:
    """Group lidar returns that follow each other in scan order: one group per visible object."""
    if not len(points):
        return []
    cut = np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1) > max_step) + 1
    groups = np.split(points, cut)
    if len(groups) > 1 and np.linalg.norm(points[0] - points[-1]) <= max_step:  # the scan wraps around at ray 0
        groups[0] = np.vstack([groups.pop(), groups[0]])
    return groups


class CrossingPredictor:
    """Yields to objects whose straight-line motion crosses our path at the time we would be there.

    Only traffic moving across the path counts. Cars driving with us are handled by car-following, and oncoming cars
    stay in their lane; in a bend, extrapolating them in a straight line would raise constant false alarms.
    """
    HORIZON, MARGIN, MIN_SPEED, MIN_HITS = 3.5, 0.8, 1.5, 5
    HALF_LENGTH, HALF_WIDTH = 2.4, 1.3  # other car; half the ego width plus clearance

    def __init__(self) -> None:
        self.tracks: list[Track] = []

    def _associate(self, centres: list[np.ndarray], speed: float, yaw_rate: float) -> None:
        a = -yaw_rate * C.DT
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        free = list(range(len(centres)))
        for t in self.tracks:  # move the old tracks into the new ego frame, then predict
            t.vel = rot @ t.vel
            t.pos = rot @ (t.pos - [speed * C.DT, 0.0]) + t.vel * C.DT
            d = [np.linalg.norm(centres[i] - t.pos) for i in free]
            if d and min(d) < (2.2 if t.hits < 3 else 1.5):
                e = centres[free.pop(int(np.argmin(d)))] - t.pos
                t.pos = t.pos + 0.5 * e
                t.vel = t.vel + (0.4 if t.hits < 4 else 0.15) * e / C.DT
                t.hits, t.missed = t.hits + 1, 0
            else:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed < 4] + [Track(centres[i]) for i in free]

    def update(self, points: np.ndarray, path: np.ndarray, speed: float, yaw_rate: float) -> float:
        """-> distance to the point where we should wait, inf if nothing conflicts."""
        self._associate([(g.min(0) + g.max(0)) / 2 for g in clusters(points)], speed, yaw_rate)
        gap, v_ego = np.inf, max(speed, 3.0)
        times = np.arange(0.0, self.HORIZON, 0.25)
        heading = np.arctan2(*np.gradient(path, axis=0).T[::-1])
        for t in self.tracks:
            v = float(np.linalg.norm(t.vel))
            if t.hits < self.MIN_HITS or v < self.MIN_SPEED:
                continue
            u = t.vel / v
            body = t.pos + times[:, None, None] * t.vel + np.array([-1.0, 0.0, 1.0])[None, :, None] * self.HALF_LENGTH * u
            s, lat = path_coords(body.reshape(-1, 2), path)
            inside = (np.abs(lat) < self.HALF_WIDTH) & (s > 0)
            if not inside.any():
                continue
            s_hit = float(s[inside].min())
            k = int(np.argmin(np.linalg.norm(path - body.reshape(-1, 2)[np.flatnonzero(inside)[0]], axis=1)))
            across = abs(np.sin(np.arctan2(u[1], u[0]) - heading[k]))
            if across < np.sin(np.radians(35)):
                continue
            when = np.repeat(times, 3)[inside]
            arrive, leave = (s_hit - FRONT) / v_ego, (float(s[inside].max()) + FRONT) / v_ego
            stop_at = s_hit - FRONT - 1.0
            if stop_at < 0.5:
                continue  # already in the conflict area: clearing it beats stopping in it
            if when.min() - self.MARGIN < leave and arrive < when.max() + self.MARGIN:
                gap = min(gap, stop_at)
        return gap
