"""Late fusion of the lead-obstacle distance from the camera mask and the 2D lidar."""
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .. import config as C
from ..planning.geometry import GROUND_X, GROUND_Y, path_coords, pixel_of
from .tracking import CrossingPredictor, clusters

FRONT = C.EGO_LENGTH / 2
_ANG = np.arange(C.LIDAR_RAYS) * 2 * np.pi / C.LIDAR_RAYS
_DIRS = np.stack([np.cos(_ANG), np.sin(_ANG)], 1)
CORRIDOR = C.EGO_WIDTH / 2 + 0.35
CAMERA_RANGE = 30.0  # beyond this one pixel row spans metres, so the camera distance is not usable


class Agreement(Enum):
    CLEAR = "clear"  # neither sensor sees anything
    BOTH = "both"
    LIDAR_ONLY = "lidar_only"
    CAMERA_ONLY = "camera_only"
    UNCHECKED = "unchecked"  # one sensor is missing, or the object is outside the shared range


@dataclass
class Detection:
    gap: float  # bumper-to-obstacle distance along the path [m], inf if the corridor is empty
    point: np.ndarray | None = None  # where it is, ego frame


NOTHING = Detection(np.inf)


def lidar_points(ranges: np.ndarray) -> np.ndarray:
    """All returns as (N, 2) points in the vehicle-centred ego frame."""
    hit = ranges < C.LIDAR_RANGE - 0.1
    return _DIRS[hit] * ranges[hit, None]


def lidar_lead(ranges: np.ndarray, path: np.ndarray, half_width: float = CORRIDOR) -> Detection:
    p = lidar_points(ranges)
    p = p[p[:, 0] > 0]
    if not len(p):
        return NOTHING
    s, lat = path_coords(p, path)
    ok = (np.abs(lat) < half_width) & (s > 0)
    if not ok.any():
        return NOTHING
    k = np.flatnonzero(ok)[s[ok].argmin()]
    return Detection(float(max(s[k] - FRONT, 0.0)), p[k])


def lidar_gap(ranges: np.ndarray, path: np.ndarray, half_width: float = CORRIDOR) -> float:
    return lidar_lead(ranges, path, half_width).gap


def camera_lead(mask: np.ndarray, path: np.ndarray) -> Detection:
    """Distance from where obstacle columns touch the ground, using flat-ground projection."""
    ob = mask == C.OBSTACLE
    cols = np.flatnonzero(ob.any(0))
    if not len(cols):
        return NOTHING
    rows = C.H - 1 - ob[::-1, cols].argmax(0)
    x, y = GROUND_X[rows, cols], GROUND_Y[rows, cols]
    ok = np.isfinite(x) & (x < CAMERA_RANGE + FRONT)
    if not ok.any():
        return NOTHING
    p = np.stack([x[ok], y[ok]], 1)
    s, lat = path_coords(p, path)
    inside = np.abs(lat) < C.EGO_WIDTH / 2
    if inside.sum() < 4:  # a few stray pixels are not a vehicle
        return NOTHING
    p, s = p[inside], s[inside]
    k = np.argsort(s)[len(s) // 5]
    return Detection(float(max(s[k] - FRONT, 0.0)), p[k])


def camera_gap(mask: np.ndarray, path: np.ndarray) -> float:
    return camera_lead(mask, path).gap


def camera_sees(mask: np.ndarray, p: np.ndarray) -> bool | None:
    """Does the mask show an obstacle in the direction of a lidar hit? None if outside the image."""
    if p[0] < C.CAM_POS[1] + 3:
        return None
    u, v = pixel_of(*p)
    if not 6 <= u <= C.W - 7:
        return None
    top, bottom = max(int(v) - 30, 0), min(int(v) + 8, C.H)
    return bool((mask[top:bottom, int(u) - 6:int(u) + 7] == C.OBSTACLE).sum() >= 8)


def lidar_sees(ranges: np.ndarray, p: np.ndarray) -> bool:
    """Is there any lidar return near the direction and distance of a camera detection?"""
    k = int(round(np.arctan2(p[1], p[0]) / (2 * np.pi) * C.LIDAR_RAYS))
    near = ranges[np.arange(k - 3, k + 4) % C.LIDAR_RAYS].min()
    return bool(near < 1.5 * np.hypot(*p) + 3.0)


class CutInPredictor:
    """Watches the objects beside our lane and yields before they enter it.

    Follows the edge of every lidar cluster that is closest to our path, each on its own: watching only the nearest one
    lets a parked car hide the one behind it that is merging. The edge of a car that drives parallel to us keeps its
    distance while we pass; if the distance shrinks fast enough to reach the corridor within HORIZON seconds, the object
    is reported as a lead obstacle now.
    """
    HORIZON, RANGE_AHEAD, RANGE_SIDE = 1.6, 18.0, 7.0
    FAST = 0.8  # m/s; a quick approach needs only two frames of evidence instead of three

    def __init__(self) -> None:
        self.edges: list[tuple[float, float, float, int]] = []  # distance ahead, signed offset, approach rate, frames

    def update(self, ranges: np.ndarray, path: np.ndarray, speed: float) -> float:
        gap, edges = np.inf, []
        for points in clusters(lidar_points(ranges)):
            s, lat = path_coords(points, path)
            ok = (s > 0) & (s < self.RANGE_AHEAD) & (np.abs(lat) > CORRIDOR) & (np.abs(lat) < self.RANGE_SIDE)
            if not ok.any() or (np.abs(lat) <= CORRIDOR).any():  # already in the corridor: an ordinary lead
                continue
            k = np.flatnonzero(ok)[np.abs(lat[ok]).argmin()]
            here, d, rate, n = float(s[k]), float(lat[k]), 0.0, 0
            # Same object in the last frame: similar offset, and it moved by anything between standing and our speed.
            old = [e for e in self.edges if abs(e[1] - d) < 0.5 and -speed * C.DT - 0.8 < here - e[0] < 1.6]
            if old:
                e = min(old, key=lambda e: abs(e[1] - d) + 0.3 * abs(here - e[0]))
                rate = e[2] + 0.35 * ((abs(e[1]) - abs(d)) / C.DT - e[2])
                n = e[3] + 1 if rate > 0.4 and abs(d) - rate * self.HORIZON < CORRIDOR else 0
            edges.append((here, d, rate, n))
            if n >= (2 if rate > self.FAST else 3):
                gap = min(gap, max(here - FRONT, 0.5))
        self.edges = edges
        return gap


@dataclass
class Lead:
    gap: float  # metres, inf if none
    closing: float  # m/s, positive when approaching
    agreement: Agreement


class Fusion:
    def __init__(self):
        self.gap, self.closing = np.inf, 0.0
        self._cam_only = 0
        self._cut_in, self._crossing = CutInPredictor(), CrossingPredictor()

    def update(self, mask: np.ndarray | None, ranges: np.ndarray | None, path: np.ndarray, speed: float,
               yaw_rate: float = 0.0) -> Lead:
        cam = camera_lead(mask, path) if mask is not None else NOTHING
        lid = lidar_lead(ranges, path) if ranges is not None else NOTHING
        z = min(cam.gap, lid.gap)
        if mask is None or ranges is None:
            ag = Agreement.UNCHECKED
        elif np.isfinite(lid.gap):
            # Lidar range is the more precise one once the camera confirms there is an object there.
            seen = camera_sees(mask, lid.point) if lid.gap < CAMERA_RANGE else None
            ag = {True: Agreement.BOTH, False: Agreement.LIDAR_ONLY, None: Agreement.UNCHECKED}[seen]
            z = lid.gap
            if cam.gap < 0.6 * lid.gap - 2 and not lidar_sees(ranges, cam.point):
                z, ag = cam.gap, Agreement.CAMERA_ONLY
        elif np.isfinite(cam.gap):
            confirmed = lidar_sees(ranges, cam.point)  # e.g. seen just outside the lidar corridor
            ag = Agreement.BOTH if confirmed else Agreement.CAMERA_ONLY
        else:
            ag = Agreement.CLEAR
        # A lone camera detection must persist for 3 frames, unless the lidar is out.
        self._cam_only = self._cam_only + 1 if ag is Agreement.CAMERA_ONLY else 0
        if ag is Agreement.CAMERA_ONLY and self._cam_only < 3:
            z = lid.gap
        if ranges is not None:
            z = min(z, self._cut_in.update(ranges, path, speed),
                    self._crossing.update(lidar_points(ranges), path, speed, yaw_rate))
        # Alpha-beta filter on the gap; a jump means a different object, so restart from "static object".
        if not np.isfinite(z):
            self.gap, self.closing = np.inf, 0.0
        elif not np.isfinite(self.gap) or abs(z - (self.gap - self.closing * C.DT)) > 4.0:
            self.gap, self.closing = z, 0.5 * speed
        else:
            pred = self.gap - self.closing * C.DT
            e = z - pred
            self.gap = pred + 0.6 * e
            self.closing -= 0.25 * e / C.DT
        return Lead(self.gap, self.closing, ag)
