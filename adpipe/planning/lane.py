"""Lane boundaries as 2nd-degree polynomials in BEV, and the trajectory the car should follow.

    x(y) = a*y^2 + b*y + c      y: metres ahead of the bumper, x: metres left of the car

Markings are searched near where the previous estimate expects them. Two valid boundaries give the centreline directly;
one gives it by a half-lane offset. Where there are no markings (junctions) the navigation route supplies the shape
and the last position correction is held. That correction is a shift on the ground, not "metres sideways from the route":
what was sideways before a 90 degree turn is lengthwise after it.
"""
from dataclasses import dataclass

import numpy as np

from .. import config as C
from .bev import FRONT, bev_points, warp_to_bev
from .geometry import offset_path, path_coords


@dataclass(frozen=True)
class LanePoly:
    a: float
    b: float
    c: float
    y_max: float  # farthest marking that supports the fit

    def x(self, y: np.ndarray | float) -> np.ndarray | float:
        return (self.a * y + self.b) * y + self.c

    def curvature(self, y: float) -> float:
        """Signed curvature in 1/m, positive for a left bend."""
        return 2 * self.a / (1 + (2 * self.a * y + self.b) ** 2) ** 1.5


@dataclass
class LaneEstimate:
    trajectory: np.ndarray  # (N, 2) vehicle-centred ego frame: x forward, y left
    left: LanePoly | None = None
    right: LanePoly | None = None
    centre: LanePoly | None = None
    bev: np.ndarray | None = None
    source: str = "navigation"  # "both", "left", "right" or "navigation"


def fit_boundary(y: np.ndarray, x: np.ndarray, prior: np.ndarray) -> LanePoly | None:
    """Robust ridge fit of x = a*y^2 + b*y + c. `prior` = (a, b, c) where the marking is expected.

    Dashed markings often leave only a few metres of support, which cannot pin down a curvature. The ridge term keeps
    a and b near the expected shape unless the evidence says otherwise.
    """
    fit, n, y_seen = np.asarray(prior, float), 0, 0.0
    # Grow outwards: near markings are reliable and tell where to look for the far ones in a bend.
    for y_lim in (9.0, 15.0, LanePlanner.Y_FIT):
        r = x - np.polyval(fit, y)
        ok = (np.abs(r) < (LanePlanner.GATE if n == 0 else 0.5)) & (y < y_lim)
        if ok.sum() < LanePlanner.MIN_CELLS or np.ptp(y[ok]) < 3.0:
            continue
        yk, d0 = y[ok], x[ok] - np.polyval(prior, y[ok])
        A, w = np.stack([yk**2, yk, np.ones_like(yk)], 1), np.ones(len(yk))
        for _ in range(4):
            M = (A * w[:, None]).T @ A + w.sum() * np.diag([60.0, 0.5, 1e-4])
            d = np.linalg.solve(M, (A * w[:, None]).T @ d0)
            w = 1 / (1 + ((d0 - A @ d) / 0.12) ** 2)
        if np.median(np.abs(d0 - A @ d)) > 0.25:  # points do not lie on one curve
            return None
        fit, n, y_seen = prior + d, int(ok.sum()), float(yk.max())
    return LanePoly(*map(float, fit), y_seen) if n else None


def shift_poly(p: np.ndarray, d: float, y_end: float) -> np.ndarray:
    """Quadratic of the curve `d` metres to the left of `p`, measured along its normals."""
    y = np.linspace(-1.0, y_end, 24)
    moved = offset_path(np.stack([y, np.polyval(p, y)], 1), d)
    return np.polyfit(moved[:, 0], moved[:, 1], 2)


class LanePlanner:
    GATE, MIN_CELLS, Y_FIT = 0.8, 25, 22.0
    MAX_NAV_ERROR = 1.3  # ~3 sigma of the navigation error; a bigger correction means we follow a wrong line
    LOST_AFTER = 0.5  # s without confirmation before searching the full range
    MAX_SLOPE = 0.08  # markings that converge on the route faster than this belong to a merge or junction
    MAX_BEND = 0.01  # same for the quadratic term, i.e. 0.02 1/m of curvature
    WIDTH_TOLERANCE = 0.5
    NAV_SIGMA, NAV_TAU = 0.45, 20.0  # how large the navigation error is and how fast it drifts
    QUAD_ERROR = 0.08  # m; the fit ends where a quadratic can no longer describe the expected path
    MAX_EXIT_ERROR, R_EXIT = 1.6, 0.15  # just under half a lane, so the neighbouring lane cannot match; variance [m^2]
    R_BOTH, R_ONE = 0.04, 0.30  # measurement variance [m^2]; one marking alone may be the wrong one

    def __init__(self, start_offset: float):
        self.a0 = start_offset  # lateral shift from the navigation route to our lane centre
        self.shift, self.cov = np.zeros(2), np.eye(2) * self.NAV_SIGMA**2  # position correction in the ego frame [m]
        self.b = 0.0  # heading correction
        self.age = 0.0  # seconds since markings last confirmed the estimate

    def _path(self, route: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.b), np.sin(self.b)
        return offset_path(route @ np.array([[c, s], [-s, c]]) + self.shift, self.a0)

    @staticmethod
    def _normal(path: np.ndarray) -> np.ndarray:
        """Unit vector to the left of the path where the car is."""
        i = int(np.clip(np.argmin(np.hypot(*path.T)), 1, len(path) - 2))
        t = path[i + 1] - path[i - 1]
        return np.array([-t[1], t[0]]) / max(float(np.hypot(*t)), 1e-6)

    @staticmethod
    def _as_poly(path: np.ndarray, y_fit: float) -> tuple[np.ndarray, float] | None:
        """Quadratic of a path over the part where it can still be written as x(y)."""
        y, x = path[:, 0] - FRONT, path[:, 1]
        i = int(np.argmin(np.hypot(path[:, 0], x)))
        turned = np.abs(np.arctan2(np.gradient(x), np.gradient(y))) > 0.6
        stop = i + int(np.argmax(turned[i:])) if turned[i:].any() else len(y)
        k = np.arange(max(i, 0), stop)
        k = k[y[k] < y_fit]
        # A straight followed by a tight bend is no quadratic. Forcing one onto it bends the near end, where the car is.
        while len(k) >= 6:
            p = np.polyfit(y[k], x[k], 2)
            if np.abs(np.polyval(p, y[k]) - x[k]).max() < LanePlanner.QUAD_ERROR:
                return p, float(y[k].max())
            k = k[:-1]
        return None

    def update(self, mask: np.ndarray | None, route: np.ndarray, yaw_rate: float = 0.0) -> LaneEstimate:
        self.age += C.DT
        c, s = np.cos(yaw_rate * C.DT), np.sin(yaw_rate * C.DT)
        turn = np.array([[c, s], [-s, c]])  # the car turned, so a shift fixed to the ground turns the other way
        self.shift, self.cov = turn @ self.shift, turn @ self.cov @ turn.T
        k = C.DT / self.NAV_TAU  # without evidence, drift back to the navigation route and grow uncertain
        self.shift = (1 - k) * self.shift
        self.cov = self.cov + 2 * k * (np.eye(2) * self.NAV_SIGMA**2 - self.cov)
        path = self._path(route)
        if mask is None:
            return LaneEstimate(path)
        est = LaneEstimate(path, bev=warp_to_bev(mask))
        if self._see_exit(est.bev, path):
            path = est.trajectory = self._path(route)
        prior = self._as_poly(path, self.Y_FIT)
        if prior is None or prior[1] < 6:
            return est
        p0, y_end = prior
        y, x = bev_points(est.bev, C.LANE_LINE, y_end)
        half = C.LANE_WIDTH / 2
        if self.age > self.LOST_AFTER:
            self._acquire(y, x, p0, y_end, self._normal(path))
            path = est.trajectory = self._path(route)
            prior = self._as_poly(path, self.Y_FIT)
            if prior is None:
                return est
            p0, y_end = prior
        priors = shift_poly(p0, half, y_end), shift_poly(p0, -half, y_end)
        left, right = (f if f and abs(f.b - q[1]) < self.MAX_SLOPE and abs(f.a - q[0]) < self.MAX_BEND else None
                       for q in priors for f in [fit_boundary(y, x, q)])
        if left and right:
            q = np.array([2.0, min(left.y_max, right.y_max)])
            slope = (left.a + right.a) * q + (left.b + right.b) / 2
            width = (left.x(q) - right.x(q)) / np.sqrt(1 + slope**2)
            if np.abs(width - C.LANE_WIDTH).max() > self.WIDTH_TOLERANCE:
                return est  # not a lane of constant width: merge, split or a wrong line
            centre = LanePoly((left.a + right.a) / 2, (left.b + right.b) / 2, (left.c + right.c) / 2,
                              max(left.y_max, right.y_max))
        elif left or right:
            f, sign = (left, -1) if left else (right, 1)
            centre = LanePoly(*map(float, shift_poly(np.array([f.a, f.b, f.c]), sign * half, f.y_max)), f.y_max)
        else:
            return est
        both = left is not None and right is not None
        ys = np.linspace(0.0, max(centre.y_max, 6.0), 12)
        db, da = np.polyfit(ys + FRONT, centre.x(ys) - np.polyval(p0, ys), 1)
        # A single line far from where we expect one is not enough to move the lane, except when
        # re-acquiring it after a junction, where the held estimate is itself uncertain.
        if not both and abs(da) > (0.4 if self.age < 2.0 else self.GATE):
            return est
        # Markings beside the car measure the shift across the road only. The part along the road stays uncertain.
        n = self._normal(path)
        gain = self.cov @ n / (n @ self.cov @ n + (self.R_BOTH if both else self.R_ONE))
        shift = self.shift + gain * float(np.clip(da, -0.5, 0.5))
        if abs(shift @ n) > self.MAX_NAV_ERROR:
            return est  # implausible, so do not count it as a confirmation either
        self.shift, self.cov = shift, self.cov - np.outer(gain, n @ self.cov)
        self.b = float(np.clip(self.b + 0.2 * np.clip(db, -0.05, 0.05), -0.05, 0.05))
        self.age = 0.0
        est.left, est.right, est.centre = left, right, centre
        est.source = "both" if both else "left" if left else "right"
        est.trajectory = self._blend(self._path(route), centre, 0.6 if both else 0.3)
        return est

    def _acquire(self, y: np.ndarray, x: np.ndarray, p0: np.ndarray, y_end: float, n: np.ndarray) -> None:
        """Lane lost, or never found: the markings may lie outside the normal search gate.

        Slide the lane sideways over the whole range the navigation error allows and jump to the position where markings
        appear on both sides. The range is under half a lane, so the neighbouring lane cannot be mistaken for ours.
        """
        near = y < 15
        y, x = y[near], x[near]

        def support(d: float) -> float:
            hit = [np.abs(x - np.polyval(shift_poly(p0, d + side * C.LANE_WIDTH / 2, y_end), y)) < 0.2
                   for side in (-1, 1)]
            # Length of road with paint, not number of cells: a thick solid line must not outvote a dashed one.
            return min(len(np.unique((y[h] / 0.5).astype(int))) for h in hit)

        now = float(self.shift @ n)
        shifts = np.arange(-self.MAX_NAV_ERROR - now, self.MAX_NAV_ERROR - now + 1e-6, 0.1)
        score = np.array([support(d) for d in shifts])
        if score.max() >= 4:  # at least 2 m of paint on each side
            self.shift = self.shift + float(shifts[score == score.max()].mean()) * n
            known = self.cov @ n / (n @ self.cov @ n + self.NAV_SIGMA**2 / 4)
            self.cov = self.cov - np.outer(known, n @ self.cov)

    def _see_exit(self, bev: np.ndarray, path: np.ndarray) -> bool:
        """In a turn, use the markings of the road we are turning into.

        Their direction differs from ours, so they measure the part of the position error that the markings before the
        turn could not show, and that would become a sideways error after it. The edges of our own lane are often outside
        the camera image at this point. All lines of a road are whole lane widths apart, so any of them will do.
        """
        i = int(np.argmin(np.hypot(*path.T)))
        d = np.diff(path[i:], axis=0)
        h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        bend = np.flatnonzero(np.abs(np.diff(h)) > 0.03 * np.linalg.norm(d[1:], axis=1))
        bend = bend[bend < 30]
        if not len(bend):
            return False
        # End of the first bend: the last curved step before at least 6 m of straight road.
        gap = np.flatnonzero(np.diff(bend) > 6)
        out = i + int(bend[gap[0]] if len(gap) else bend[-1]) + 2
        end = min(out + 12, len(path) - 1)
        if end - out < 6:
            return False
        t = path[end] - path[out]
        n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
        if n[0] ** 2 < np.sin(np.radians(15)) ** 2:  # parallel to us: the normal lane fit covers it
            return False
        y, x = bev_points(bev, C.LANE_LINE, 40.0)
        rel = np.stack([y + FRONT, x], 1) - path[out]
        s, lat = rel @ t / np.linalg.norm(t), rel @ n
        ok = (s > 0) & (s < np.linalg.norm(t)) & (np.abs(lat) < 3 * C.LANE_WIDTH)
        s, lat = (s[ok] / 0.5).astype(int), lat[ok]
        now = float(self.shift @ n)
        shifts = np.arange(-self.MAX_EXIT_ERROR - now, self.MAX_EXIT_ERROR - now + 1e-6, 0.1)

        def paint(e: float) -> int:
            """Half metres of line that agree with the lane being `e` metres further left."""
            line, off = np.divmod(lat - e, C.LANE_WIDTH)
            hit = np.abs(off - C.LANE_WIDTH / 2) < 0.2
            return len(np.unique(s[hit] + 1000 * line[hit]))

        score = np.array([paint(e) for e in shifts])
        if score.max() < 6:  # 3 m of paint in total
            return False
        best = shifts[score == score.max()]
        best = best[np.abs(best - best[np.abs(best).argmin()]) < 0.35]
        gain = self.cov @ n / (n @ self.cov @ n + self.R_EXIT)
        self.shift = self.shift + gain * float(np.clip(best.mean(), -0.5, 0.5))
        self.cov = self.cov - np.outer(gain, n @ self.cov)
        return True

    @staticmethod
    def _blend(path: np.ndarray, centre: LanePoly, weight: float) -> np.ndarray:
        """Follow the fitted centreline where markings support it and fade into the filtered route beyond."""
        out, y = path.copy(), path[:, 0] - FRONT
        end = min(centre.y_max, LanePlanner.Y_FIT)
        w = weight * np.clip((end + 5 - y) / 5, 0, 1) * (y > -FRONT)
        near = np.abs(centre.x(y) - path[:, 1]) < 1.0  # a tight bend leaves the quadratic's valid range
        w = w * np.minimum.accumulate(np.where(y > -FRONT, near, True))
        out[:, 1] += w * (centre.x(y) - path[:, 1])
        return out
