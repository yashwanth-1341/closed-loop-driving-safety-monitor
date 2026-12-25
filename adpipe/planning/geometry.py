"""Flat-ground projection and path helpers. Ego frame: x forward, y left, origin at vehicle centre."""
import numpy as np

from .. import config as C

_F = C.W / 2 / np.tan(np.radians(C.FOV_X_DEG / 2))
_P = np.radians(-C.CAM_PITCH_DEG)


def _ground_maps() -> tuple[np.ndarray, np.ndarray]:
    v, u = np.mgrid[:C.H, :C.W].astype(np.float64)
    ty = (v + 0.5 - C.H / 2) / _F
    tx = (u + 0.5 - C.W / 2) / _F
    drop = np.sin(_P) + ty * np.cos(_P)  # metres of descent per metre of optical-axis depth
    with np.errstate(divide="ignore"):
        depth = np.where(drop > 1e-3, C.CAM_HEIGHT / np.maximum(drop, 1e-3), np.inf)
    fwd = depth * (np.cos(_P) - ty * np.sin(_P)) + C.CAM_POS[1]
    return fwd, np.where(np.isfinite(depth), -tx * np.where(np.isfinite(depth), depth, 0), np.nan)


GROUND_X, GROUND_Y = _ground_maps()  # ground point seen by every pixel (inf above the horizon)


def pixel_of(x: float, y: float) -> tuple[float, float]:
    """Ground point -> (u, v) pixel. Inverse of the maps above."""
    dx = x - C.CAM_POS[1]
    depth = dx * np.cos(_P) + C.CAM_HEIGHT * np.sin(_P)
    down = C.CAM_HEIGHT * np.cos(_P) - dx * np.sin(_P)
    return C.W / 2 - 0.5 - _F * y / depth, C.H / 2 - 0.5 + _F * down / depth


def offset_path(path: np.ndarray, d: float) -> np.ndarray:
    """Shift a polyline sideways along its normals; positive d is left."""
    t = np.gradient(path, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    return path + d * np.stack([-t[:, 1], t[:, 0]], 1)


def path_coords(points: np.ndarray, path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points (N,2) -> (distance along the path ahead of the ego, signed lateral offset, left positive).

    Paths may start behind the car, so distance is counted from the ego's own position on the path.
    """
    points = np.vstack([[0.0, 0.0], points])
    seg = np.diff(path, axis=0)
    ln = np.maximum(np.linalg.norm(seg, axis=1), 1e-6)
    s0 = np.concatenate([[0], np.cumsum(ln)[:-1]])
    rel = points[:, None] - path[None, :-1]
    t = np.clip((rel * seg).sum(2) / ln**2, 0, 1)
    d = rel - t[..., None] * seg
    k = (d**2).sum(2).argmin(1)
    i = np.arange(len(points))
    cross = seg[k, 0] * rel[i, k, 1] - seg[k, 1] * rel[i, k, 0]
    s = s0[k] + t[i, k] * ln[k]
    return s[1:] - s[0], (np.sign(cross) * np.sqrt((d[i, k]**2).sum(1)))[1:]


def curvature_profile(path: np.ndarray, length: float, step: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """-> (distance ahead of the ego [m], unsigned curvature [1/m]) sampled every `step` metres."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    s += path_coords(path[:1], path)[0][0]  # distance zero is the ego, not the start of the path
    q = np.arange(0.0, min(s[-1], length), step)
    if len(q) < 3:
        return np.zeros(1), np.zeros(1)
    p = np.stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])], 1)
    h = np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1]))
    return q[1:-1], np.abs(np.diff(h)) / step
