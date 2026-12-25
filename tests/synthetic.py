"""Synthetic masks, lidar scans and images shared by the tests."""
import numpy as np

from adpipe import config as C
from adpipe.perception.segmenter import SegResult
from adpipe.planning.geometry import GROUND_X, GROUND_Y, pixel_of

STRAIGHT = np.stack([np.arange(-8.0, 60.0), np.zeros(68)], 1)
RNG = np.random.default_rng(0)


def scene(lane_offset=0.0, obstacle_x=None):
    """Synthetic mask: road, markings half a lane either side of a centre at `lane_offset`, optional car."""
    m = np.where(np.isfinite(GROUND_X) & (np.abs(np.nan_to_num(GROUND_Y, nan=99)) < 8), C.DRIVABLE, C.BACKGROUND)
    for side in (-1, 1):
        m[np.abs(GROUND_Y - lane_offset - side * C.LANE_WIDTH / 2) < 0.1] = C.LANE_LINE
    if obstacle_x is not None:
        u, v = pixel_of(obstacle_x, 0)
        w, h = int(0.9 * 228 / obstacle_x), int(1.5 * 228 / obstacle_x)  # 1.8 m wide, 1.5 m tall
        m[max(int(v) - h, 0):int(v) + 1, int(u) - w:int(u) + w + 1] = C.OBSTACLE
    return m.astype(np.uint8)


def scan(x=None, half=0.9):
    r = np.full(C.LIDAR_RAYS, C.LIDAR_RANGE, np.float32)
    if x is not None:
        ang = np.arange(C.LIDAR_RAYS) * 2 * np.pi / C.LIDAR_RAYS
        hit = (np.cos(ang) > 0.1) & (np.abs(np.tan(ang) * x) < half)
        r[hit] = x / np.cos(ang[hit])
    return r


def good_rgb():
    img = np.tile(np.linspace(40, 200, C.W)[None, :, None], (C.H, 1, 3))
    return np.clip(img + RNG.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def ok_seg(**k):
    return SegResult(**(dict(mask=scene(), confidence=6.5, latency_ms=10.0) | k))
