"""CARLA sensor data -> the formats the stack already uses. Pure numpy, no CARLA import.

CARLA is left-handed (y to the right, clockwise yaw, degrees). The stack is right-handed (y to the left), so y and yaw
change sign here and nowhere else.
"""
import cv2
import numpy as np

from .. import config as C

ROADS, ROAD_LINES = 1, 24
OBSTACLE_TAGS = (12, 13, 14, 15, 16, 18, 19)  # pedestrian, rider, car, truck, bus, motorcycle, bicycle
_LABEL = np.zeros(256, np.uint8)  # everything not listed is background
_LABEL[ROADS], _LABEL[ROAD_LINES], _LABEL[list(OBSTACLE_TAGS)] = C.DRIVABLE, C.LANE_LINE, C.OBSTACLE

SEMANTIC_POINT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("cos", "<f4"), ("id", "<u4"), ("tag", "<u4")])
Z_MIN, Z_MAX = 0.3, 2.5  # height above the road in which a lidar point counts as an obstacle [m]


def to_rgb(raw, w: int, h: int) -> np.ndarray:
    return np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., 2::-1].copy()


def to_bgr(raw, w: int, h: int) -> np.ndarray:
    return np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., :3].copy()


def to_label(raw, w: int, h: int) -> np.ndarray:
    """The semantic camera stores the tag in the red channel."""
    return _LABEL[np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., 2]]


def fill_road_plates(label: np.ndarray, max_share: float = 0.06) -> np.ndarray:
    """Metal plates and manhole covers carry CARLA's tag for street furniture. They lie flat in the road and are safe to
    drive over, so background patches surrounded by road become road."""
    n, part, stats, _ = cv2.connectedComponentsWithStats((label == C.BACKGROUND).astype(np.uint8), connectivity=4)
    out = label.copy()
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area > max_share * label.size or y < 0.52 * label.shape[0]:
            continue
        if (x == 0 or x + w == label.shape[1]) and h > 0.1 * label.shape[0]:
            continue  # cut off by the side of the image and too tall for a plate: could be pavement
        spot = part == k
        rim = cv2.dilate(spot.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~spot
        if np.isin(label[rim], (C.DRIVABLE, C.LANE_LINE)).mean() > 0.95:
            out[spot] = C.DRIVABLE
    return out


def to_depth(raw, w: int, h: int) -> np.ndarray:
    """-> metres along the optical axis."""
    b, g, r = np.moveaxis(np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., :3].astype(np.float32), 2, 0)
    return (r + g * 256 + b * 65536) / (256**3 - 1) * 1000.0


def to_scan(raw, height: float) -> np.ndarray:
    """Semantic 3D lidar mounted `height` above the road at the vehicle centre -> the 2D scan the stack expects.

    Only points on road users are kept. MetaDrive's lidar returns nothing but vehicles and traffic objects either, and
    the prediction logic was tuned on such scans. A real lidar needs an object detector for this step.
    """
    p = np.frombuffer(raw, SEMANTIC_POINT)
    z = p["z"] + height
    x, y = p["x"], -p["y"]
    own = (np.abs(x) < C.EGO_LENGTH / 2 + 0.1) & (np.abs(y) < C.EGO_WIDTH / 2 + 0.1)
    keep = np.isin(p["tag"], OBSTACLE_TAGS) & (z > Z_MIN) & (z < Z_MAX) & ~own
    x, y = x[keep], y[keep]
    ray = np.round(np.arctan2(y, x) / (2 * np.pi) * C.LIDAR_RAYS).astype(int) % C.LIDAR_RAYS
    scan = np.full(C.LIDAR_RAYS, C.LIDAR_RANGE, np.float32)
    np.minimum.at(scan, ray, np.hypot(x, y).astype(np.float32))
    return scan


def pose(x: float, y: float, yaw_deg: float) -> tuple[np.ndarray, float]:
    return np.array([x, -y]), -float(np.radians(yaw_deg))
