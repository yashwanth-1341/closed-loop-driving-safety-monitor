"""Sensor and network faults injected into closed-loop drives."""
import numpy as np

from .. import config as C

FAULTS = ("none", "camera_lost", "camera_blackout", "camera_freeze", "camera_noise", "camera_glare", "perception_hang",
          "perception_misses_vehicles", "lidar_lost", "lidar_blind")
FAULT_STEP = 60  # faults start at t = 6 s and stay until the end

_v, _u = np.mgrid[:C.H, :C.W]
_d = np.hypot((_u - C.W / 2) / 160, (_v - 85) / 96)
_SPOT = (0.55 + 0.9 * np.exp(-(_d / 0.7) ** 2))[..., None]


def glare_mask(strength: float = 1.1) -> np.ndarray:
    """(H, W, 1) share of every pixel that is washed out to white."""
    return np.clip(strength * _SPOT, 0, 0.97)


def glare(rgb: np.ndarray, strength: float = 1.1) -> np.ndarray:
    """Low sun ahead: a bright spot near the horizon plus a veil over the whole image."""
    a = glare_mask(strength)
    return (rgb * (1 - a) + 255 * a).astype(np.uint8)


def inject(fault: str, rgb, lidar, last_rgb, rng):
    if fault == "camera_lost":
        rgb = None
    elif fault == "camera_blackout":
        rgb = np.zeros_like(rgb)
    elif fault == "camera_freeze" and last_rgb is not None:
        rgb = last_rgb
    elif fault == "camera_noise":
        rgb = np.clip(rgb + rng.normal(0, 90, rgb.shape), 0, 255).astype(np.uint8)
    elif fault == "camera_glare":
        rgb = glare(rgb)
    elif fault == "lidar_lost":
        lidar = None
    elif fault == "lidar_blind":
        lidar = np.full_like(lidar, C.LIDAR_RANGE)
    return rgb, lidar
