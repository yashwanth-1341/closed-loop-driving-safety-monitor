"""What one capture returns, whichever simulator it comes from."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    rgb: np.ndarray  # (H, W, 3) uint8, RGB order
    lidar: np.ndarray  # (LIDAR_RAYS,) metres; ray 0 = straight ahead, counter-clockwise
    label: np.ndarray | None = None  # (H, W) uint8 class ids
    depth: np.ndarray | None = None  # (H, W) float32 metres along the optical axis
