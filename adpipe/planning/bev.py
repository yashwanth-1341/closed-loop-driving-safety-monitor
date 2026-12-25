"""Inverse perspective mapping: camera mask -> top-down grid in metres.

Grid frame: y = metres ahead of the FRONT BUMPER, x = metres to the LEFT of the car's centre line.
Row 0 is the far edge and column 0 the left edge, so the grid displays the way a driver sees the road.
Assumes a flat road, which holds in MetaDrive; hills would need a pitch or height estimate.
"""
import cv2
import numpy as np

from .. import config as C
from .geometry import pixel_of

FRONT = C.EGO_LENGTH / 2  # vehicle centre -> front bumper
Y_MAX, X_MAX, RES = 40.0, 10.0, 0.1  # 40 m ahead, 10 m to each side, 10 cm cells
ROWS, COLS = int(Y_MAX / RES), int(2 * X_MAX / RES)
UNSEEN = 255  # cells outside the camera image

CELL_Y = Y_MAX - (np.arange(ROWS) + 0.5) * RES
CELL_X = X_MAX - (np.arange(COLS) + 0.5) * RES


def _homography() -> np.ndarray:
    """Maps BEV (column, row) to image (u, v). Four ground points fix it completely."""
    cells = np.float32([[0, 0], [COLS - 1, 0], [0, ROWS - 1], [COLS - 1, ROWS - 1]])
    image = np.float32([pixel_of(CELL_Y[int(r)] + FRONT, CELL_X[int(c)]) for c, r in cells])
    return cv2.getPerspectiveTransform(cells, image)


BEV_TO_IMAGE = _homography()


def warp_to_bev(mask: np.ndarray) -> np.ndarray:
    """(H, W) class mask -> (ROWS, COLS) class grid. Nearest neighbour, because class ids cannot be averaged."""
    return cv2.warpPerspective(mask, BEV_TO_IMAGE, (COLS, ROWS), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=UNSEEN)


def bev_points(bev: np.ndarray, cls: int, y_max: float = Y_MAX) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates (y ahead, x left) in metres of all cells of one class."""
    r, c = np.nonzero(bev[CELL_Y <= y_max] == cls)
    return CELL_Y[CELL_Y <= y_max][r], CELL_X[c]


def to_cell(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Metres -> fractional (column, row), for drawing."""
    return (X_MAX - np.asarray(x)) / RES - 0.5, (Y_MAX - np.asarray(y)) / RES - 0.5
