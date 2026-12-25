"""Loads one split into memory as uint8 (about 1 GB for the training split)."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from .. import config as C


def load_split(split: str) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """-> images (N,3,H,W) uint8 RGB, labels (N,H,W) uint8, road family of every frame."""
    items = []
    for meta in sorted(C.DATA.glob("*/meta.json")):
        m = json.loads(meta.read_text())
        if m["split"] == split:
            items += [(meta.parent, i, m["family"]) for i in range(len(m["frames"]))]
    if not items:
        raise FileNotFoundError(f"no '{split}' maps in {C.DATA}; run python -m adpipe.simulation.collect first")

    def read(it):
        d, i, _ = it
        rgb = cv2.imread(str(d / f"{i:04d}_rgb.png"), cv2.IMREAD_COLOR)[..., ::-1]
        return rgb.transpose(2, 0, 1), cv2.imread(str(d / f"{i:04d}_label.png"), cv2.IMREAD_UNCHANGED)

    x = np.empty((len(items), 3, C.H, C.W), np.uint8)
    y = np.empty((len(items), C.H, C.W), np.uint8)
    with ThreadPoolExecutor(8) as ex:
        for k, (a, b) in enumerate(ex.map(read, items)):
            x[k], y[k] = a, b
    return torch.from_numpy(x), torch.from_numpy(y), [f for *_, f in items]
