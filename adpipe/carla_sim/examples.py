"""Picture sheet of the CARLA training data: one row per road type, one column per weather, labels drawn on top.

    ADPIPE_PROFILE=carla python -m adpipe.carla_sim.examples docs/carla_training_examples.jpg
"""
import json
import sys

import cv2
import numpy as np

from .. import config as K
from .collect import SPLIT

ROADS = [("City centre", "Town10HD_Opt"), ("City", "Town03_Opt"), ("Highway", "Town06_Opt"),
         ("Small town", "Town01_Opt"), ("Countryside", "Town07_Opt")]
WEATHERS = [("Noon", "noon"), ("Afternoon", "afternoon"), ("Overcast", "overcast"), ("Sunset", "sunset"),
            ("Rain, day", "rain_day"), ("Rain, dusk", "rain_dusk"), ("Wet night", "wet_night"), ("Fog", "fog")]
COLOURS = np.array([[0, 0, 0], [200, 140, 60], [70, 215, 255], [72, 82, 240]], np.uint8)  # BGR: road, lane, vehicle
CELL_W, SIDE, HEAD = K.W, 150, 40


def pick(folder):
    """The frame that shows the most: vehicles and lane markings both in view, without one car filling the image."""
    best, best_score = None, -1.0
    for path in sorted(folder.glob("*_label.png")):
        share = np.bincount(cv2.imread(str(path), 0).ravel(), minlength=4) / (K.W * K.H)
        score = min(share[1], 0.25) + 6 * min(share[2], 0.02) + 3 * min(share[3], 0.05) - max(0.0, share[3] - 0.15)
        if score > best_score:
            best, best_score = path, score
    return best


def cell(label_path):
    label = cv2.imread(str(label_path), 0)
    rgb = cv2.imread(str(label_path).replace("_label", "_rgb"))
    mixed = np.where(label[..., None] > 0, 0.6 * rgb + 0.4 * COLOURS[label], rgb).astype(np.uint8)
    return cv2.resize(mixed, (CELL_W, CELL_W * K.H // K.W), interpolation=cv2.INTER_AREA)


def text(image, words, x, y, scale=0.55, colour=(235, 235, 235)):
    cv2.putText(image, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def sheet():
    height = CELL_W * K.H // K.W
    page = np.full((HEAD + len(ROADS) * height, SIDE + len(WEATHERS) * CELL_W, 3), 24, np.uint8)
    for c, (name, _) in enumerate(WEATHERS):
        text(page, name, SIDE + c * CELL_W + 10, 27)
    for r, (name, town) in enumerate(ROADS):
        top = HEAD + r * height
        text(page, name, 10, top + height // 2)
        text(page, town.removesuffix("_Opt"), 10, top + height // 2 + 24, 0.45, (160, 160, 160))
        for c, (_, weather) in enumerate(WEATHERS):
            folder = K.DATA / f"{town}_{weather}"
            if not (folder / "meta.json").exists():
                print("not recorded yet:", folder.name)
                continue
            split = json.loads((folder / "meta.json").read_text())["split"]
            assert split == SPLIT[town] == "train", f"{folder.name} is {split}, not training data"
            page[top:top + height, SIDE + c * CELL_W:SIDE + (c + 1) * CELL_W] = cell(pick(folder))
    return page


if __name__ == "__main__":
    cv2.imwrite(sys.argv[1], sheet(), [cv2.IMWRITE_JPEG_QUALITY, 88])
