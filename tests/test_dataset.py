"""Checks on the recorded data itself. Skipped if the dataset has not been collected."""
import json

import cv2
import numpy as np
import pytest

from adpipe import config as C
from adpipe.planning.geometry import GROUND_X

SPLITS = {"train", "val", "test"}  # "dev" and "benchmark" maps are recorded separately
METAS = [(p.parent, json.loads(p.read_text())) for p in sorted(C.DATA.glob("*/meta.json"))]
pytestmark = pytest.mark.skipif(not METAS, reason="no dataset")


def read(d, i, kind):
    return cv2.imread(str(d / f"{i:04d}_{kind}.png"), cv2.IMREAD_UNCHANGED)


def test_at_least_50_maps_and_no_map_in_two_splits():
    assert len(METAS) >= 50
    assert len({(m["family"], m["seed"]) for _, m in METAS}) == len(METAS)
    assert {m["split"] for _, m in METAS} >= SPLITS
    for fam in C.FAMILIES:
        assert {m["split"] for _, m in METAS if m["family"] == fam} >= SPLITS


def test_every_frame_has_all_modalities():
    for d, m in METAS:
        n = len(m["frames"])
        assert np.load(d / "lidar.npy").shape == (n, C.LIDAR_RAYS)
        for kind in ("rgb", "label", "depth"):
            assert len(list(d.glob(f"*_{kind}.png"))) == n


def test_sky_is_not_labelled_as_lane_line():
    for d, m in METAS:
        label, depth = read(d, 25, "label"), read(d, 25, "depth") / 100
        assert (label[depth > 0.95 * C.FAR] == C.BACKGROUND).all()
        assert (label == C.LANE_LINE).mean() < 0.08


def test_rgb_and_labels_are_from_the_same_instant():
    """Obstacle outlines must coincide with RGB edges better at the same index than one frame off."""
    score = {-1: [], 0: [], 1: []}
    for d, m in METAS[::4]:
        for i in range(10, len(m["frames"]) - 1, 20):
            g = cv2.cvtColor(read(d, i, "rgb"), cv2.COLOR_BGR2GRAY).astype(float)
            e = np.abs(cv2.Sobel(g, 6, 1, 0)) + np.abs(cv2.Sobel(g, 6, 0, 1))
            rim = {k: cv2.morphologyEx((read(d, i + k, "label") == C.OBSTACLE).astype(np.uint8),
                                       cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0 for k in score}
            if min(r.sum() for r in rim.values()) > 30:
                for k in score:
                    score[k].append(e[rim[k]].mean() / e.mean())
    s = {k: np.mean(v) for k, v in score.items()}
    assert s[0] > 1.15 * max(s[-1], s[1])


def test_flat_ground_projection_matches_depth_camera():
    err = []
    p = np.radians(-C.CAM_PITCH_DEG)
    ty = ((np.arange(C.H) + 0.5 - C.H / 2) / (C.W / 2 / np.tan(np.radians(C.FOV_X_DEG / 2))))[:, None]
    for d, m in METAS:
        depth, road = read(d, 25, "depth") / 100, read(d, 25, "label") == C.DRIVABLE
        fwd = depth * (np.cos(p) - ty * np.sin(p)) + C.CAM_POS[1]
        ok = road & (GROUND_X < 20)
        err.append(np.median(np.abs(fwd - GROUND_X)[ok] / fwd[ok]))
    assert np.median(err) < 0.05


def test_painted_markings_near_the_car_are_labelled():
    """Regression: MetaDrive's semantic shader used to label many clearly visible dashes as plain road."""
    paint = labelled = 0
    for d, m in METAS:
        for i in range(0, len(m["frames"]), 25):
            rgb, label = read(d, i, "rgb").astype(int), read(d, i, "label")
            grey = rgb.mean(2)
            bright = grey - cv2.medianBlur(grey.astype(np.uint8), 31).astype(int) > 22
            white = bright & (np.ptp(rgb, 2) < 25) & (GROUND_X < 14) & np.isin(label, (C.DRIVABLE, C.LANE_LINE))
            white = cv2.erode(white.astype(np.uint8), np.ones((2, 2))) > 0  # ignore blended edge pixels
            paint, labelled = paint + white.sum(), labelled + (white & (label == C.LANE_LINE)).sum()
    assert paint > 1000 and labelled / paint > 0.97
