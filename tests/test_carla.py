"""CARLA conversions. The route tests need the CARLA client and road network files (ADPIPE_XODR=folder), not a server."""
import os
from pathlib import Path

import numpy as np
import pytest

from adpipe import config as C
from adpipe.carla_sim import frames as F


def test_labels_follow_carla_tags():
    raw = np.zeros((1, 6, 4), np.uint8)
    raw[0, :, 2] = [1, 24, 14, 12, 2, 11]  # road, line, car, pedestrian, pavement, sky
    assert F.to_label(raw.tobytes(), 6, 1)[0].tolist() == [C.DRIVABLE, C.LANE_LINE, C.OBSTACLE, C.OBSTACLE, 0, 0]


def test_plates_in_the_road_are_road_but_pavement_is_not():
    a = np.full((C.H, C.W), C.DRIVABLE, np.uint8)
    a[:100], a[150:160, 90:220], a[110:, 280:] = 0, 0, 0  # sky, plate, pavement at the image edge
    a[140:150, 20:60] = C.OBSTACLE
    b = F.fill_road_plates(a)
    assert (b[150:160, 90:220] == C.DRIVABLE).all() and (b[110:, 280:] == 0).all() and (b[:100] == 0).all()
    assert (b[140:150, 20:60] == C.OBSTACLE).all()


def test_images_and_depth():
    raw = np.uint8([[[10, 20, 30, 255]]]).tobytes()  # BGRA
    assert F.to_rgb(raw, 1, 1)[0, 0].tolist() == [30, 20, 10] and F.to_bgr(raw, 1, 1)[0, 0].tolist() == [10, 20, 30]
    code = round(25.0 / 1000 * (256**3 - 1))
    raw = np.uint8([[[code >> 16, code >> 8 & 255, code & 255, 255]]]).tobytes()
    assert abs(F.to_depth(raw, 1, 1)[0, 0] - 25.0) < 1e-2


def test_scan_is_counter_clockwise_and_ignores_road_and_own_car():
    p = np.array([(10, 0, -1, 1, 1, 14), (0, -5, -1, 1, 2, 14), (6, 0, -1.8, 1, 3, 1), (1, 0, -0.5, 1, 4, 14),
                  (12, 0, -1, 1, 5, 14)], F.SEMANTIC_POINT)
    scan = F.to_scan(p.tobytes(), 1.8)
    assert scan[0] == 10 and scan[C.LIDAR_RAYS // 4] == 5  # CARLA's y = -5 is on the left
    assert (scan < C.LIDAR_RANGE).sum() == 2


def test_pose_flips_handedness():
    p, th = F.pose(3.0, 4.0, 90.0)
    assert p.tolist() == [3.0, -4.0] and np.isclose(th, -np.pi / 2)


XODR = Path(os.environ.get("ADPIPE_XODR", "missing"))


@pytest.mark.skipif(not XODR.exists(), reason="needs road network files")
@pytest.mark.parametrize("town,style,length", [("Town10HD_Opt", "random", 400), ("Town04", "straight", 700),
                                               ("Town05", "random", 400), ("Town03", "random", 400)])
def test_routes_on_real_road_networks(town, style, length):
    carla = pytest.importorskip("carla")
    from adpipe.carla_sim import route as R
    m = carla.Map(town, (XODR / f"{town}.xodr").read_text())
    points = [w.transform for w in m.generate_waypoints(12.0) if not w.is_junction]  # spawn points need a server
    for seed in range(6):
        a, b = (R.line(R.pick(m, points, seed, length, style)[1]) for _ in range(2))
        assert len(a) >= length and (a == b).all()  # same seed, same route
        gaps = np.linalg.norm(np.diff(a, axis=0), axis=1)
        assert gaps.max() < 1.6 and np.median(gaps) > 0.8, (seed, gaps.max(), np.median(gaps))
        assert R.tightest_radius(a) >= 4.5


def test_pedals_reach_the_demanded_acceleration():
    pytest.importorskip("carla")
    from adpipe.carla_sim.world import Pedals
    for strength, drag in ((2.5, 0.3), (6.0, 0.8)):  # cars weaker and stronger than the feed-forward assumes
        ped, v = Pedals(), 5.0
        for _ in range(60):
            t, b = ped(1.0, v)
            v += (t * strength - b * 9 - drag) * C.DT
        assert abs((ped.measured - 1.0)) < 0.2
    ped = Pedals()
    assert ped(-8.0, 8.0)[1] > 0.85 and ped(-1.0, 0.1) == (0.0, 1.0)
