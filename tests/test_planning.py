"""BEV projection, polynomial lane fit and trajectory."""
import numpy as np
import pytest
from synthetic import STRAIGHT, scene

from adpipe import config as C
from adpipe.planning.bev import CELL_X, CELL_Y, FRONT, UNSEEN, bev_points, warp_to_bev
from adpipe.planning.geometry import GROUND_X, GROUND_Y, curvature_profile, offset_path, path_coords, pixel_of
from adpipe.planning.lane import LanePlanner


def bend_route(k, length=60.0):
    s = np.arange(-8.0, length)
    return np.stack([np.sin(k * s) / k, (1 - np.cos(k * s)) / k], 1)


def bend_mask(k, offset=0.0, sides=(-1, 1)):
    """Road image with markings half a lane beside an arc of curvature k."""
    ground = np.stack([np.nan_to_num(GROUND_X.ravel(), posinf=1e3), np.nan_to_num(GROUND_Y.ravel(), nan=1e3)], 1)
    near = (np.abs(ground) < 60).all(1)
    m = np.full(C.H * C.W, C.BACKGROUND, np.uint8)
    lat = path_coords(ground[near], bend_route(k))[1]
    cls = np.where(np.abs(lat) < 8, C.DRIVABLE, C.BACKGROUND)
    for side in sides:
        cls[np.abs(lat - offset - side * C.LANE_WIDTH / 2) < 0.1] = C.LANE_LINE
    m[near] = cls
    return m.reshape(C.H, C.W)


def test_projection_roundtrip():
    for u, v in ((10, 120), (160, 150), (300, 190)):
        assert pixel_of(GROUND_X[v, u], GROUND_Y[v, u]) == pytest.approx((u, v), abs=1e-6)


def test_path_sign_convention_left_is_positive():
    _, lat = path_coords(np.array([[5.0, 1.0], [5.0, -2.0]]), STRAIGHT)
    assert lat == pytest.approx([1.0, -2.0])
    assert offset_path(STRAIGHT, 1.5)[:, 1] == pytest.approx(np.full(len(STRAIGHT), 1.5))


def test_bev_is_metric_and_starts_at_the_front_bumper():
    bev = warp_to_bev(scene(lane_offset=0.0))
    y, x = bev_points(bev, C.LANE_LINE, 20.0)
    assert np.abs(np.abs(x) - C.LANE_WIDTH / 2).max() < 0.35  # both markings at +-1.75 m, up to pixel size
    u, v = pixel_of(12.0 + FRONT, 3.0)
    img = np.zeros((C.H, C.W), np.uint8)
    img[int(v) - 1:int(v) + 2, int(u) - 1:int(u) + 2] = C.OBSTACLE
    r, c = np.nonzero(warp_to_bev(img) == C.OBSTACLE)
    assert CELL_Y[r].mean() == pytest.approx(12.0, abs=0.4) and CELL_X[c].mean() == pytest.approx(3.0, abs=0.15)
    assert (warp_to_bev(img)[-1, [0, -1]] == UNSEEN).all()  # beside the bumper is outside the camera image


@pytest.mark.parametrize("k", [-0.04, -0.02, 0.01, 0.03])
def test_polynomials_recover_curvature_and_lane_width(k):
    p = LanePlanner(0.0)
    est = p.update(bend_mask(k), bend_route(k))
    assert est.source == "both"
    assert est.centre.curvature(5.0) == pytest.approx(k, abs=0.006)
    assert est.centre.x(-FRONT) == pytest.approx(0.0, abs=0.35)
    assert est.left.x(5.0) - est.right.x(5.0) == pytest.approx(C.LANE_WIDTH, abs=0.4)


def test_curvature_comes_from_the_markings_not_from_the_route():
    p = LanePlanner(0.0)
    est = p.update(bend_mask(0.012), STRAIGHT)  # navigation wrongly claims a straight road
    assert est.source == "both" and est.centre.curvature(5.0) == pytest.approx(0.012, abs=0.005)


@pytest.mark.parametrize("err", [-0.7, -0.3, 0.4, 0.7])
def test_planner_removes_navigation_error(err):
    p = LanePlanner(0.0)
    for _ in range(40):
        est = p.update(scene(lane_offset=err), STRAIGHT)
    t = est.trajectory
    assert np.interp(10, t[:, 0], t[:, 1]) == pytest.approx(err, abs=0.08)
    assert p.age == 0


def test_planner_falls_back_to_route_without_markings():
    p = LanePlanner(0.5)
    for _ in range(20):
        est = p.update(np.full((C.H, C.W), C.DRIVABLE, np.uint8), STRAIGHT)
    assert est.source == "navigation" and not p.shift.any() and p.age == pytest.approx(2.0)
    assert p.update(None, STRAIGHT).bev is None


@pytest.mark.parametrize("slope", [-0.15, 0.15])
def test_planner_is_not_dragged_away_by_diverging_markings(slope):
    """Regression: at a junction the tracker once followed a fanning line 2.3 m sideways."""
    p = LanePlanner(0.0)
    m = np.full((C.H, C.W), C.DRIVABLE, np.uint8)
    m[np.abs(GROUND_Y - C.LANE_WIDTH / 2 - slope * (GROUND_X - 4)) < 0.1] = C.LANE_LINE
    for _ in range(80):
        p.update(m, STRAIGHT)
    assert abs(p.shift[1]) < 0.5


def test_curvature_profile_measures_distance_from_the_car():
    s = np.arange(-8.0, 20.0)
    bend = bend_route(0.05, 30.0)[8:] + [20.0, 0.0]  # straight for 20 m, then R = 20 m
    q, k = curvature_profile(np.vstack([np.stack([s, 0 * s], 1), bend]), 45.0)
    assert k[q < 15].max() < 0.005 and k[q > 24].max() == pytest.approx(0.05, abs=0.01)


@pytest.mark.parametrize("err", [-1.2, 1.1])
def test_planner_acquires_the_lane_when_navigation_starts_far_off(err):
    """Regression: with a large initial error the planner ignored clearly visible markings for the whole drive."""
    p = LanePlanner(0.0)
    for _ in range(40):
        est = p.update(scene(lane_offset=err), STRAIGHT)
    assert np.interp(10, *est.trajectory.T) == pytest.approx(err, abs=0.1) and p.age == 0


def junction_route(radius=10.0, straight=20.0, after=30.0):
    """Straight, 90 degree right turn, straight. The car starts at the origin."""
    a = np.arange(0.0, np.pi / 2, 1 / radius)
    arc = np.stack([straight + radius * np.sin(a), radius * (np.cos(a) - 1)], 1)
    out = np.arange(0.0, after)
    return np.vstack([np.stack([np.arange(-8.0, straight), np.zeros(int(straight) + 8)], 1), arc,
                      np.stack([np.full(len(out), straight + radius), -radius - out], 1)])


def paint(route, lines, first=-99.0, last=99.0):
    """Mask with lines at the given lateral offsets of `route`, between two distances along it."""
    ground = np.stack([np.nan_to_num(GROUND_X.ravel(), posinf=1e3), np.nan_to_num(GROUND_Y.ravel(), nan=1e3)], 1)
    near = (np.abs(ground) < 45).all(1)
    m = np.full(C.H * C.W, C.DRIVABLE, np.uint8)
    s, lat = path_coords(ground[near], route)
    hit = np.min([np.abs(lat - d) for d in lines], axis=0) < 0.12
    m[np.flatnonzero(near)[hit & (s > first) & (s < last)]] = C.LANE_LINE
    return m.reshape(C.H, C.W)


@pytest.mark.parametrize("straight", [10.0, 14.0, 18.0])
def test_tight_bend_ahead_does_not_bend_the_lane_beside_the_car(straight):
    """Regression: a kerb curving away before a T-junction pulled the estimate 0.5 m off while the car was centred."""
    p, route = LanePlanner(0.0), junction_route(straight=straight)
    m = paint(route, (-1.75, 1.75))
    for _ in range(15):
        t = p.update(m, route).trajectory
    assert abs(np.interp(0.0, *t[:12].T)) < 0.12 and abs(p.shift[1]) < 0.12


def test_position_correction_stays_fixed_to_the_ground_in_a_turn():
    """Regression: a sideways correction was still applied sideways after a 90 degree turn."""
    p = LanePlanner(0.0)
    for _ in range(40):
        p.update(scene(lane_offset=0.6), STRAIGHT)
    before = p.shift.copy()
    for _ in range(20):  # 90 degrees to the right in 2 s
        p.update(None, STRAIGHT, yaw_rate=-np.pi / 4)
    assert before[1] == pytest.approx(0.6, abs=0.1) and abs(p.shift[1]) < 0.05
    assert p.shift[0] == pytest.approx(-0.6, abs=0.12)


@pytest.mark.parametrize("err", [-1.2, 0.0, 1.2])
def test_exit_road_markings_correct_the_error_along_the_old_road(err):
    """Half-way through the turn only the far lines of the exit road are visible, not the edges of our lane."""
    h, full = np.radians(45), junction_route(straight=0.0)
    here = np.array([10 * np.sin(h), 10 * (np.cos(h) - 1)])
    true = (full - here) @ np.array([[np.cos(-h), -np.sin(-h)], [np.sin(-h), np.cos(-h)]])
    n = np.array([np.cos(h), np.sin(h)])  # sideways on the exit road, seen from the car
    p, m = LanePlanner(0.0), paint(true, (1.75, 5.25, 8.75), first=8.0)
    for _ in range(12):
        p.update(m, true - err * n)
    assert p.shift @ n == pytest.approx(err, abs=0.25)
