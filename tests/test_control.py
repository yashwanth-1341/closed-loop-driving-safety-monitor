"""Pure pursuit and curvature-aware speed control."""
import numpy as np
import pytest
from synthetic import STRAIGHT
from test_planning import bend_route

from adpipe import config as C
from adpipe.control.lateral import MAX_STEER, PurePursuit
from adpipe.control.longitudinal import SpeedController, pedal
from adpipe.planning.geometry import offset_path


def test_steers_towards_the_trajectory():
    assert PurePursuit()(offset_path(STRAIGHT, 1.0), 5) > 0
    assert PurePursuit()(offset_path(STRAIGHT, -1.0), 5) < 0
    assert PurePursuit()(STRAIGHT, 5) == pytest.approx(0)


def drive(road, v, steps, start=0.0):
    """Kinematic car: the rear axle moves where the car points. -> steering and distance of the car's centre to the road."""
    c, half, h = PurePursuit(), C.WHEELBASE / 2, 0.0
    rear, steer, dist = np.array([start - half, 0.0]), [], []
    for _ in range(steps):
        fwd = np.array([np.cos(h), np.sin(h)])
        ego = (road - rear - half * fwd) @ np.array([[fwd[0], -fwd[1]], [fwd[1], fwd[0]]])
        if np.linalg.norm(ego[-1]) < 5:
            break
        dist.append(np.linalg.norm(ego, axis=1).min())
        steer.append(c(ego, v) * MAX_STEER)
        h += v * np.tan(steer[-1]) / C.WHEELBASE * C.DT
        rear = rear + v * fwd * C.DT
    return np.array(steer), np.array(dist)


@pytest.mark.parametrize("k", [-0.05, 0.03])
def test_pure_pursuit_settles_on_the_geometric_steering_angle(k):
    steer, _ = drive(bend_route(k, 50.0), 6.0, 60)
    assert steer[-1] == pytest.approx(np.arctan(C.WHEELBASE * k), rel=0.1)


def test_steering_rate_is_limited():
    c = PurePursuit()
    assert abs(c(bend_route(0.08), 5.0)) <= c.max_step


def test_slows_smoothly_before_a_bend_and_not_at_it():
    """Drive a point mass along 60 m straight + R = 18 m bend."""
    c, v, x, log = SpeedController(), 9.0, 0.0, []
    s = np.arange(0.0, 60.0)
    road = np.vstack([np.stack([s, 0 * s], 1), bend_route(1 / 18, 40.0)[8:] + [60.0, 0.0]])
    while x < 60:
        a = c(road - [x, 0.0], v, np.inf, 0.0)
        log.append((x, v, a))
        v += a * C.DT
        x += v * C.DT
    x, v, a = np.array(log).T
    assert v[x < 20].min() > 8.5  # no early panic
    assert v[-1] == pytest.approx(np.sqrt(2.0 * 18), abs=0.7)  # bend speed reached at the bend
    assert a.min() > -2.0  # comfortable


def test_stops_behind_an_obstacle():
    v, x, c = 9.0, 0.0, SpeedController()
    for _ in range(400):  # wall 60 m ahead
        v = max(0.0, v + c(STRAIGHT, v, 60 - x, v) * C.DT)
        x += v * C.DT
    assert v < 0.1 and 0.5 < 60 - x < 8
    assert -1 <= pedal(-99) < 0 < pedal(1.0) <= 1


def test_does_not_cut_tight_corners():
    """Regression: a long look-ahead cut a right turn by more than half a metre and left the road."""
    k = -1 / 9
    s = np.arange(0.0, 14.0, 0.5)
    road = np.vstack([np.stack([np.arange(-20.0, 0.0, 0.5), np.zeros(40)], 1),
                      np.stack([np.sin(k * s) / k, (1 - np.cos(k * s)) / k], 1)])
    assert drive(road, 4.2, 50, start=-12.0)[1].max() < 0.4
