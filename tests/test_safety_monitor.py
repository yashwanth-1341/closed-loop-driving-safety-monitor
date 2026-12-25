"""Fusion, plausibility checks, AEB state machine and command limits."""
import numpy as np
import pytest

from adpipe import config as C
from adpipe.safety_monitor.aeb import DEBOUNCE, RELEASE, AebState, EmergencyBrake
from adpipe.safety_monitor.fusion import CORRIDOR, Agreement, CutInPredictor, Fusion, Lead, camera_gap, lidar_gap
from adpipe.safety_monitor.monitor import CHECKS, Mode, SafetyMonitor

from adpipe.safety_monitor.tracking import CrossingPredictor
from synthetic import STRAIGHT, good_rgb, ok_seg, scan, scene


@pytest.mark.parametrize("x", [8.0, 14.0, 22.0])
def test_camera_and_lidar_agree_on_distance(x):
    cam, lid = camera_gap(scene(obstacle_x=x), STRAIGHT), lidar_gap(scan(x), STRAIGHT)
    assert lid == pytest.approx(x - C.EGO_LENGTH / 2, abs=0.1)
    assert cam == pytest.approx(lid, abs=max(1.0, 0.1 * x))
    assert Fusion().update(scene(obstacle_x=x), scan(x), STRAIGHT, 5.0).agreement is Agreement.BOTH


def test_corridor_ignores_neighbour_lane():
    r = scan()
    r[10] = 10.0  # 15 degrees left at 10 m: 2.6 m sideways
    assert lidar_gap(r, STRAIGHT) == np.inf


def test_fusion_flags_disagreement_and_stays_conservative():
    f = Fusion()
    lead = f.update(scene(), scan(12.0), STRAIGHT, 5)  # camera sees an empty road
    assert lead.agreement is Agreement.LIDAR_ONLY and lead.gap == pytest.approx(12 - C.EGO_LENGTH / 2, abs=0.1)
    f = Fusion()
    out = [f.update(scene(obstacle_x=14.0), scan(), STRAIGHT, 5) for _ in range(3)]  # lidar sees nothing
    assert np.isinf(out[0].gap) and out[2].gap < 13 and out[2].agreement is Agreement.CAMERA_ONLY


def test_fusion_estimates_closing_speed():
    f = Fusion()
    for i in range(40):
        lead = f.update(None, scan(42 - 0.5 * i), STRAIGHT, 8.0)
    assert lead.closing == pytest.approx(5.0, abs=0.3)


def test_cut_in_is_reported_before_the_car_enters_the_lane():
    def side_scan(y):
        r = scan()
        r[int(round(np.arctan2(y, 8.0) / (2 * np.pi) * C.LIDAR_RAYS))] = np.hypot(8.0, y)
        return r
    c = CutInPredictor()
    assert all(np.isinf(c.update(side_scan(3.0), STRAIGHT, 5.0)) for _ in range(30))  # driving alongside is fine
    c, y = CutInPredictor(), 3.0
    while np.isinf(c.update(side_scan(y), STRAIGHT, 5.0)):
        y -= 0.1  # 1 m/s sideways
        assert y > CORRIDOR + 0.3


def test_a_parked_car_does_not_hide_the_one_that_is_merging():
    """Regression: only the nearest object on each side was watched, and a car merged into our side."""
    def hit(r, x, y):
        for w in np.linspace(-0.8, 0.8, 9):
            r[int(round(np.arctan2(y + w, x) / (2 * np.pi) * C.LIDAR_RAYS)) % C.LIDAR_RAYS] = np.hypot(x, y + w)

    c, y = CutInPredictor(), -5.5
    for _ in range(40):
        r = scan()
        hit(r, 14.0, -3.2)  # parked, and closer to our lane
        hit(r, 5.0, y)
        if np.isfinite(c.update(r, STRAIGHT, 0.0)):
            break
        y += 0.1
    assert -4.5 < y < -CORRIDOR - 0.8 - 0.3  # reported while it still approaches, and not for the parked car


def run(mon, n, rgb="ok", speed=8.0, **k):
    h = None
    for _ in range(n):
        img = good_rgb() if isinstance(rgb, str) else rgb
        d = dict(seg=ok_seg(), lidar=scan(), lane_age=0.0, agreement=Agreement.CLEAR) | k
        h = mon.assess(img, d["seg"], d["lidar"], speed, d["lane_age"], d["agreement"])
    return h


def test_monitor_quiet_when_healthy():
    assert run(SafetyMonitor(), 200).mode is Mode.NOMINAL


@pytest.mark.parametrize("name,kw", [
    ("camera_lost", dict(rgb=None, seg=None)),
    ("camera_frozen", dict(rgb=good_rgb())),
    ("camera_implausible", dict(rgb=np.zeros((C.H, C.W, 3), np.uint8))),
    ("deadline_miss", dict(seg=ok_seg(latency_ms=400.0))),
    ("road_not_visible", dict(seg=ok_seg(mask=np.zeros((C.H, C.W), np.uint8)))),
    ("sensor_disagreement", dict(agreement=Agreement.LIDAR_ONLY)),
    ("lidar_lost", dict(lidar=None)),
    ("lidar_implausible", dict(lidar=np.full(C.LIDAR_RAYS, np.nan))),
])
def test_every_check_reacts_within_its_time_budget(name, kw):
    c = CHECKS[name]
    extra = 1 if name == "camera_frozen" else 0  # the first repeated frame needs a predecessor
    m = SafetyMonitor()
    h = run(m, (c.stop or c.degrade) + extra, **kw)
    assert name in h.active
    assert h.mode is (Mode.SAFE_STOP if c.stop else Mode.DEGRADED)


def test_lost_lane_leads_to_stop():
    assert run(SafetyMonitor(), CHECKS["lane_unconfirmed"].stop, lane_age=1.0).mode is Mode.SAFE_STOP


def test_safe_stop_is_latched_until_stationary():
    m = SafetyMonitor()
    run(m, 5, rgb=None, seg=None)
    assert run(m, 100, speed=5.0).mode is Mode.SAFE_STOP
    assert run(m, 20, speed=0.0).mode is Mode.NOMINAL


def test_frozen_camera_does_not_recover_just_because_the_car_stopped():
    """Regression: the car used to stop, declare itself healthy, and drive off on the frozen image."""
    m, img = SafetyMonitor(), good_rgb()
    run(m, 6, rgb=img, speed=5.0)
    assert run(m, 100, rgb=img, speed=0.0).mode is Mode.SAFE_STOP
    assert run(m, 20, speed=0.0).mode is Mode.NOMINAL  # fresh frames again


CLEAR = Lead(np.inf, 0.0, Agreement.CLEAR)


def test_collision_brake_is_independent_of_perception():
    """The fused lead says 'clear' and confidence is perfect, yet raw lidar alone must stop the car in time."""
    aeb, x = EmergencyBrake(), 40.0
    while x > 3 and aeb.update(scan(x), 0.0, 10.0, CLEAR, 7.0) == 0:
        x -= 1.0
    assert aeb.state is AebState.AEB_ACTIVE and aeb.reason == "collision"
    assert x - C.EGO_LENGTH / 2 > 10.0**2 / (2 * 10.0)  # still enough room to stop at 10 m/s^2


def test_aeb_stays_out_of_normal_following():
    aeb = EmergencyBrake()
    assert not any(aeb.update(scan(15.0), 0.0, 8.0, Lead(12.7, 0.0, Agreement.BOTH), 7.0) for _ in range(20))


def test_obstacle_missed_by_camera_brakes_earlier_than_a_confirmed_one():
    def fires_at(agreement):
        aeb, gap = EmergencyBrake(), 35.0
        while gap > 1:  # raw-arc channel sees nothing, so only the cross-check can trigger
            if aeb.update(scan(), 0.0, 8.0, Lead(gap, 8.0, agreement), 7.0):
                return gap, aeb.reason
            gap -= 0.8
        return 0.0, ""
    gap, reason = fires_at(Agreement.LIDAR_ONLY)
    assert reason == "missed" and gap > 10
    assert fires_at(Agreement.BOTH) == (0.0, "")


def test_low_confidence_state_machine():
    aeb = EmergencyBrake()
    step = lambda conf, v: (aeb.update(scan(), 0.0, v, CLEAR, conf), aeb.state)
    assert step(2.8, 8.0) == (0.0, AebState.WARNING)  # one bad frame only warns
    assert step(6.0, 8.0) == (0.0, AebState.NOMINAL)
    for _ in range(DEBOUNCE):
        demand, state = step(2.8, 8.0)
    assert state is AebState.AEB_ACTIVE and demand == 5.0
    assert step(6.0, 5.0)[1] is AebState.AEB_ACTIVE  # latched while moving
    assert step(6.0, 0.0)[1] is AebState.HOLD
    for _ in range(RELEASE):
        demand, state = step(6.0, 0.0)
    assert state is AebState.NOMINAL and demand == 0


def test_command_limits():
    s, a = SafetyMonitor.limit(np.nan, 1.0, 0.1, 5.0)
    assert (s, a) == (0.1, -3.0)
    s, _ = SafetyMonitor.limit(1.0, 0.0, 0.0, 20.0)
    assert 0 < s < 0.05  # hard steering is refused at speed


def car_points(centre, heading):
    """Outline of a 4.5 x 1.9 m car, ordered as a scanner would sweep it."""
    c, s = np.cos(heading), np.sin(heading)
    e = np.array([[-2.2, -0.9], [-1.1, -0.9], [0, -0.9], [1.1, -0.9], [2.2, -0.9], [2.2, 0.9]])
    p = e @ np.array([[c, s], [-s, c]]) + centre
    return p[np.argsort(np.arctan2(p[:, 1], p[:, 0]))]


def crossing_gap(start, vel, speed, steps=12):
    pred, pos, vel = CrossingPredictor(), np.array(start, float), np.array(vel, float)
    for _ in range(steps):
        gap = pred.update(car_points(pos, np.arctan2(vel[1], vel[0])), STRAIGHT, speed, 0.0)
        pos += (vel - [speed, 0.0]) * C.DT
    return gap, pred


def test_yields_to_crossing_traffic_on_a_collision_course():
    gap, pred = crossing_gap((30.0, -20.0), (0.0, 8.0), 8.0)  # both reach the crossing point after about 3 s
    assert 5 < gap < 25
    assert np.allclose(pred.tracks[0].vel, [0, 8], atol=1.0)


@pytest.mark.parametrize("start,vel", [((30.0, -20.0), (0.0, -8.0)),  # driving away
                                       ((45.0, 3.5), (-8.0, 0.0)),  # oncoming, own lane
                                       ((12.0, -3.5), (8.0, 0.0)),  # neighbour, same direction
                                       ((20.0, -8.0), (0.0, 0.0))])  # parked
def test_does_not_yield_without_a_conflict(start, vel):
    assert np.isinf(crossing_gap(start, vel, 8.0)[0])


def test_a_blinded_camera_is_implausible_even_if_the_network_is_confident():
    from adpipe.safety_monitor.monitor import image_plausible
    from adpipe.simulation.faults import glare
    image = good_rgb()
    assert image_plausible(image, max_white=0.25)
    assert not image_plausible(glare(image), max_white=0.25)
    white_van = image.copy()
    white_van[60:140, 100:180] = 255  # 10 % of the image
    assert image_plausible(white_van, max_white=0.25)
