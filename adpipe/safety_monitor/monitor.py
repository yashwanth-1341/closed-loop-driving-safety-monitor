"""Safety monitor: checks every perception result, supervises the commands, and owns the fallback.

Design ideas borrowed from ISO 26262 (this is a teaching demo, NOT a compliant safety element):
  * doer / checker split  - the monitor only uses simple rules, never the network, to judge the network
  * independent channel   - the emergency brake (aeb.py) uses raw lidar and the steering angle, not the AI path
  * fault tolerant time   - every check has a debounce time, so detection latency is bounded by design
  * safe state            - controlled stop in lane, latched until stationary and healthy again
"""
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from .. import config as C
from .aeb import MIN_CONFIDENCE
from .fusion import Agreement
from ..perception.segmenter import SegResult


class Mode(IntEnum):
    NOMINAL = 0
    DEGRADED = 1  # speed capped, keep driving
    SAFE_STOP = 2  # minimal-risk manoeuvre: controlled stop along the last trusted path
    AEB_ACTIVE = 3  # set by the runner while aeb.py is braking


@dataclass(frozen=True)
class Check:
    """Frames a condition must persist before each reaction (None = never)."""
    degrade: int | None
    stop: int | None


CHECKS = {
    "camera_lost": Check(1, 3),
    "camera_frozen": Check(2, 4),
    "camera_implausible": Check(1, 3),
    "deadline_miss": Check(2, 5),
    "road_not_visible": Check(3, 10),
    "lane_unconfirmed": Check(80, 150),  # long: junctions legitimately have no markings
    "sensor_disagreement": Check(5, None),
    "lidar_lost": Check(1, None),
    "lidar_implausible": Check(1, None),
}
DEADLINE_MS = 100.0  # one control period
MIN_ROAD_SHARE = 0.60
DEGRADED_SPEED = 4.0  # m/s
STOP_DECEL = 3.0  # m/s^2
RECOVER_FRAMES = 15
# Share of nearly white pixels above which the camera counts as blinded. The network stays confident under glare in CARLA,
# so its own confidence cannot reveal it. 4,010 clean CARLA images in eight conditions: at most 0.21. Same images with the
# injected glare: at least 0.42. Off for MetaDrive (1.0), so its published benchmark still matches the code.
MAX_WHITE = 0.25 if C.PROFILE == "carla" else 1.0

_v, _u = np.mgrid[:C.H, :C.W]
ROAD_PROBE = (_v > 0.80 * C.H) & (np.abs(_u - C.W / 2) < 0.2 * C.W)  # directly ahead of the bumper


@dataclass
class Health:
    mode: Mode
    active: list[str] = field(default_factory=list)
    trust_camera: bool = True
    trust_lidar: bool = True


def image_plausible(rgb: np.ndarray, max_white: float = MAX_WHITE) -> bool:
    if (rgb.min(2) >= 240).mean() > max_white:
        return False
    g = rgb[::2, ::2].mean(2)
    # Pixel-to-pixel roughness of a real frame is low; heavy sensor noise makes it jump.
    rough = np.abs(np.diff(g, axis=1)).mean()
    return bool(12 < g.mean() < 243 and g.std() > 8 and rough < 25)


class SafetyMonitor:
    def __init__(self):
        self.count = dict.fromkeys(CHECKS, 0)
        self.healthy, self.mode, self._last = 0, Mode.NOMINAL, None
        self.first_reaction: dict[str, int] = {}
        self.frame = 0

    # --- diagnostics -------------------------------------------------------------------------
    def assess(self, rgb: np.ndarray | None, seg: SegResult | None, lidar: np.ndarray | None, speed: float,
               lane_age: float, agreement: Agreement) -> Health:
        self.frame += 1
        bad = dict.fromkeys(CHECKS, False)
        bad["camera_lost"] = rgb is None
        if rgb is not None:
            # Real sensors never return two identical frames while the car moves. Once flagged, standing still
            # is no proof of health: only a frame that differs clears it, or the car would stop, "recover"
            # and drive off on the frozen image.
            same = self._last is not None and np.array_equal(rgb, self._last)
            bad["camera_frozen"] = same and (speed > 0.5 or self.count["camera_frozen"] > 0)
            bad["camera_implausible"] = not image_plausible(rgb)
            self._last = rgb
        if seg is None:
            bad["deadline_miss"] = rgb is not None
        else:
            bad["deadline_miss"] = seg.latency_ms > DEADLINE_MS
            probe = seg.mask[ROAD_PROBE]
            obstacle = (probe == C.OBSTACLE).mean()
            road = np.isin(probe, (C.DRIVABLE, C.LANE_LINE)).mean()
            bad["road_not_visible"] = obstacle < 0.3 and road < MIN_ROAD_SHARE
        bad["lane_unconfirmed"] = lane_age > 0 and speed > 0.5
        bad["sensor_disagreement"] = agreement in (Agreement.LIDAR_ONLY, Agreement.CAMERA_ONLY)
        bad["lidar_lost"] = lidar is None
        bad["lidar_implausible"] = lidar is not None and not (
            np.isfinite(lidar).all() and lidar.min() >= 0 and lidar.max() <= C.LIDAR_RANGE + 1e-3)

        want, active = Mode.NOMINAL, []
        for k, c in CHECKS.items():
            if bad[k]:
                self.count[k] += 1
            elif k != "lane_unconfirmed" or lane_age == 0:
                self.count[k] = 0
            n = self.count[k]
            level = Mode.SAFE_STOP if c.stop and n >= c.stop else \
                Mode.DEGRADED if c.degrade and n >= c.degrade else Mode.NOMINAL
            if level > Mode.NOMINAL:
                active.append(k)
                self.first_reaction.setdefault(k, self.frame)
            want = max(want, level)

        self.healthy = 0 if want > Mode.NOMINAL else self.healthy + 1
        if self.mode is Mode.SAFE_STOP and not (speed < 0.2 and self.healthy >= RECOVER_FRAMES):
            pass  # latched: finish the stop even if the fault disappears
        elif want >= self.mode or self.healthy >= RECOVER_FRAMES:
            self.mode = want
        cam_bad = any(bad[k] for k in ("camera_lost", "camera_frozen", "camera_implausible", "deadline_miss",
                                       "road_not_visible"))
        cam_bad = cam_bad or (seg is not None and seg.confidence < MIN_CONFIDENCE)
        return Health(self.mode, active, trust_camera=not cam_bad,
                      trust_lidar=not (bad["lidar_lost"] or bad["lidar_implausible"]))

    # --- command supervision -----------------------------------------------------------------
    @staticmethod
    def limit(steer: float, accel: float, last_steer: float, speed: float) -> tuple[float, float]:
        """Range, rate and lateral-acceleration limits; a non-finite command becomes a gentle stop."""
        if not (np.isfinite(steer) and np.isfinite(accel)):
            return last_steer, -STOP_DECEL
        k_max = 4.0 / max(speed, 1.0) ** 2
        s_max = min(1.0, np.arctan(k_max * C.WHEELBASE) / np.radians(40.0))
        steer = np.clip(steer, last_steer - 0.2, last_steer + 0.2)
        return float(np.clip(steer, -s_max, s_max)), float(np.clip(accel, -11.0, 3.0))
