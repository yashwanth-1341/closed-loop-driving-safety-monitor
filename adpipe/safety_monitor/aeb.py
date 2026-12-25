"""Automated emergency braking: a small state machine that can override everything else.

    NOMINAL --> WARNING --> AEB_ACTIVE --> HOLD --> NOMINAL

Triggers
  collision    raw lidar on the arc the car is really driving says braking must be hard. Independent of the network.
  missed       lidar sees an obstacle in the BEV corridor and the camera does not. Brakes earlier than `collision`,
               because the network has just been shown to be wrong.
  confidence   the network's confidence stays below the calibrated threshold (glare, noise, degraded camera).

A confidence trigger brakes at 5 m/s^2 and not with full force: there is no known obstacle ahead, and an unexplained
full stop invites a rear-end collision.
"""
import json
from enum import Enum

import numpy as np

from .. import config as C
from .fusion import Agreement, Lead, lidar_gap


class AebState(Enum):
    NOMINAL = "NOMINAL"
    WARNING = "WARNING"  # a condition is building up, no braking yet
    AEB_ACTIVE = "AEB_ACTIVE"
    HOLD = "HOLD"  # stationary, waiting until the reason is gone


# 5th percentile of the winning logit over the road half of the image; value from adpipe.perception.calibrate.
# Mean softmax confidence is not used because it hardly moves when glare ruins the mask.
# Re-run the calibration after every retraining: logit scales differ between models.
MIN_CONFIDENCE = 4.16
if C.PROFILE == "carla" and (C.SEG / "confidence.json").exists():
    MIN_CONFIDENCE = json.loads((C.SEG / "confidence.json").read_text())["threshold"]
FULL_BRAKE, CONFIDENCE_BRAKE = 11.0, 5.0  # m/s^2
NEED_COLLISION, NEED_MISSED = 4.5, 2.0  # m/s^2 of required deceleration that triggers braking
DEBOUNCE = 3  # frames
RELEASE = 15  # healthy frames before leaving HOLD after a confidence trigger


def required_decel(gap: float, closing: float) -> float:
    return closing**2 / (2 * max(gap - 1.0, 0.1)) if np.isfinite(gap) and closing > 0.3 else 0.0


class EmergencyBrake:
    def __init__(self) -> None:
        self.state, self.reason = AebState.NOMINAL, ""
        self._gap, self._closing = np.inf, 0.0
        self._low = self._ok = self._missed = 0

    def _arc_need(self, lidar: np.ndarray | None, steer_rad: float, speed: float) -> float:
        """Required deceleration on the car's actual arc, from raw lidar only."""
        if lidar is None:
            self._gap, self._closing = np.inf, 0.0
            return 0.0
        k = np.tan(steer_rad) / C.WHEELBASE
        s = np.arange(0.0, 40.0, 1.0)
        arc = np.stack([s, np.zeros_like(s)], 1) if abs(k) < 1e-4 else \
            np.stack([np.sin(k * s) / k, (1 - np.cos(k * s)) / k], 1)
        gap = lidar_gap(lidar, arc[np.abs(k) * s < 1.4], C.EGO_WIDTH / 2 + 0.1)
        if np.isfinite(gap) and np.isfinite(self._gap) and abs(gap - self._gap) < 3.0:
            self._closing = 0.6 * self._closing + 0.4 * (self._gap - gap) / C.DT
        else:
            self._closing = min(speed, 0.5 * speed + 1.0) if np.isfinite(gap) else 0.0
        self._gap = gap
        return required_decel(gap, self._closing)

    def update(self, lidar: np.ndarray | None, steer_rad: float, speed: float, lead: Lead,
               confidence: float | None) -> float:
        """-> braking demand in m/s^2 (0 = no intervention). `confidence` is None when there is no network output."""
        need = self._arc_need(lidar, steer_rad, speed)
        low = confidence is not None and confidence < MIN_CONFIDENCE
        self._low = self._low + 1 if low else 0
        self._ok = 0 if low else self._ok + 1
        unseen = lead.agreement is Agreement.LIDAR_ONLY
        self._missed = self._missed + 1 if unseen else 0

        collision = need > NEED_COLLISION or (self._gap < 1.0 and speed > 0.5)
        missed = self._missed >= DEBOUNCE and required_decel(lead.gap, lead.closing) > NEED_MISSED
        if self.state in (AebState.NOMINAL, AebState.WARNING):
            if collision:
                self.state, self.reason = AebState.AEB_ACTIVE, "collision"
            elif missed:
                self.state, self.reason = AebState.AEB_ACTIVE, "missed"
            elif self._low >= DEBOUNCE:
                self.state, self.reason = AebState.AEB_ACTIVE, "confidence"
            else:
                building = low or self._missed > 0 or need > NEED_MISSED
                self.state, self.reason = (AebState.WARNING if building else AebState.NOMINAL), ""
        elif self.state is AebState.AEB_ACTIVE:
            if collision:
                self.reason = "collision"  # upgrade a confidence stop to full braking
            if speed < 0.2:
                self.state = AebState.HOLD
            elif self.reason != "confidence" and need < 1.5 and self._gap > 2.0 and not missed:
                self.state, self.reason = AebState.NOMINAL, ""  # the obstacle drove off
        elif self.state is AebState.HOLD:
            if self._ok >= (RELEASE if self.reason == "confidence" else DEBOUNCE):
                self.state, self.reason = AebState.NOMINAL, ""

        if self.state is AebState.AEB_ACTIVE:
            return CONFIDENCE_BRAKE if self.reason == "confidence" else FULL_BRAKE
        return CONFIDENCE_BRAKE if self.state is AebState.HOLD else 0.0
