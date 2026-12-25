"""The dashboard must render every situation it can meet, including missing sensors."""
import numpy as np
import pytest
from synthetic import STRAIGHT, good_rgb, ok_seg, scan, scene

from adpipe.evaluation.dashboard import PH, PW, Dashboard, FaultView
from adpipe.evaluation.drive import Telemetry
from adpipe.planning.lane import LaneEstimate, LanePlanner
from adpipe.safety_monitor.aeb import AebState
from adpipe.safety_monitor.fusion import Agreement, Lead
from adpipe.safety_monitor.monitor import Mode


@pytest.mark.parametrize("blind", [False, True])
@pytest.mark.parametrize("mode", list(Mode))
def test_renders_four_panels(blind, mode):
    lane = LaneEstimate(STRAIGHT) if blind else LanePlanner(0.0).update(scene(), STRAIGHT)
    t = Telemetry(0, None if blind else good_rgb(), None if blind else ok_seg(), not blind, lane,
                  None if blind else scan(12.0), Lead(np.inf if blind else 9.7, 0.0, Agreement.UNCHECKED), mode,
                  AebState.NOMINAL, "", ["camera_lost"] if blind else [], 8.0, 9.0, 0.1, -1.0, "none", True)
    img = Dashboard().render(t)
    assert img.shape == (2 * PH, 2 * PW, 3) and img.std() > 5


def test_hd_view_shows_the_injected_fault():
    a, b = np.full((384, 640, 3), 90, np.uint8), np.full((384, 640, 3), 40, np.uint8)
    view = FaultView()
    assert (view(a, "none", good_rgb()) == a).all()
    assert (view(b, "camera_freeze", good_rgb()) == a).all()  # keeps showing the last image before the fault
    assert view(b, "camera_lost", None) is None
    assert view(b, "camera_glare", good_rgb())[170, 320].min() > 230  # washed out near the horizon
