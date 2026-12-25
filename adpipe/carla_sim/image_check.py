"""How often would the monitor reject healthy CARLA images? Its limits were set on MetaDrive's bright daylight.

Usage: ADPIPE_PROFILE=carla python -m adpipe.carla_sim.image_check
"""
import json

import cv2

from .. import config as C
from ..perception.segmenter import Segmenter
from ..safety_monitor.aeb import MIN_CONFIDENCE
from ..safety_monitor.monitor import MIN_ROAD_SHARE, ROAD_PROBE, image_plausible


def main() -> None:
    seg, rows = Segmenter(threads=4), {}
    for meta in sorted(C.DATA.glob("*/meta.json")):
        m = json.loads(meta.read_text())
        if m["split"] == "train":
            continue
        for i in range(0, len(m["frames"]), 4):
            rgb = cv2.imread(str(meta.parent / f"{i:04d}_rgb.png"))[..., ::-1]
            r = seg(rgb)
            p = r.mask[ROAD_PROBE]
            road = ((p == C.DRIVABLE) | (p == C.LANE_LINE)).mean()
            rows.setdefault(m["weather"], []).append(
                (not image_plausible(rgb), r.confidence < MIN_CONFIDENCE,
                 road < MIN_ROAD_SHARE and (p == C.OBSTACLE).mean() < 0.3, rgb.mean()))
    for w, r in rows.items():
        n = len(r)
        print(f"{w:10s} {n:4d} frames | image rejected {sum(a for a, *_ in r) / n:.1%} | low confidence "
              f"{sum(b for _, b, *_ in r) / n:.1%} | road not visible {sum(c for *_, c, _ in r) / n:.1%} | "
              f"mean brightness {sum(d for *_, d in r) / n:.0f}")


if __name__ == "__main__":
    main()
