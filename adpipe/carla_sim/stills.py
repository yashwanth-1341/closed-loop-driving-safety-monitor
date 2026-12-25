"""Test pictures of a scene, before any time is spent on training. Needs no network weights.

Usage: ADPIPE_PROFILE=carla python -m adpipe.carla_sim.stills [--weather rain_dusk sunset] [--seed 0 1 2]
"""
import argparse

import cv2

from .. import config as C
from .world import WEATHER, CarlaSim, weather


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--town", default="Town10HD_Opt")
    ap.add_argument("--weather", nargs="+", choices=WEATHER, default=["rain_dusk"])
    ap.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    out = C.RUNS / "carla_stills"
    out.mkdir(parents=True, exist_ok=True)
    sim = CarlaSim(a.town, a.weather[0], length=250, hd=True)
    try:
        for sky in a.weather:
            sim.weather_name = sky
            sim.world.set_weather(weather(sky))
            for seed in a.seed:
                sim.reset(seed)
                path = out / f"{a.town}_{sky}_{seed}.png"
                cv2.imwrite(str(path), sim.sensors.hd())
                print(path, flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
