"""Closed loop in CARLA with the unchanged planner, controller and safety monitor.

Usage: ADPIPE_PROFILE=carla python -m adpipe.carla_sim.drive --town Town10HD_Opt --weather rain_dusk --seed 1
           [--fault camera_glare] [--no-monitor] [--style straight] [--video out.mp4] [--out results.json]
"""
import argparse
import json
from pathlib import Path

from .. import config as C
from ..evaluation.drive import run_episode
from ..perception.segmenter import Segmenter
from ..simulation.faults import FAULTS
from .world import WEATHER, CarlaHd, CarlaSim


def main() -> None:
    if C.PROFILE != "carla":
        raise SystemExit("set ADPIPE_PROFILE=carla")
    ap = argparse.ArgumentParser()
    ap.add_argument("--town", default="Town10HD_Opt")
    ap.add_argument("--weather", choices=WEATHER, default="rain_dusk")
    ap.add_argument("--seed", type=int, nargs="+", default=[1])
    ap.add_argument("--fault", choices=FAULTS, nargs="*", default=["none"])
    ap.add_argument("--no-monitor", action="store_true")
    ap.add_argument("--style", choices=("random", "straight"), default="random")
    ap.add_argument("--length", type=float, default=400)
    ap.add_argument("--vehicles", type=int, default=60)
    ap.add_argument("--video", help="folder for 4-panel videos")
    ap.add_argument("--out", help="JSON lines file, appended to")
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args()
    # An offline render waits for every image, so the network is timed on its own CPU time.
    seg = Segmenter(cpu_clock=True)
    sim = CarlaSim(a.town, a.weather, port=a.port, vehicles=a.vehicles, length=a.length, style=a.style,
                   hd=bool(a.video))
    try:
        for seed in a.seed:
            for fault in a.fault:
                cb = None
                if a.video:
                    from ..evaluation.dashboard import DashboardVideo
                    Path(a.video).mkdir(parents=True, exist_ok=True)
                    name = f"{a.town}_{a.weather}_{seed}_{fault}{'_no_monitor' if a.no_monitor else ''}.mp4"
                    cb = DashboardVideo(str(Path(a.video) / name), lambda f: CarlaHd(sim, f), CarlaHd.FPS)
                r = dict(town=a.town, weather=a.weather,
                         **run_episode(sim, seg, seed, fault, not a.no_monitor, on_frame=cb))
                if cb:
                    cb.close()
                print(f"{a.town} {a.weather} {seed} {fault} monitor={not a.no_monitor} {r['outcome']} "
                      f"compl={r['route_completion']:.2f} lat_p95={r['lateral_p95']:.2f} {r['mode_steps']} "
                      f"{r['checks_fired']} aeb={r['aeb_first']}", flush=True)
                if a.out:
                    with open(a.out, "a") as fh:
                        fh.write(json.dumps(r) + "\n")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
