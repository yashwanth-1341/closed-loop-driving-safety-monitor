"""Record labelled CARLA frames for fine-tuning, in the same format as adpipe.simulation.collect.

Usage: ADPIPE_PROFILE=carla python -m adpipe.carla_sim.collect [--frames 120] [--cars 4] [--towns Town01_Opt ...]

Several recorder cars jump between random places on the road while normal traffic drives around them. They stand a little
off-centre, because the network will also see such views when its own controller drives. Whole towns are held out, never
single frames.
"""
import argparse
import json

import carla
import cv2
import numpy as np

from .. import config as C
from .world import EGO_MODEL, WEATHER, CarlaSim, Sensors, weather

SPLIT = {"Town01_Opt": "train", "Town02_Opt": "val", "Town03_Opt": "train", "Town06_Opt": "train",
         "Town10HD_Opt": "train", "Town07_Opt": "train", "Town04_Opt": "test", "Town05_Opt": "test"}


SETTLE = 8  # ticks after a jump until exposure and lighting are stable


def _poses(sim: CarlaSim, rng, n: int) -> list:
    """Random places on the road network, a little off-centre and not quite parallel to the lane, clear of other cars."""
    busy = np.array([[a.get_location().x, a.get_location().y] for a in sim.others] or [[1e9, 1e9]])
    out = []
    while len(out) < n:
        t = sim.spots[int(rng.integers(len(sim.spots)))].transform
        side, yaw = float(np.clip(rng.normal(0, 0.35), -0.9, 0.9)), float(np.clip(rng.normal(0, 2.5), -8, 8))
        right = t.get_right_vector()
        p = carla.Location(t.location.x + side * right.x, t.location.y + side * right.y, t.location.z)
        if np.linalg.norm(busy - [p.x, p.y], axis=1).min() < 7.0:
            continue
        busy = np.vstack([busy, [p.x, p.y]])
        out.append(carla.Transform(p, carla.Rotation(t.rotation.pitch, t.rotation.yaw + yaw, t.rotation.roll)))
    return out


def record(sim: CarlaSim, town: str, sky: str, n: int, cars: int, seed: int) -> None:
    out = C.DATA / f"{town}_{sky}"
    if (out / "meta.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sim._clear()
    sim.world.set_weather(weather(sky))
    sim.weather_name, sim.map = sky, sim.world.get_map()
    sim.spots = sim.map.generate_waypoints(3.0)
    start = sim.map.get_spawn_points()
    start = start[int(rng.integers(len(start)))]
    sim.line = np.array([[start.location.x, -start.location.y]])
    sim._traffic(seed, start)
    for _ in range(100):  # let traffic spread out
        sim.world.tick()
    rigs, rows = [], []
    try:
        while len(rigs) < cars:
            car = sim.world.try_spawn_actor(sim.world.get_blueprint_library().find(EGO_MODEL), _lifted(_poses(sim, rng, 1)[0]))
            if car is None:
                continue
            sim.world.tick()
            car.set_simulate_physics(False)
            sim.car = car
            sim._lights()
            sim.actors.append(car)
            rigs.append((car, Sensors(sim.world, car, ground_truth=True, lidar=False)))
        while len(rows) < n:
            for (car, _), t in zip(rigs, _poses(sim, rng, len(rigs))):
                car.set_transform(t)
            for _ in range(SETTLE):
                frame = sim.world.tick()
                for _, s in rigs:
                    s.read(frame)
            for car, s in rigs:
                i, f, p = len(rows), s.frame(), car.get_location()
                cv2.imwrite(str(out / f"{i:04d}_rgb.png"), f.rgb[..., ::-1])
                cv2.imwrite(str(out / f"{i:04d}_label.png"), f.label)
                cv2.imwrite(str(out / f"{i:04d}_depth.png"), np.clip(f.depth * 100, 0, 65535).astype(np.uint16))
                rows.append(dict(x=float(p.x), y=float(-p.y)))
    finally:
        for _, s in rigs:
            s.close()
    # Written last: its presence marks the scene as complete.
    (out / "meta.json").write_text(json.dumps(dict(family=town, seed=seed, weather=sky, split=SPLIT[town], frames=rows)))
    print(f"{town} {sky} ({SPLIT[town]}): {len(rows)} frames", flush=True)


def _lifted(t: carla.Transform) -> carla.Transform:
    return carla.Transform(carla.Location(t.location.x, t.location.y, t.location.z + 0.5), t.rotation)


def main() -> None:
    if C.PROFILE != "carla":
        raise SystemExit("set ADPIPE_PROFILE=carla")
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=120, help="per town and weather")
    ap.add_argument("--cars", type=int, default=4)
    ap.add_argument("--towns", nargs="*", default=list(SPLIT), choices=SPLIT)
    ap.add_argument("--weather", nargs="*", default=list(WEATHER), choices=WEATHER)
    ap.add_argument("--vehicles", type=int, default=50)
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args()
    for t in a.towns:
        if all((C.DATA / f"{t}_{w}" / "meta.json").exists() for w in a.weather):
            continue
        sim = CarlaSim(t, a.weather[0], port=a.port, vehicles=a.vehicles)
        try:
            for w in a.weather:
                record(sim, t, w, a.frames, a.cars, 1000 * list(SPLIT).index(t) + list(WEATHER).index(w))
        finally:
            sim.close()


if __name__ == "__main__":
    main()
