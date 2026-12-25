"""First thing to run on a new machine: does the CARLA rig match what the stack assumes?

Usage: ADPIPE_PROFILE=carla python -m adpipe.carla_sim.check
Measures the car (written to runs/seg_carla/vehicle.json), compares the depth camera with the flat-road geometry behind the
bird's-eye view, and measures how the car answers to pedals and steering. Exits with an error if anything is off.
"""
import json
import sys

import carla
import cv2
import numpy as np

from .. import config as C
from ..planning.geometry import GROUND_X
from .world import CarlaSim, Sensors


def wheelbase(car) -> float:
    """Distance between the axles from the wheel positions, whatever unit this CARLA version uses for them."""
    p = [w.location for w in car.get_physics_control().wheels]
    p = np.array([[q.x, q.y] for q in p], float)
    front, rear = p[:2].mean(0), p[2:4].mean(0)
    d = float(np.linalg.norm(front - rear))
    return d / 100 if d > 20 else d


def main() -> None:
    sim, bad = CarlaSim("Town10HD_Opt", "noon", vehicles=0, length=150, style="straight"), []
    try:
        sim.reset(1)
        car, bb = sim.car, sim.car.bounding_box
        v = dict(length=2 * bb.extent.x, width=2 * bb.extent.y, wheelbase=wheelbase(car))
        if not 2.4 < v["wheelbase"] < 3.3:
            bad.append(f"implausible wheelbase {v['wheelbase']:.2f} m")
        else:
            C.SEG.mkdir(parents=True, exist_ok=True)
            (C.SEG / "vehicle.json").write_text(json.dumps(v, indent=1))
        print("vehicle", v, "wheel limit", np.degrees(sim.wheel_limit), "steering curve", sim.steer_curve)

        rig = Sensors(sim.world, car, ground_truth=True)
        for _ in range(5):
            f = sim.world.tick()
            sim.sensors.read(f)
            rig.read(f)
        fr = rig.frame()
        cv2.imwrite("check_rgb.png", fr.rgb[..., ::-1])
        cv2.imwrite("check_label.png", fr.label * 80)
        t = np.radians(-C.CAM_PITCH_DEG)
        # Depth of the flat road along the optical axis, from the same geometry that builds the bird's-eye view.
        vv = (np.arange(C.H) + 0.5 - C.H / 2) / (C.W / 2 / np.tan(np.radians(C.FOV_X_DEG / 2)))
        want = C.CAM_HEIGHT / np.maximum(np.sin(t) + vv * np.cos(t), 1e-3)
        road = (fr.label == C.DRIVABLE) & (GROUND_X < 20)
        error = (fr.depth / want[:, None] - 1)[road]
        print(f"road depth / expected depth - 1: median {np.median(error):+.3f}, 90 % within "
              f"{np.percentile(np.abs(error), 90):.3f}, {road.sum()} pixels")
        if road.sum() < 2000 or abs(np.median(error)) > 0.03:
            bad.append("camera geometry does not match the bird's-eye view")
        print("lidar: points per tick", len(sim.sensors.data["lidar"]), "classes",
              np.unique(fr.label, return_counts=True))
        rig.close()

        def run(steps: int, **control) -> list:
            log = []
            for _ in range(steps):
                car.apply_control(carla.VehicleControl(**control))
                sim._tick()
                log.append((sim.ego.speed, sim.ego.heading_theta))
            return log
        a = run(60, throttle=0.5)
        print("0.5 throttle: speed after 1, 2, 3 s", [round(a[i][0], 2) for i in (19, 39, 59)])
        b = run(20, brake=0.3)
        print("0.3 brake: deceleration", round((a[-1][0] - b[9][0]) / 0.5, 2), "m/s^2")
        run(60, throttle=0.4)
        s = run(20, throttle=0.25, steer=sim._wheel(0.1, sim.ego.speed))
        turn = np.unwrap([h for _, h in s])
        k = (turn[-1] - turn[9]) / 0.5 / np.mean([q for q, _ in s[10:]])
        want_k = np.tan(0.1 * np.radians(40)) / v["wheelbase"]
        print(f"steering: curvature {k:.4f}, bicycle model {want_k:.4f} 1/m (positive = left)")
        if not 0.6 < k / want_k < 1.4:
            bad.append("steering does not follow the bicycle model")
    finally:
        sim.close()
    print("PROBLEMS: " + "; ".join(bad) if bad else "ALL CHECKS PASSED")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
