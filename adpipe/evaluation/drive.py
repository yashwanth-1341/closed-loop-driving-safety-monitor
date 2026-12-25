"""Closed loop: camera -> perception -> BEV + planning -> control -> safety monitor -> vehicle.

Usage: python -m adpipe.evaluation.drive --family roundabout --seed 112 [--fault camera_glare] [--no-monitor]
                                         [--video out.mp4]

The simulator hands the stack four things: the RGB image, the lidar scan, speed, and a noisy navigation route.
Labels, depth, other vehicles and the true position are used for scoring only.
"""
import argparse
import json
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .. import config as C
from ..control.lateral import MAX_STEER, PurePursuit
from ..control.longitudinal import SpeedController
from ..perception.segmenter import Segmenter, SegResult
from ..planning.geometry import path_coords
from ..planning.lane import LaneEstimate, LanePlanner
from ..safety_monitor.aeb import AebState, EmergencyBrake
from ..safety_monitor.fusion import Agreement, Fusion, Lead, lidar_gap
from ..safety_monitor.monitor import DEGRADED_SPEED, STOP_DECEL, Mode, SafetyMonitor
from ..simulation.faults import FAULT_STEP, FAULTS, inject
from ..simulation.navigation import NavRoute


@dataclass
class Telemetry:
    """Everything the dashboard shows about one control cycle."""
    step: int
    rgb: np.ndarray | None  # what the stack received, faults included
    seg: SegResult | None
    camera_trusted: bool
    lane: LaneEstimate
    lidar: np.ndarray | None
    lead: Lead
    mode: Mode
    aeb: AebState
    aeb_reason: str
    checks: list[str]
    speed: float
    target_speed: float
    steer_rad: float
    accel: float
    fault: str
    monitor_on: bool


def run_episode(sim, seg: Segmenter, seed: int, fault: str = "none", monitor_on: bool = True, max_steps: int = 1200,
                on_frame: Callable[[Telemetry], None] | None = None) -> dict:
    """`sim` is the only thing that knows which simulator is running (see MetaDriveSim for the interface)."""
    rng = np.random.default_rng(seed)
    sim.reset(seed)
    nav = NavRoute(sim.route(), rng)
    # The mission planner knows which lane the trip starts in, not where in that lane the car is.
    true_offset = sim.start_offset
    planner, fusion, steering, cruise = LanePlanner(true_offset), Fusion(), PurePursuit(), SpeedController()
    monitor, aeb = SafetyMonitor(), EmergencyBrake()
    last_rgb, last_seg, last_steer, still, idle, agreement = None, None, 0.0, 0, 0, Agreement.CLEAR
    lat, seg_ms, sources = [], [], {}
    mode_steps, first_mode, aeb_reasons = [0] * len(Mode), {}, {}
    outcome, min_gap, stop_dist, step, speed = "timeout", np.inf, 0.0, 0, 0.0
    for step in range(max_steps):
        fr = sim.capture()
        active = fault if step >= FAULT_STEP else "none"
        rgb, lidar = inject(active, fr.rgb, fr.lidar, last_rgb, rng)
        last_rgb = rgb if rgb is not None else last_rgb
        speed = float(sim.ego.speed)
        route, true_route = nav.observe(sim.ego)

        # --- AI perception ---
        res: SegResult | None = None
        if rgb is not None and active != "perception_hang":
            res = seg(rgb)
            seg_ms.append(res.latency_ms)
            if active == "perception_misses_vehicles":
                res.mask[res.mask == C.OBSTACLE] = C.DRIVABLE
        last_seg = res or last_seg

        # --- deterministic part ---
        if monitor_on:
            # Judge the raw result first; a rejected frame never reaches planning or fusion.
            health = monitor.assess(rgb, res, lidar, speed, planner.age, agreement)
            mode, checks = health.mode, health.active
            mask = res.mask if res and health.trust_camera else None
            lid = lidar if health.trust_lidar else None
        else:
            mode, checks, mask, lid = Mode.NOMINAL, [], (last_seg.mask if last_seg else None), lidar
        yaw_rate = speed * np.tan(last_steer * MAX_STEER) / C.WHEELBASE
        lane = planner.update(mask, route, yaw_rate)
        lead = fusion.update(mask, lid, lane.trajectory, speed, yaw_rate)
        agreement = lead.agreement
        steer = steering(lane.trajectory, speed)
        accel = cruise(lane.trajectory, speed, lead.gap, lead.closing,
                       DEGRADED_SPEED if mode is Mode.DEGRADED else np.inf)
        if monitor_on:
            if mode is Mode.SAFE_STOP:
                accel = min(accel, -STOP_DECEL)
            demand = aeb.update(lid, last_steer * MAX_STEER, speed, lead, res.confidence if res else None)
            if demand > 0:
                mode, accel = Mode.AEB_ACTIVE, min(accel, -demand)
                aeb_reasons.setdefault(aeb.reason, step)
            steer, accel = monitor.limit(steer, accel, last_steer, speed)
        last_steer = steering.steer = steer
        mode_steps[mode] += 1
        first_mode.setdefault(mode, step)
        sources[lane.source] = sources.get(lane.source, 0) + 1

        # --- scoring only, uses ground truth ---
        lat.append(float(path_coords(np.zeros((1, 2)), true_route)[1][0]) - true_offset)
        min_gap = min(min_gap, lidar_gap(fr.lidar, lane.trajectory))
        if step >= FAULT_STEP:
            stop_dist += speed * C.DT
        if on_frame:
            on_frame(Telemetry(step, rgb, res, mask is not None, lane, lidar, lead, mode, aeb.state, aeb.reason, checks,
                               speed, cruise.target, steer * MAX_STEER, accel, active, monitor_on))

        ended = sim.step(steer, accel)
        if ended:
            outcome = ended
            break
        still = still + 1 if sim.ego.speed < 0.2 and mode in (Mode.SAFE_STOP, Mode.AEB_ACTIVE) else 0
        if still >= 20:
            outcome = "safe_stop"
            break
        idle = idle + 1 if sim.ego.speed < 0.2 else 0
        if idle >= 400:  # 40 s without moving and without a declared safe stop
            outcome = "stuck"
            break
    e = np.abs(lat)
    react = [s for m, s in first_mode.items() if m is not Mode.NOMINAL and s >= FAULT_STEP]
    return dict(seed=seed, fault=fault, monitor=monitor_on, outcome=outcome,
                crash_side=sim.crash_side(speed) if outcome == "crash_vehicle" else None, steps=step + 1,
                route_completion=sim.completion(),
                lateral_mean=float(e.mean()), lateral_p95=float(np.percentile(e, 95)), lateral_max=float(e.max()),
                min_gap=float(min_gap) if np.isfinite(min_gap) else None,
                reaction_steps=(min(react) - FAULT_STEP) if react and fault != "none" else None,
                distance_after_fault=stop_dist, mode_steps={m.name: mode_steps[m] for m in Mode},
                checks_fired={k: v - 1 for k, v in monitor.first_reaction.items()}, aeb_first=aeb_reasons,
                lane_source=sources, seg_ms_p50=float(np.median(seg_ms)), seg_ms_p99=float(np.percentile(seg_ms, 99)))


def main() -> None:
    from ..simulation.env import MetaDriveSim, make_env

    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=C.FAMILIES, required=True)
    ap.add_argument("--seed", type=int, nargs="*", help="default: the four benchmark maps of this family")
    ap.add_argument("--fault", choices=FAULTS, nargs="*", default=["none"])
    ap.add_argument("--no-monitor", action="store_true")
    ap.add_argument("--both", action="store_true", help="run each drive with and without the monitor")
    ap.add_argument("--cpu-clock", action="store_true", help="time the network in CPU time (parallel batch runs)")
    ap.add_argument("--video", help="write a 4-panel telemetry video")
    ap.add_argument("--out", help="write results as JSON")
    a = ap.parse_args()
    seeds = a.seed or C.benchmark_seeds(a.family)
    jobs = [(s, f, m) for s in seeds for f in a.fault
            for m in ((True, False) if a.both else (not a.no_monitor,))]
    results = []
    if a.out and os.path.exists(a.out):  # resume an interrupted suite
        with open(a.out) as fh:
            results = json.load(fh)
        done = {(r["seed"], r["fault"], r["monitor"]) for r in results}
        jobs = [j for j in jobs if j not in done]
    if not jobs:
        return
    extra = {}
    if a.video:
        from .hd_camera import SENSORS
        extra["sensors"] = SENSORS
    env = make_env(a.family, C.seeds_of(a.family) + C.benchmark_seeds(a.family), ground_truth=False, **extra)
    sim, seg = MetaDriveSim(env), Segmenter(cpu_clock=a.cpu_clock)
    for s, f, m in jobs:
        cb = None
        if a.video:
            from .dashboard import DashboardVideo
            from .hd_camera import FPS, HdCamera
            cb = DashboardVideo(a.video if len(jobs) == 1 else a.video.replace(".mp4", f"_{s}_{f}_{m}.mp4"),
                                lambda on_image: HdCamera(env, on_image), FPS)
        r = dict(family=a.family, **run_episode(sim, seg, s, f, m, on_frame=cb))
        if cb:
            cb.close()
        results.append(r)
        print(f"{a.family} {s} {f:27s} monitor={m!s:5} {r['outcome']:13s} {r['crash_side'] or '':13s} "
              f"compl={r['route_completion']:.2f} steps={r['steps']} lat_p95={r['lateral_p95']:.2f} "
              f"react={r['reaction_steps']} {r['mode_steps']} {r['checks_fired']} aeb={r['aeb_first']}", flush=True)
        if a.out:
            with open(a.out, "w") as fh:
                json.dump(results, fh, indent=1)
    env.close()


if __name__ == "__main__":
    main()
