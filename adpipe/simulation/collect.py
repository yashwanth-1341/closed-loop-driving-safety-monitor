"""Phase 1: record synchronised RGB / label / depth / lidar frames with MetaDrive's PPO expert.

Usage: python -m adpipe.simulation.collect [--frames 100] [--workers 5]
One process per road family. A map that is already complete on disk is skipped.
"""
import argparse
import json
import subprocess
import sys

import cv2
import numpy as np

from .. import config as C


def collect_family(family: str, n_frames: int, every: int, seeds: list[int]) -> None:
    from metadrive.examples import expert

    from ..simulation.env import SensorRig, make_env

    todo = [s for s in seeds if not (C.DATA / f"{family}_{s}" / "meta.json").exists()]
    if not todo:
        return
    env = make_env(family, seeds, random_traffic=True)
    for seed in todo:
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        out = C.DATA / f"{family}_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        rows, lidars, episodes, outcomes = [], [], 0, []
        while len(rows) < n_frames and episodes < 12:
            env.reset(seed=seed)
            rig = SensorRig(env)
            step, noise, noise_left = 0, 0.0, 0
            episodes += 1
            while len(rows) < n_frames:
                ego = env.agent
                action = np.clip(expert(ego), -1, 1)
                # Short steering disturbances show the network off-centre views it will meet when
                # its own controller, not the expert, is driving.
                if noise_left == 0 and rng.random() < 0.02:
                    noise, noise_left = rng.uniform(-0.15, 0.15), 6
                if noise_left:
                    action[0] = np.clip(action[0] + noise, -1, 1)
                    noise_left -= 1
                _, _, term, trunc, info = env.step(action)
                step += 1
                if step % every == 0:
                    fr = rig.capture()
                    i = len(rows)
                    cv2.imwrite(str(out / f"{i:04d}_rgb.png"), fr.rgb[..., ::-1])
                    cv2.imwrite(str(out / f"{i:04d}_label.png"), fr.label)
                    cv2.imwrite(str(out / f"{i:04d}_depth.png"),
                                np.clip(fr.depth * 100, 0, 65535).astype(np.uint16))  # centimetres
                    lidars.append(fr.lidar)
                    rows.append(dict(episode=episodes, step=step, x=float(ego.position[0]), y=float(ego.position[1]),
                                     heading=float(ego.heading_theta), speed=float(ego.speed),
                                     steer=float(action[0]), throttle=float(action[1])))
                if term or trunc:
                    outcomes.append(next((k for k in ("arrive_dest", "crash_vehicle", "crash_object",
                                                      "crash_sidewalk", "out_of_road", "max_step") if info.get(k)), "other"))
                    break
        np.save(out / "lidar.npy", np.stack(lidars))
        # Written last: its presence marks the map as complete.
        (out / "meta.json").write_text(json.dumps(dict(
            family=family, seed=seed, split=C.split_of(seed), frames=rows, episodes=episodes, outcomes=outcomes)))
        print(f"{family} seed {seed}: {len(rows)} frames, {episodes} episodes, {outcomes}", flush=True)
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100, help="frames per map")
    ap.add_argument("--every", type=int, default=4, help="record every N env steps (0.1 s each)")
    ap.add_argument("--family", choices=C.FAMILIES, help="run one family in this process")
    ap.add_argument("--seeds", type=int, nargs="*", help="with --family: only these seeds")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    if a.family:
        collect_family(a.family, a.frames, a.every, a.seeds or C.seeds_of(a.family))
        return
    fams, running, failed = list(C.FAMILIES), [], []
    while fams or running:
        while fams and len(running) < a.workers:
            f = fams.pop(0)
            running.append((f, subprocess.Popen([sys.executable, "-m", "adpipe.simulation.collect", "--family", f,
                                                 "--frames", str(a.frames), "--every", str(a.every)])))
        f, p = running.pop(0)
        if p.wait():
            failed.append(f)
    if failed:
        sys.exit(f"collection failed for: {failed}")
    metas = [json.loads(p.read_text()) for p in C.DATA.glob("*/meta.json")]
    for s in ("train", "val", "test"):
        m = [x for x in metas if x["split"] == s]
        print(f"{s}: {len(m)} maps, {sum(len(x['frames']) for x in m)} frames")


if __name__ == "__main__":
    main()
