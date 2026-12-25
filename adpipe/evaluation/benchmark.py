"""Final benchmark on 20 maps that were never used for training, tuning or debugging.

Usage: python -m adpipe.evaluation.benchmark
Resumes finished drives. Delete runs/benchmark/ first if the driving code or the model has changed.

  perception   mIoU on recorded frames of the 20 maps
  nominal      all 20 maps, no fault, monitor on and off
  faults       10 of the maps (2 per road family) x 9 faults, monitor on and off
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import config as C
from ..simulation.faults import FAULTS

OUT = C.RUNS / "benchmark"
WORKERS = 5
CRASH = ("crash_vehicle", "crash_object", "crash_building", "crash_sidewalk")


def score_perception() -> dict:
    import torch

    from ..perception.dataset import load_split
    from ..perception.model import load_checkpoint
    from ..perception.train import evaluate

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    x, y, families = load_split("benchmark")
    return dict(evaluate(load_checkpoint().to(dev), x, y, dev, families), frames=len(x))


def run_drives() -> list[dict]:
    seeds = [(f, s, k < 2) for f in C.FAMILIES for k, s in enumerate(C.benchmark_seeds(f))]
    long_first = ("highway", "ramps", "roundabout", "crossroads", "t_junction")
    jobs = sorted(seeds, key=lambda j: (not j[2], long_first.index(j[0])))

    def run(job: tuple[str, int, bool]) -> int:
        fam, seed, with_faults = job
        name = OUT / f"{fam}_{seed}"
        cmd = [sys.executable, "-m", "adpipe.evaluation.drive", "--family", fam, "--seed", str(seed), "--both",
               "--cpu-clock", "--out", f"{name}.json", "--fault", *(FAULTS if with_faults else ("none",))]
        with open(f"{name}.log", "a") as log:
            return subprocess.run(cmd, stdout=log, stderr=log).returncode

    with ThreadPoolExecutor(WORKERS) as pool:
        failed = [j for j, code in zip(jobs, pool.map(run, jobs)) if code]
    if failed:
        sys.exit(f"failed: {failed}, see the logs in {OUT}")
    return [r for f, s, _ in jobs for r in json.loads((OUT / f"{f}_{s}.json").read_text())]


def table(rows: list[dict]) -> str:
    lines = ["| Fault | Monitor | Drives | Arrived | Safe stop | Collision | Left road | Stuck / timeout | Reaction |",
             "|---|---|---|---|---|---|---|---|---|"]
    for f in FAULTS:
        for on in (True, False):
            rs = [r for r in rows if r["fault"] == f and r["monitor"] is on]
            n = lambda *o: sum(r["outcome"] in o for r in rs)
            t = [r["reaction_steps"] * C.DT for r in rs if r["reaction_steps"] is not None]
            lines.append(f"| {f} | {'on' if on else 'off'} | {len(rs)} | {n('arrive_dest')} | {n('safe_stop')} | "
                         f"{n(*CRASH)} | {n('out_of_road')} | {n('stuck', 'timeout')} | "
                         f"{f'{np.median(t):.1f} s' if t else '-'} |")
    return "\n".join(lines)


def summarise(rows: list[dict], seg: dict) -> str:
    out = [f"mIoU {seg['mIoU']:.4f}, road + obstacle mIoU {seg['road_obstacle_mIoU']:.4f} on {seg['frames']} frames, "
           + ", ".join(f"{k} {v:.3f}" for k, v in seg["IoU"].items()), ""]
    for on in (True, False):
        rs = [r for r in rows if r["fault"] == "none" and r["monitor"] is on]
        crash = [r for r in rs if r["outcome"] in CRASH]
        out.append(f"No fault, monitor {'on' if on else 'off'}: {len(rs)} maps, zero-collision "
                   f"{100 * (1 - len(crash) / len(rs)):.0f} %, arrived {sum(r['outcome'] == 'arrive_dest' for r in rs)}, "
                   f"crashes {[(r['family'], r['seed'], r['crash_side']) for r in crash]}, other "
                   f"{[(r['family'], r['seed'], r['outcome']) for r in rs if r not in crash and r['outcome'] != 'arrive_dest']}, "
                   f"mean lateral error {np.mean([r['lateral_mean'] for r in rs]):.2f} m, "
                   f"p95 {np.mean([r['lateral_p95'] for r in rs]):.2f} m")
    return "\n".join(out) + "\n\n" + table(rows) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seg = score_perception()
    (OUT / "perception.json").write_text(json.dumps(seg, indent=1))
    text = summarise(run_drives(), seg)
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
