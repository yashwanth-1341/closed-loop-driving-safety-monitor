"""Shared constants: camera geometry, class ids and map split. No simulator or torch imports here."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
# "metadrive" or "carla". The profile changes the network weights, the data folder and the car's dimensions, nothing else:
# camera pose and lens are the same in both simulators, so planning, control and safety monitor run unmodified.
PROFILE = os.environ.get("ADPIPE_PROFILE", "metadrive")
if PROFILE not in ("metadrive", "carla"):
    raise ValueError(f"unknown ADPIPE_PROFILE {PROFILE!r}")
DATA = ROOT / ("data" if PROFILE == "metadrive" else "data_carla")
SEG = RUNS / ("seg" if PROFILE == "metadrive" else "seg_carla")  # network weights and calibration

# --- Camera (all three cameras share this pose and lens, so their pixels line up) ---
W, H = 320, 192
FOV_X_DEG = 70.0
NEAR, FAR = 0.3, 300.0
CAM_POS = (0.0, 0.8, 1.5)  # right, forward, up from the vehicle origin [m]
CAM_PITCH_DEG = -5.0
# Camera height above the road. The vehicle origin is not on the ground, so this is measured
# from the depth camera (tests/test_dataset.py checks it against recorded frames).
CAM_HEIGHT = 2.00

# --- 2D lidar ---
LIDAR_RAYS = 240
LIDAR_RANGE = 50.0

# --- Vehicle ---
EGO_LENGTH, EGO_WIDTH = 4.515, 1.852
WHEELBASE = 2.469
if PROFILE == "carla":  # Lincoln MKZ; replaced by what adpipe.carla_sim.check measured on the running simulator
    EGO_LENGTH, EGO_WIDTH, WHEELBASE = 4.90, 1.84, 2.85
    if (SEG / "vehicle.json").exists():
        _v = json.loads((SEG / "vehicle.json").read_text())
        EGO_LENGTH, EGO_WIDTH, WHEELBASE = _v["length"], _v["width"], _v["wheelbase"]
LANE_WIDTH = 3.5
DT = 0.1  # one env.step = 5 physics steps of 0.02 s

# --- Classes ---
CLASSES = ("background", "drivable", "lane_line", "obstacle")
BACKGROUND, DRIVABLE, LANE_LINE, OBSTACLE = range(4)

# --- Maps: 5 road families x 12 seeds = 60 procedurally generated maps ---
# MetaDrive block ids: S straight, C curve, O roundabout, X 4-way, T T-junction, r/R on/off ramp.
FAMILIES = {
    "roundabout": dict(map="SOC", lanes=3, density=0.15),
    "highway": dict(map="SCSC", lanes=4, density=0.20),
    "t_junction": dict(map="STC", lanes=2, density=0.12),
    "crossroads": dict(map="CXS", lanes=3, density=0.12),
    "ramps": dict(map="SrCR", lanes=3, density=0.18),
}
SEEDS_PER_FAMILY = 12


def split_of(seed: int) -> str:
    """Split by whole map, never by frame: neighbouring frames are near-duplicates.

    "dev" maps were the first two benchmark rounds. Their failures were debugged on them, so they no longer count as
    unseen.
    """
    i = seed % 100
    return "train" if i < 8 else "val" if i < 10 else "test" if i < 12 else "dev" if i < 20 else "benchmark"


def seeds_of(family: str) -> list[int]:
    base = 100 * (list(FAMILIES).index(family) + 1)
    return [base + i for i in range(SEEDS_PER_FAMILY)]


def benchmark_seeds(family: str) -> list[int]:
    """Four further maps per family (20 in total), used only for the final benchmark."""
    base = 100 * (list(FAMILIES).index(family) + 1)
    return [base + i for i in range(20, 24)]
