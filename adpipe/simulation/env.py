"""MetaDrive environment with a synchronised RGB / semantic / depth / lidar rig."""
from pathlib import Path

import numpy as np
from metadrive.component.map.base_map import BaseMap
from metadrive.component.map.pg_map import MapGenerateMethod
from metadrive.component.sensors.depth_camera import DepthCamera
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.sensors.semantic_camera import SemanticCamera
from metadrive.constants import Semantics
from metadrive.engine.asset_loader import AssetLoader
from metadrive.envs import MetaDriveEnv
from metadrive.obs.observation_base import DummyObservation
from panda3d.core import NodePath, Shader

from .. import config as C
from ..control.longitudinal import pedal
from .env_types import Frame
from .navigation import crash_side, metadrive_route

_DRIVABLE = (Semantics.ROAD, Semantics.CROSSWALK)
_OBSTACLE = (Semantics.CAR, Semantics.TRUCK, Semantics.BUS, Semantics.PEDESTRIAN, Semantics.BIKE, Semantics.FENCE)


class AlignedSemanticCamera(SemanticCamera):
    """Semantic camera whose lane-line labels match what the RGB camera shows.

    MetaDrive stores road markings as numbers in a texture. A thin line that straddles two texels blends with the
    road to a value of about 15. The RGB shader draws anything below 16 as white paint, but the semantic shader calls
    everything from 14 up "road", so many dashes are visible in the image and missing from the labels.
    """
    THRESHOLDS = {"value < 14": "value < 16.0", "value < 23": "value < 26.0", "value < 31": "value < 34.0"}

    def _setup_effect(self) -> None:
        super()._setup_effect()
        folder = Path(AssetLoader.file_path("../shaders"))
        frag = (folder / "terrain_semantics.frag.glsl").read_text()
        for old, new in self.THRESHOLDS.items():
            if frag.count(old) != 1:
                raise RuntimeError(f"MetaDrive's semantic shader changed ('{old}' not found); re-check the labels")
            frag = frag.replace(old, new)
        node = NodePath("aligned_semantics")
        node.setShader(Shader.make(Shader.SL_GLSL, (folder / "terrain.vert.glsl").read_text(), frag))
        self.get_cam().node().setTagState(Semantics.TERRAIN.label, node.getState())


def make_env(family: str, seeds: list[int], *, ground_truth: bool = True, **overrides) -> MetaDriveEnv:
    f = C.FAMILIES[family]
    sensors = {"rgb": (RGBCamera, C.W, C.H)}
    if ground_truth:
        sensors |= {"sem": (AlignedSemanticCamera, C.W, C.H), "depth": (DepthCamera, C.W, C.H)}
    cfg = dict(
        image_observation=True, agent_observation=DummyObservation, stack_size=1, use_render=False,
        # Threaded culling can delay one camera by a frame relative to another.
        multi_thread_render=False,
        start_seed=min(seeds), num_scenarios=max(seeds) - min(seeds) + 1,
        map_config={
            BaseMap.GENERATE_TYPE: MapGenerateMethod.BIG_BLOCK_SEQUENCE,
            BaseMap.GENERATE_CONFIG: f["map"],
            BaseMap.LANE_WIDTH: C.LANE_WIDTH, BaseMap.LANE_NUM: f["lanes"],
        },
        traffic_density=f["density"], need_inverse_traffic=True, horizon=1500, store_map=False,
        sensors=sensors, vehicle_config=dict(image_source="rgb", show_navi_mark=False, show_navigation_arrow=False),
        interface_panel=[], show_interface=False, show_logo=False, show_fps=False, log_level=50,
    )
    env = MetaDriveEnv(cfg | overrides)
    return env


def linear_depth(d: np.ndarray) -> np.ndarray:
    """OpenGL depth-buffer value in [0, 1] -> metres."""
    n, f = C.NEAR, C.FAR
    return 2 * n * f / ((f + n) - (2 * d - 1) * (f - n))


def to_label(sem_bgr: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    code = sem_bgr.astype(np.uint32) @ np.array([1, 1 << 8, 1 << 16], np.uint32)
    enc = lambda s: (int(s.color[0]) << 16) | (int(s.color[1]) << 8) | int(s.color[2])
    out = np.zeros(code.shape, np.uint8)
    out[np.isin(code, [enc(s) for s in _DRIVABLE])] = C.DRIVABLE
    out[np.isin(code, [enc(s) for s in _OBSTACLE])] = C.OBSTACLE
    # MetaDrive clears the semantic buffer to pure white, which is also the LANE_LINE colour,
    # so sky would be labelled as lane line. Only accept white where something was actually drawn.
    out[(code == enc(Semantics.LANE_LINE)) & (depth_m < 0.95 * C.FAR)] = C.LANE_LINE
    return out


class _NoRender:
    """Stands in for engine.task_manager so env.step() skips its own render pass.

    MetaDrive renders inside step(), before the traffic managers have finished updating. capture()
    renders again afterwards, so the first pass is wasted work.
    """

    def __init__(self, tm):
        self._tm = tm

    def step(self):
        pass

    def __getattr__(self, name):
        return getattr(self._tm, name)


class SensorRig:
    def __init__(self, env, skip_step_render: bool = True):
        self.env = env
        tm = env.engine.task_manager
        if skip_step_render and not isinstance(tm, _NoRender):
            env.engine.task_manager = _NoRender(tm)
        self.cams = {k: env.engine.get_sensor(k) for k in ("rgb", "sem", "depth") if k in env.engine.sensors}
        for c in self.cams.values():
            c.get_lens().setFov(C.FOV_X_DEG)
            c.get_lens().setNearFar(C.NEAR, C.FAR)

    def capture(self) -> Frame:
        env, ego = self.env, self.env.agent
        for c in self.cams.values():
            c.track(ego.origin, C.CAM_POS, (0.0, C.CAM_PITCH_DEG, 0.0))
        env.engine.taskMgr.step()  # one render pass draws every camera from the same world state
        im = {k: c.perceive(to_float=(k == "depth")) for k, c in self.cams.items()}
        pts, _ = env.engine.get_sensor("lidar").perceive(
            ego, env.engine.physics_world.dynamic_world, C.LIDAR_RAYS, C.LIDAR_RANGE)
        frame = Frame(rgb=im["rgb"][..., ::-1].copy(), lidar=np.asarray(pts, np.float32) * C.LIDAR_RANGE)
        if "depth" in im:
            frame.depth = linear_depth(im["depth"][..., 0]).astype(np.float32)
            frame.label = to_label(im["sem"], frame.depth)
        return frame


class MetaDriveSim:
    """What the closed loop needs from a simulator. adpipe/carla_sim/world.py implements the same methods for CARLA."""

    OUTCOMES = ("arrive_dest", "crash_vehicle", "crash_object", "crash_building", "crash_sidewalk", "out_of_road")

    def __init__(self, env):
        self.env = env

    def reset(self, seed: int) -> None:
        self.env.reset(seed=seed)
        self.rig = SensorRig(self.env)

    @property
    def ego(self):
        """Has `position` (x, y), `heading_theta` and `speed`; x forward, y left, SI units."""
        return self.env.agent

    @property
    def start_offset(self) -> float:
        """Sideways distance from the route line to the centre of the lane the trip starts in."""
        return -C.LANE_WIDTH * self.env.agent.lane_index[2]

    def route(self) -> np.ndarray:
        return metadrive_route(self.env)

    def capture(self) -> Frame:
        return self.rig.capture()

    def step(self, steer: float, accel: float) -> str | None:
        """Advance one control period. steer in [-1, 1], positive left; accel in m/s^2. -> outcome if the drive ended."""
        _, _, term, trunc, info = self.env.step([steer, pedal(accel)])
        return next((k for k in self.OUTCOMES if info.get(k)), "timeout") if term or trunc else None

    def completion(self) -> float:
        return float(np.clip(self.env.agent.navigation.route_completion, 0, 1))

    def crash_side(self, speed: float) -> str:
        ego = self.env.agent
        return crash_side(speed, [ego.convert_to_local_coordinates(v.position, ego.position)
                                  for v in self.env.engine.traffic_manager.vehicles if v is not ego])
