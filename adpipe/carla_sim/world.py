"""CARLA behind the same interface as MetaDriveSim (adpipe/simulation/env.py).

Synchronous mode: the world moves only when told to. One control period of 0.1 s is two ticks of 0.05 s, and every sensor
image is matched to its tick by frame number, so camera, lidar and pose always belong to the same instant.
"""
import queue
from collections.abc import Callable
from dataclasses import dataclass

import carla
import numpy as np

from .. import config as C
from ..simulation.env_types import Frame
from ..simulation.navigation import crash_side
from . import route as R
from .frames import fill_road_plates, pose, to_bgr, to_depth, to_label, to_rgb, to_scan

TICK = 0.05
TICKS = round(C.DT / TICK)
HD_W, HD_H = 1920, 1152  # same shape as the stack's camera, so mask and image line up in the video
STYLE = "Cinematic"  # CARLA camera preset. The default one adds so much grain at 320x192 that markings vanish at dusk
LIDAR_Z = 1.8  # m above the road
EGO_MODEL = "vehicle.lincoln.mkz"
MAX_STEER = np.radians(40.0)  # what steer = 1 means to the stack

W = carla.WeatherParameters
WEATHER = {  # sun height in degrees; CARLA switches street lamps on at 0.8 degrees and below
    "noon": dict(cloudiness=15, sun_altitude_angle=55, sun_azimuth_angle=40),
    "overcast": dict(cloudiness=90, sun_altitude_angle=40, wetness=10),
    "sunset": dict(cloudiness=30, sun_altitude_angle=7, sun_azimuth_angle=120),
    "rain_day": dict(cloudiness=90, sun_altitude_angle=35, precipitation=50, precipitation_deposits=25, wetness=80),
    "rain_dusk": dict(cloudiness=70, sun_altitude_angle=0.5, sun_azimuth_angle=100, precipitation=40,
                      precipitation_deposits=25, wetness=90, fog_density=4),  # more standing water would hide the markings
    "wet_night": dict(cloudiness=40, sun_altitude_angle=-12, precipitation_deposits=25, wetness=85),
    # New entries go last: the recorder derives its random seed from the position in this table.
    "afternoon": dict(cloudiness=25, sun_altitude_angle=25, sun_azimuth_angle=220),
    "fog": dict(cloudiness=70, sun_altitude_angle=25, fog_density=30, fog_distance=5, wetness=30),
}


def weather(name: str) -> carla.WeatherParameters:
    w = W(**WEATHER[name])
    return w


@dataclass
class Ego:
    position: np.ndarray
    heading_theta: float
    speed: float


class Sensors:
    """Cameras and lidar on one vehicle, read in step with the world."""

    def __init__(self, world, car, *, ground_truth: bool = False, hd: bool = False, lidar: bool = True):
        self.data: dict = {}
        self.q, self.actors = {}, []
        bb = car.bounding_box
        self.centre_x = bb.location.x  # CARLA measures from the actor's origin, the stack from the car's centre
        # Wheels stand on the road, and so does the lower edge of the bounding box, to within the check in check.py.
        self.ground_z = bb.location.z - bb.extent.z
        lib = world.get_blueprint_library()
        cam = carla.Transform(
            carla.Location(x=self.centre_x + C.CAM_POS[1], y=C.CAM_POS[0], z=self.ground_z + C.CAM_HEIGHT),
            carla.Rotation(pitch=C.CAM_PITCH_DEG))

        def camera(name: str, kind: str, w: int, h: int, **attributes) -> None:
            bp = lib.find(f"sensor.camera.{kind}")
            for k, v in dict(image_size_x=w, image_size_y=h, fov=C.FOV_X_DEG, **attributes).items():
                if bp.has_attribute(k):
                    bp.set_attribute(k, str(v))
            self._add(world, name, bp, cam, car)

        camera("rgb", "rgb", C.W, C.H, post_process_profile=STYLE)
        if hd:
            camera("hd", "rgb", HD_W, HD_H, post_process_profile=STYLE)
        if ground_truth:
            camera("sem", "semantic_segmentation", C.W, C.H)
            camera("depth", "depth", C.W, C.H)
        if not lidar:
            return
        scanner = lib.find("sensor.lidar.ray_cast_semantic")
        for k, v in dict(channels=32, range=C.LIDAR_RANGE, points_per_second=32 * 720 * 20, rotation_frequency=1 / TICK,
                         upper_fov=5, lower_fov=-25).items():
            scanner.set_attribute(k, str(v))
        self._add(world, "lidar", scanner,
                  carla.Transform(carla.Location(x=self.centre_x, z=self.ground_z + LIDAR_Z)), car)

    def _add(self, world, name, bp, at, car) -> None:
        s = world.spawn_actor(bp, at, attach_to=car)
        self.q[name] = queue.Queue()
        s.listen(self.q[name].put)
        self.actors.append(s)

    def read(self, frame: int, timeout: float = 60.0) -> None:
        for k, q in self.q.items():
            while True:
                d = q.get(timeout=timeout)
                if d.frame == frame:
                    break
                if d.frame > frame:
                    raise RuntimeError(f"sensor {k} skipped tick {frame}")
            self.data[k] = d

    def frame(self) -> Frame:
        d = self.data
        out = Frame(rgb=to_rgb(d["rgb"].raw_data, C.W, C.H), lidar=to_scan(d["lidar"].raw_data, LIDAR_Z) if "lidar" in d else None)
        if "sem" in d:
            out.label = fill_road_plates(to_label(d["sem"].raw_data, C.W, C.H))
            out.depth = to_depth(d["depth"].raw_data, C.W, C.H)
        return out

    def hd(self) -> np.ndarray:
        return to_bgr(self.data["hd"].raw_data, HD_W, HD_H)

    def close(self) -> None:
        for s in self.actors:
            s.stop()
            s.destroy()


class Pedals:
    """Acceleration demand -> throttle or brake. Feed-forward plus a slow correction from the measured acceleration,
    because CARLA's cars shift gears and answer differently at every speed."""

    def __init__(self, full_throttle: float = 2.6, full_brake: float = 7.7, gain: float = 0.35):
        self.full_throttle, self.full_brake, self.gain = full_throttle, full_brake, gain
        self.offset, self.speed, self.measured = 0.0, None, 0.0

    def __call__(self, accel: float, speed: float) -> tuple[float, float]:
        """-> (throttle, brake)"""
        if self.speed is not None:
            self.measured += 0.4 * ((speed - self.speed) / C.DT - self.measured)
            if speed > 0.5 and abs(accel) < 4.0:  # an emergency stop is not the moment to learn
                self.offset = float(np.clip(self.offset + self.gain * (accel - self.measured) * C.DT, -1.5, 2.0))
        self.speed = speed
        if speed < 0.3 and accel <= 0:
            self.offset = 0.0
            return 0.0, 1.0  # hold the car
        a = accel + self.offset
        if accel < -4.0:
            a = min(a, accel)
        return (min(a / self.full_throttle, 1.0), 0.0) if a >= 0 else (0.0, min(-a / self.full_brake, 1.0))


class CarlaSim:
    def __init__(self, town: str, weather_name: str, *, host: str = "localhost", port: int = 2000, vehicles: int = 60,
                 length: float = 400.0, style: str = "random", hd: bool = False):
        self.client = carla.Client(host, port)
        self.client.set_timeout(300.0)  # loading a town takes minutes on the first start
        self.weather_name, self.vehicles, self.length, self.style, self.with_hd = weather_name, vehicles, length, style, hd
        self.world = self.client.load_world(town)
        self.before = self.world.get_settings()
        s = self.world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, TICK
        s.substepping, s.max_substep_delta_time, s.max_substeps = True, 0.01, 10
        self.world.apply_settings(s)
        self.tm = self.client.get_trafficmanager(8000)
        self.tm.set_synchronous_mode(True)
        self.world.set_weather(weather(weather_name))
        self.on_image: Callable[[np.ndarray], None] | None = None
        self.actors, self.sensors, self.car = [], None, None

    # --- interface shared with MetaDriveSim ---
    start_offset = 0.0  # the route line is the centre of the lane the trip starts in

    def reset(self, seed: int) -> None:
        self._clear()
        self.map = self.world.get_map()
        start, self.way = R.pick(self.map, self.map.get_spawn_points(), seed, self.length, self.style)
        self.line, self.near = R.line(self.way), 0
        lib = self.world.get_blueprint_library()
        bp = lib.find(EGO_MODEL)
        bp.set_attribute("role_name", "hero")
        self.car = self.world.spawn_actor(bp, start)
        self.actors.append(self.car)
        self._traffic(seed, start)
        phys = self.car.get_physics_control()
        self.wheel_limit = np.radians(max(w.max_steer_angle for w in phys.wheels))
        self.steer_curve = np.array([[p.x, p.y] for p in phys.steering_curve]) if len(phys.steering_curve) else None
        self.crashed = None
        hit = self.world.spawn_actor(lib.find("sensor.other.collision"), carla.Transform(), attach_to=self.car)
        hit.listen(self._on_hit)
        self.hit = hit
        self.sensors = Sensors(self.world, self.car, hd=self.with_hd)
        self.pedals = Pedals()
        self._lights()
        self._match_lights()
        for _ in range(30):  # let the car settle on its wheels and the camera exposure adapt
            self.car.apply_control(carla.VehicleControl(brake=1.0))
            self._tick()

    @property
    def ego(self) -> Ego:
        t, v = self.car.get_transform(), self.car.get_velocity()
        p, th = pose(t.location.x, t.location.y, t.rotation.yaw)
        d = np.array([np.cos(th), np.sin(th)])
        return Ego(p + self.sensors.centre_x * d, th, float(max(v.x * d[0] - v.y * d[1], 0.0)))

    def route(self) -> np.ndarray:
        return self.line

    def capture(self) -> Frame:
        return self.sensors.frame()

    def step(self, steer: float, accel: float) -> str | None:
        speed = self.ego.speed
        throttle, brake = self.pedals(accel, speed)
        self.car.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=self._wheel(steer, speed)))
        self._green_wave()
        for _ in range(TICKS):
            self._tick()
            if self.on_image:
                self.on_image(self.sensors.hd())
        if self.crashed:
            return self.crashed
        p = self.ego.position
        window = self.line[self.near:self.near + 15]
        d = np.linalg.norm(window - p, axis=1)
        self.near += int(d.argmin())
        if d.min() > 2.6:  # the car's centre has left its own lane by most of a metre
            return "out_of_road"
        return "arrive_dest" if self.near >= len(self.line) - 5 else None

    def completion(self) -> float:
        return min(1.0, self.near / (len(self.line) - 5))

    def crash_side(self, speed: float) -> str:
        e = self.ego
        c, s = np.cos(e.heading_theta), np.sin(e.heading_theta)
        others = []
        for a in self.world.get_actors().filter("vehicle.*"):
            if a.id != self.car.id:
                p = a.get_location()
                others.append((np.array([p.x, -p.y]) - e.position) @ np.array([[c, -s], [s, c]]))
        return crash_side(speed, others)

    # --- CARLA details ---
    def _tick(self) -> None:
        self.sensors.read(self.world.tick())

    def _wheel(self, steer: float, speed: float) -> float:
        """The stack asks for a wheel angle. CARLA scales its steering input by the wheel limit and by a curve over
        speed, so both are divided out. Positive is right in CARLA."""
        share = 1.0
        if self.steer_curve is not None:
            share = float(np.interp(speed * 3.6, self.steer_curve[:, 0], self.steer_curve[:, 1]))
        return float(np.clip(-steer * MAX_STEER / (self.wheel_limit * max(share, 0.1)), -1, 1))

    def _on_hit(self, event) -> None:
        kind = event.other_actor.type_id if event.other_actor else ""
        self.crashed = self.crashed or ("crash_vehicle" if kind.startswith(("vehicle", "walker")) else "crash_object")

    def _traffic(self, seed: int, start) -> None:
        self.tm.set_random_device_seed(seed)
        self.tm.set_global_distance_to_leading_vehicle(3.0)
        rng, lib = np.random.default_rng(seed), self.world.get_blueprint_library()
        cars = [b for b in lib.filter("vehicle.*")
                if b.has_attribute("base_type") and b.get_attribute("base_type").as_str() in ("car", "van", "truck", "bus")
                and "mining" not in b.id]
        cars.sort(key=lambda b: b.id)
        spots = sorted((p for p in self.map.get_spawn_points() if p.location.distance(start.location) > 12),
                       key=lambda p: np.linalg.norm(self.line - [p.location.x, -p.location.y], axis=1).min())
        spots = [spots[i] for i in rng.permutation(min(len(spots), 2 * self.vehicles))[:self.vehicles]]
        batch = []
        for p in spots:
            bp = cars[int(rng.integers(len(cars)))]
            bp.set_attribute("role_name", "autopilot")
            if bp.has_attribute("color"):
                options = bp.get_attribute("color").recommended_values
                bp.set_attribute("color", options[int(rng.integers(len(options)))])
            batch.append(carla.command.SpawnActor(bp, p).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, self.tm.get_port())))
        ids = [r.actor_id for r in self.client.apply_batch_sync(batch, True) if not r.error]
        self.others = [a for a in self.world.get_actors(ids)]
        for a in self.others:
            self.tm.update_vehicle_lights(a, True)
        self.actors += self.others

    def _lights(self) -> None:
        w = WEATHER[self.weather_name]
        if w["sun_altitude_angle"] < 10 or w.get("precipitation", 0) > 0:
            L = carla.VehicleLightState
            self.car.set_light_state(L(int(L.Position) | int(L.LowBeam)))

    def _match_lights(self) -> None:
        """Traffic lights along the route: (index on the route of the stop line, light)."""
        self.signals = []
        for light in self.world.get_actors().filter("traffic.traffic_light*"):
            best = None
            for w in light.get_stop_waypoints():
                d = np.linalg.norm(self.line - [w.transform.location.x, -w.transform.location.y], axis=1)
                i = int(d.argmin())
                if d[i] < 1.5 and self.way[i].lane_id * w.lane_id > 0 and (best is None or i < best):
                    best = i
            if best is not None:
                self.signals.append((best, light))

    def _green_wave(self) -> None:
        """The stack has no traffic-light detector, so lights turn green for it and red for everybody else at that
        junction. This is a limitation of the stack and is stated in the README."""
        for i, light in self.signals:
            if self.near - 25 < i < self.near + 70:
                for other in light.get_group_traffic_lights():
                    if other.id != light.id:
                        other.set_state(carla.TrafficLightState.Red)
                light.set_state(carla.TrafficLightState.Green)

    def _clear(self) -> None:
        if self.sensors:
            self.sensors.close()
            self.hit.stop()
            self.hit.destroy()
            self.sensors = None
        if self.actors:
            self.client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in self.actors], True)
        self.actors = []

    def close(self) -> None:
        self._clear()
        self.tm.set_synchronous_mode(False)
        self.world.apply_settings(self.before)


class CarlaHd:
    """HD camera for DashboardVideo."""
    FPS = round(1 / TICK)

    def __init__(self, sim: CarlaSim, on_image: Callable[[np.ndarray], None]):
        self.sim = sim
        sim.on_image = on_image

    def render(self) -> np.ndarray:
        return self.sim.sensors.hd()

    def close(self) -> None:
        self.sim.on_image = None
