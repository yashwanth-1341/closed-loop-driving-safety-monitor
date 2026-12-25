"""Stand-in for a CARLA server: real road network and real carla data types, but a simple car model and cameras that draw
flat road, markings and box-shaped vehicles. It exists to catch wrong signs, units and call order without a GPU."""
import struct
from types import SimpleNamespace as NS

import carla
import cv2
import numpy as np

from adpipe import config as C
from adpipe.carla_sim import frames as F
from adpipe.planning.geometry import GROUND_X, GROUND_Y

RES = 0.1
BRIGHT = np.full(256, 90, np.uint8)
BRIGHT[[1, 24, 14, 11]] = 110, 230, 40, 210


class Raster:
    """Semantic tags of the ground, seen from above."""

    def __init__(self, m):
        wp = m.generate_waypoints(0.5)
        p = np.array([(w.transform.location.x, -w.transform.location.y) for w in wp])
        self.lo = p.min(0) - 10
        size = np.ceil((p.max(0) + 10 - self.lo) / RES).astype(int)
        self.im = np.full((size[1], size[0]), 2, np.uint8)  # pavement
        for q in self.cell(p):
            cv2.circle(self.im, tuple(map(int, q)), 18, 1, -1)
        for w, q in zip(wp, p):
            if w.is_junction:
                continue
            yaw = -np.radians(w.transform.rotation.yaw)
            left = np.array([-np.sin(yaw), np.cos(yaw)]) * w.lane_width / 2
            for mark, e in ((w.left_lane_marking, q + left), (w.right_lane_marking, q - left)):
                if mark and mark.type != carla.LaneMarkingType.NONE:
                    cv2.circle(self.im, tuple(map(int, self.cell(e))), 1, 24, -1)

    def cell(self, p):
        return ((np.asarray(p) - self.lo) / RES).astype(int)

    def tags(self, p):
        c = self.cell(np.nan_to_num(p, nan=-1e6, posinf=-1e6, neginf=-1e6))
        ok = (c >= 0).all(-1) & (c[..., 0] < self.im.shape[1]) & (c[..., 1] < self.im.shape[0])
        out = np.full(p.shape[:-1], 11, np.uint8)
        out[ok] = self.im[c[ok][:, 1], c[ok][:, 0]]
        return out


class Attr(NS):
    def as_str(self):
        return self.value


class Blueprint:
    def __init__(self, i, **a):
        self.id, self.a = i, a

    def has_attribute(self, k):
        return True if self.id.startswith("sensor") else k in self.a

    def get_attribute(self, k):
        return Attr(value=self.a[k], recommended_values=["1,2,3"])

    def set_attribute(self, k, v):
        assert isinstance(v, str), (k, v)
        self.a[k] = v


class Library:
    def find(self, i):
        return Blueprint(i, base_type="car") if i.startswith("vehicle") else Blueprint(i)

    def filter(self, _):
        return [self.find("vehicle.tesla.model3")]


class Car:
    """Kinematic bicycle in CARLA's left-handed frame. Origin 0.1 m behind the centre, to catch a forgotten offset."""
    WB, OFFSET, LIMIT = C.WHEELBASE, 0.1, 70.0

    def __init__(self, world, bp, t):
        self.world, self.id, self.type_id, self.control = world, len(world.actors) + 1, bp.id, carla.VehicleControl()
        self.place(t)
        self.bounding_box = carla.BoundingBox(carla.Location(x=self.OFFSET, z=0.75),
                                              carla.Vector3D(C.EGO_LENGTH / 2, C.EGO_WIDTH / 2, 0.75))

    def place(self, t):
        yaw = np.radians(t.rotation.yaw)
        self.rear = np.array([t.location.x, t.location.y]) + (self.OFFSET - self.WB / 2) * np.array([np.cos(yaw), np.sin(yaw)])
        self.yaw, self.v = yaw, 0.0

    def get_physics_control(self):
        curve = [carla.Vector2D(0, 1.0), carla.Vector2D(60, 0.7)]
        return NS(wheels=[NS(max_steer_angle=self.LIMIT)] * 4, steering_curve=curve)

    def apply_control(self, c):
        self.control = c

    def set_light_state(self, s):
        self.lights = s

    def set_simulate_physics(self, on):
        pass

    def set_transform(self, t):
        self.place(t)

    def advance(self, dt):
        c = self.control
        a = c.throttle * 3.0 - c.brake * 8.0 - 0.2
        self.v = max(self.v + a * dt, 0.0)
        share = np.interp(self.v * 3.6, [0, 60], [1.0, 0.7])
        self.yaw += self.v * np.tan(c.steer * np.radians(self.LIMIT) * share) / self.WB * dt
        self.rear = self.rear + self.v * dt * np.array([np.cos(self.yaw), np.sin(self.yaw)])

    @property
    def centre(self):
        return self.rear + self.WB / 2 * np.array([np.cos(self.yaw), np.sin(self.yaw)])

    def get_transform(self):
        o = self.centre - self.OFFSET * np.array([np.cos(self.yaw), np.sin(self.yaw)])
        return carla.Transform(carla.Location(x=float(o[0]), y=float(o[1])), carla.Rotation(yaw=float(np.degrees(self.yaw))))

    def get_location(self):
        return self.get_transform().location

    def get_velocity(self):
        return carla.Vector3D(self.v * np.cos(self.yaw), self.v * np.sin(self.yaw), 0)


class Sensor:
    def __init__(self, world, bp, t, car):
        self.world, self.kind, self.a, self.car, self.cb = world, bp.id, bp.a, car, None
        if "camera" in bp.id:  # the rig must end up exactly where the stack's geometry expects it
            assert np.isclose(t.location.z, C.CAM_HEIGHT) and np.isclose(t.rotation.pitch, C.CAM_PITCH_DEG)
            assert np.isclose(t.location.x, Car.OFFSET + C.CAM_POS[1])

    def listen(self, cb):
        self.cb = cb

    def stop(self):
        self.cb = None

    def destroy(self):
        pass

    def fire(self, frame):
        if self.kind == "sensor.other.collision" or self.cb is None:
            return
        self.cb(NS(frame=frame, raw_data=self.lidar() if "lidar" in self.kind else self.image()))

    def local(self, other):
        d, th = (other.centre - self.car.centre) * [1, -1], -self.car.yaw
        return np.array([d @ [np.cos(th), np.sin(th)], d @ [-np.sin(th), np.cos(th)]])

    def image(self):
        th, o = -self.car.yaw, self.car.centre * [1, -1]
        x, y = GROUND_X, GROUND_Y
        tags = self.world.raster.tags(np.stack([o[0] + x * np.cos(th) - y * np.sin(th),
                                                o[1] + x * np.sin(th) + y * np.cos(th)], -1))
        for a in self.world.cars:
            if a is not self.car:
                p = self.local(a)
                if 5 < p[0] < 60:
                    from adpipe.planning.geometry import pixel_of
                    (u, v), half = pixel_of(p[0] - 2.4, p[1]), 0.95 * C.W / 2 / np.tan(np.radians(35)) / (p[0] - 2.4)
                    tags[max(int(v - 1.6 * half), 0):max(int(v), 0), max(int(u - half), 0):max(int(u + half), 0)] = 14
        w, h = int(self.a["image_size_x"]), int(self.a["image_size_y"])
        im = np.zeros((C.H, C.W, 4), np.uint8)
        im[..., 2] = tags
        # Bright enough, and noisy enough not to look frozen, for the monitor's checks of the raw image.
        im[..., 1] = np.random.default_rng().integers(0, 20, tags.shape) + BRIGHT[tags]
        im[..., 0] = BRIGHT[tags]
        return cv2.resize(im, (w, h), interpolation=cv2.INTER_NEAREST).tobytes()

    def lidar(self):
        out = b""
        for a in self.world.cars:
            if a is not self.car:
                p = self.local(a)
                for dy in np.linspace(-0.9, 0.9, 25):
                    out += struct.pack("<ffffII", p[0] - 2.4, -(p[1] + dy), -1.0, 1.0, a.id, 14)
        return out + struct.pack("<ffffII", 8.0, 0.0, -1.8, 1.0, 0, F.ROADS)


class World:
    def __init__(self, m, obstacle=None):
        self.map, self.raster, self.actors, self.cars, self.sensors = m, Raster(m), [], [], []
        self.frame, self.settings, self.lib = 0, carla.WorldSettings(), Library()

    def get_settings(self):
        return self.settings

    def apply_settings(self, s):
        self.settings = s

    def get_blueprint_library(self):
        return self.lib

    def get_map(self):
        points = [w.transform for w in self.map.generate_waypoints(12.0) if not w.is_junction]
        return NS(name=self.map.name, get_spawn_points=lambda: points, get_waypoint=self.map.get_waypoint,
                  generate_waypoints=self.map.generate_waypoints)

    def set_weather(self, w):
        assert isinstance(w, carla.WeatherParameters)

    def spawn_actor(self, bp, t, attach_to=None):
        if bp.id.startswith("sensor"):
            s = Sensor(self, bp, t, attach_to)
            self.sensors.append(s)
            return s
        c = Car(self, bp, t)
        self.actors.append(c)
        self.cars.append(c)
        return c

    try_spawn_actor = spawn_actor

    def get_actors(self, ids=None):
        class L(list):
            def filter(s, pat):
                return [a for a in s if a.type_id.startswith(pat.split("*")[0])]
        return L(a for a in self.actors if ids is None or a.id in ids)

    def tick(self):
        self.frame += 1
        for c in self.cars:
            c.advance(self.settings.fixed_delta_seconds)
        for s in self.sensors:
            s.fire(self.frame)
        return self.frame


def client(m):
    world = World(m)
    tm = NS(set_synchronous_mode=lambda b: None, set_random_device_seed=lambda s: None, get_port=lambda: 8000,
            set_global_distance_to_leading_vehicle=lambda d: None, update_vehicle_lights=lambda a, b: None)

    def batch(commands, _):
        gone = {c.actor_id for c in commands if isinstance(c, carla.command.DestroyActor)}
        world.actors = [a for a in world.actors if a.id not in gone]
        world.cars = [a for a in world.cars if a.id not in gone]
        return []
    c = NS(set_timeout=lambda t: None, load_world=lambda t: world, get_trafficmanager=lambda p: tm, apply_batch_sync=batch)
    return c, world
