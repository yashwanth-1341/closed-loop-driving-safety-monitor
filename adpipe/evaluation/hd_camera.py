"""High-resolution camera for videos. Same pose and lens as the stack's camera, but the stack never sees its images."""
from collections.abc import Callable

import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera
from panda3d.core import CardMaker, NodePath, PNMImage, Texture, TransparencyAttrib

from .. import config as C

SCALE = 6  # rendered at 1920 x 1152 and averaged down in the video, on top of 4x multisampling
SENSORS = {"rgb": (RGBCamera, C.W, C.H), "hd": (RGBCamera, C.W * SCALE, C.H * SCALE)}
PHYSICS_PER_FRAME = 2  # one image every 2 physics steps of 0.02 s = 25 frames per second
FPS = 25


def _shadow_card() -> NodePath:
    """Unit square on the ground, black, opaque in the middle and fading out towards the edge."""
    n = 64
    img = PNMImage(n, n, 2)
    c = np.abs((np.arange(n) + 0.5) / n * 2 - 1)
    for i in range(n):
        for k in range(n):
            edge = np.clip((1 - np.array([c[i], c[k]])) / 0.42, 0, 1)
            img.setAlpha(i, k, float(0.72 * np.prod(edge * edge * (3 - 2 * edge))))
    tex = Texture("contact_shadow")
    tex.load(img)
    maker = CardMaker("contact_shadow")
    maker.setFrame(-0.5, 0.5, -0.5, 0.5)
    holder = NodePath("contact_shadow")
    card = holder.attachNewNode(maker.generate())
    card.setP(-90)  # CardMaker draws upright cards
    card.setTexture(tex)
    card.setShaderOff(100)
    card.setLightOff(100)
    card.setTransparency(TransparencyAttrib.MAlpha)
    card.setDepthWrite(False)
    card.setTwoSided(True)
    return holder


class HdCamera:
    """Renders on demand and, through `on_image`, between the control steps so that motion looks smooth."""

    def __init__(self, env, on_image: Callable[[np.ndarray], None]):
        self.env, self.on_image, self.count = env, on_image, 0
        self.shadow = _shadow_card()
        self.cam = env.engine.get_sensor("hd")
        self.cam.get_lens().setFov(C.FOV_X_DEG)
        self.cam.get_lens().setNearFar(C.NEAR, 50_000.0)  # far enough for the sky, which the stack's camera cuts off
        self._physics = env.engine.step_physics_world
        env.engine.step_physics_world = self._step

    def _step(self) -> None:
        self._physics()
        self.count += 1
        if self.count % PHYSICS_PER_FRAME == 0:
            self.on_image(self.render())

    def render(self) -> np.ndarray:
        """-> BGR image. The shadows exist only while this image is drawn: the stack's camera must see exactly what it
        saw in training."""
        self.cam.track(self.env.agent.origin, C.CAM_POS, (0.0, C.CAM_PITCH_DEG, 0.0))
        shadows = self._add_shadows()
        self.env.engine.taskMgr.step()
        for s in shadows:
            s.removeNode()
        return self.cam.perceive(to_float=False).copy()

    def _add_shadows(self) -> list[NodePath]:
        """Soft dark patch under every other vehicle. MetaDrive's own shadows do not show up in off-screen rendering
        (checked on macOS), and without any contact shadow the cars seem to float."""
        ego, out = self.env.agent, []
        ground = ego.origin.getZ(self.env.engine.render) + C.CAM_POS[2] - C.CAM_HEIGHT + 0.03
        for v in self.env.engine.traffic_manager.vehicles:
            if v is ego or np.linalg.norm(v.position - ego.position) > 120:
                continue
            s = self.shadow.copyTo(self.env.engine.render)
            s.setPosHpr(v.position[0] + 0.25, v.position[1] - 0.25, ground, np.degrees(v.heading_theta), 0, 0)
            s.setScale(v.LENGTH * 1.35, v.WIDTH * 1.55, 1)
            out.append(s)
        return out

    def close(self) -> None:
        self.env.engine.step_physics_world = self._physics
