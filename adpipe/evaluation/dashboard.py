"""4-panel telemetry video: camera, segmentation, bird's-eye view with lidar, live telemetry.

For people only. Nothing here feeds back into the stack.
"""
from collections import deque
from collections.abc import Callable

import cv2
import numpy as np

from .. import config as C
from ..planning.bev import FRONT, RES, X_MAX, Y_MAX
from ..planning.geometry import offset_path, pixel_of
from ..planning.lane import LanePoly
from ..safety_monitor.fusion import CORRIDOR, lidar_points
from ..safety_monitor.monitor import Mode
from ..simulation.faults import glare_mask
from .drive import Telemetry

K = 1.5  # all layout numbers below are for a 640 x 384 panel and are drawn at this scale
PW, PH = int(640 * K), int(384 * K)
BG, INK, DIM, RULE = (26, 21, 17), (245, 243, 240), (172, 163, 152), (66, 57, 49)
CLASS_BGR = np.array([(52, 45, 39), (122, 92, 62), (70, 215, 255), (72, 82, 240)], np.uint8)
ALPHA = np.array([0.0, 0.50, 0.95, 0.60], np.float32)  # how strongly each class is painted over the camera image
STATE_BGR = {Mode.NOMINAL: (92, 158, 46), Mode.DEGRADED: (20, 150, 235), Mode.SAFE_STOP: (40, 95, 225),
             Mode.AEB_ACTIVE: (48, 40, 218)}
LEFT, RIGHT, CENTRE, LIDAR = (255, 190, 80), (130, 225, 120), (255, 255, 255), (70, 165, 255)
PX_PER_M, Y_BOTTOM = 10.9, -5.0  # BEV panel scale; the panel shows 35 m of road and 5 m behind the bumper


def _s(*v: float) -> tuple[int, ...]:
    return tuple(int(round(K * a)) for a in v)


def _text(img: np.ndarray, s: str, x: float, y: float, size: float = 0.5, col=INK, thick: int = 1) -> None:
    cv2.putText(img, s, _s(x, y), cv2.FONT_HERSHEY_SIMPLEX, size * K, col, thick, cv2.LINE_AA)


def _box(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, col, r: float = 6) -> None:
    """Filled rectangle with rounded corners."""
    (x0, y0, x1, y1), r = _s(x0, y0, x1, y1), _s(r)[0]
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), col, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), col, -1)
    for p in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, p, r, col, -1, cv2.LINE_AA)


def _title(img: np.ndarray, s: str, note: str = "", note_col=DIM) -> None:
    """Caption on a dark strip along the top edge of a panel."""
    h = _s(26)[0]
    img[:h] = (img[:h] * 0.25 + np.array(BG) * 0.75).astype(np.uint8)
    _text(img, s, 12, 18, 0.46)
    if note:
        (w, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.46 * K, 1)
        _text(img, note, 12 + w / K + 14, 18, 0.42, note_col)


def _smooth_classes(mask: np.ndarray, warp) -> np.ndarray:
    """Enlarge a class map without staircase edges: enlarge each class softly, then take the strongest."""
    return np.stack([warp((mask == c).astype(np.float32)) for c in range(4)]).argmax(0)


def _bev_px(y_bumper, x_left) -> np.ndarray:
    u = PW / 2 - np.asarray(x_left) * PX_PER_M * K
    v = PH - (np.asarray(y_bumper) - Y_BOTTOM) * PX_PER_M * K
    return np.stack([u, v], -1).round().astype(np.int32)


def bev_panel(t: Telemetry) -> np.ndarray:
    img = np.full((PH, PW, 3), BG, np.uint8)
    if t.lane.bev is not None:
        s, (x0, y0) = PX_PER_M * RES * K, _bev_px(Y_MAX, X_MAX)
        M = np.float32([[s, 0, x0], [0, s, y0]])
        seen = cv2.warpAffine((t.lane.bev != 255).astype(np.float32), M, (PW, PH)) > 0.5
        cls = _smooth_classes(np.where(t.lane.bev == 255, 0, t.lane.bev),
                              lambda a: cv2.warpAffine(a, M, (PW, PH), flags=cv2.INTER_LINEAR))
        img[seen] = CLASS_BGR[cls][seen]
    for m in range(0, 36, 10):
        v = int(_bev_px(m, 0)[1])
        cv2.line(img, (0, v), (PW, v), RULE, 1)
        _text(img, f"{m} m", 8, v / K - 5, 0.4, DIM)
    traj = t.lane.trajectory[t.lane.trajectory[:, 0] > 0]
    if len(traj) > 1:  # corridor in which obstacles count
        a, b = offset_path(traj, CORRIDOR), offset_path(traj, -CORRIDOR)
        poly = np.vstack([_bev_px(a[:, 0] - FRONT, a[:, 1]), _bev_px(b[:, 0] - FRONT, b[:, 1])[::-1]])
        over = img.copy()
        cv2.fillPoly(over, [poly], STATE_BGR[Mode.AEB_ACTIVE] if t.mode is Mode.AEB_ACTIVE else (170, 130, 60), cv2.LINE_AA)
        img = cv2.addWeighted(over, 0.4, img, 0.6, 0)
        cv2.polylines(img, [_bev_px(traj[:, 0] - FRONT, traj[:, 1])], False, CENTRE, 3, cv2.LINE_AA)

    def boundary(f: LanePoly | None, col) -> None:
        if f:
            ys = np.linspace(0, f.y_max, 30)
            cv2.polylines(img, [_bev_px(ys, f.x(ys))], False, col, 4, cv2.LINE_AA)
    boundary(t.lane.left, LEFT)
    boundary(t.lane.right, RIGHT)
    if t.lidar is not None:
        for p in lidar_points(t.lidar):
            u, v = map(int, _bev_px(p[0] - FRONT, p[1]))
            if 0 <= u < PW and 0 <= v < PH:
                cv2.circle(img, (u, v), 5, LIDAR, -1, cv2.LINE_AA)
    half = C.EGO_WIDTH / 2
    (u0, v0), (u1, v1) = _bev_px(0, half) / K, _bev_px(-C.EGO_LENGTH, -half) / K
    _box(img, u0, v0, u1, v1, (235, 235, 235), 4)
    _box(img, 528, 32, 632, 114, BG, 4)  # keeps lidar hits out of the legend
    for i, (name, col) in enumerate((("left fit", LEFT), ("right fit", RIGHT), ("trajectory", CENTRE), ("lidar hit", LIDAR))):
        cv2.circle(img, _s(540, 46 + 19 * i), 6, col, -1, cv2.LINE_AA)
        _text(img, name, 551, 50 + 19 * i, 0.42)
    c = t.lane.centre
    _text(img, f"x = {c.a:+.4f} y^2 {c.b:+.3f} y {c.c:+.2f}" if c else "no markings: following route", 10, 372, 0.42, DIM)
    _title(img, "BIRD'S-EYE VIEW", "metres from bumper")
    return img


def _fault_note(t: Telemetry) -> str:
    return f"injected fault: {t.fault.replace('_', ' ')}" if t.fault != "none" else ""


def camera_panel(t: Telemetry, view: np.ndarray | None) -> np.ndarray:
    if view is None:
        img = np.full((PH, PW, 3), BG, np.uint8)
        _text(img, "NO SIGNAL", 262, 200, 0.8, DIM, 2)
    else:
        img = cv2.resize(view, (PW, PH), interpolation=cv2.INTER_AREA if view.shape[1] > PW else cv2.INTER_CUBIC)
    _title(img, "FRONT CAMERA", _fault_note(t), (90, 170, 255))
    return img


def _visible(path: np.ndarray) -> np.ndarray:
    """Part of the path from the bottom edge of the camera image to 32 m ahead."""
    path = path[(path[:, 0] > 0) & (path[:, 0] < 32)]
    if len(path) < 2 or path[-1, 0] < 5:
        return path[:0]
    first = np.array([3.6, np.interp(3.6, path[:, 0], path[:, 1])])
    return np.vstack([first, path[path[:, 0] > 3.8]])


def segmentation_panel(t: Telemetry, view: np.ndarray | None) -> np.ndarray:
    """The network's mask and the planned path, drawn over the camera image."""
    img = np.full((PH, PW, 3), BG, np.uint8) if view is None else cv2.resize(view, (PW, PH), interpolation=cv2.INTER_AREA)
    if t.seg is None:
        img = (img * 0.35).astype(np.uint8)
        _text(img, "NO NETWORK OUTPUT", 205, 200, 0.8, DIM, 2)
    else:
        cls = _smooth_classes(t.seg.mask, lambda a: cv2.resize(a, (PW, PH), interpolation=cv2.INTER_LINEAR))
        a = ALPHA[cls][..., None]
        img = (img * (1 - a) * 0.92 + CLASS_BGR[cls] * a).astype(np.uint8)
        if t.monitor_on and not t.camera_trusted:
            cv2.rectangle(img, (3, 3), (PW - 4, PH - 4), STATE_BGR[Mode.AEB_ACTIVE], 8)
            _box(img, 178, 176, 462, 214, STATE_BGR[Mode.AEB_ACTIVE])
            _text(img, "REJECTED BY MONITOR", 196, 202, 0.7, INK, 2)
        else:
            path = _visible(t.lane.trajectory)
            if len(path) > 2:
                edge = [np.array([pixel_of(*p) for p in offset_path(path, d)]) for d in (0.45, -0.45)]
                poly = ((np.vstack([edge[0], edge[1][::-1]]) + 0.5) * PW / C.W).round().astype(np.int32)
                over = img.copy()
                cv2.fillPoly(over, [poly], (150, 235, 120), cv2.LINE_AA)
                img = cv2.addWeighted(over, 0.6, img, 0.4, 0)
    _title(img, "SEGMENTATION + PLANNED PATH", _fault_note(t), (90, 170, 255))
    return img


class Dashboard:
    HISTORY = 100

    def __init__(self) -> None:
        self.v, self.target = deque(maxlen=self.HISTORY), deque(maxlen=self.HISTORY)
        self.ms: deque[float] = deque(maxlen=10)

    def _telemetry(self, t: Telemetry) -> np.ndarray:
        img = np.full((PH, PW, 3), BG, np.uint8)
        _box(img, 14, 36, 626, 88, STATE_BGR[t.mode] if t.monitor_on else (95, 90, 85))
        _text(img, t.mode.name if t.monitor_on else "MONITOR OFF", 30, 71, 0.95, INK, 3)
        why = t.aeb_reason if t.mode is Mode.AEB_ACTIVE else ", ".join(t.checks).replace("_", " ")
        why = {"confidence": "low network confidence", "missed": "camera missed an obstacle",
               "collision": "collision ahead"}.get(why, why)
        if t.monitor_on:
            _text(img, why, 300, 68, 0.52)
        fps = f"{1000 / np.mean(self.ms):.0f}" if t.seg and self.ms else "--"
        gap = f"{t.lead.gap:.1f} m" if np.isfinite(t.lead.gap) else "clear"
        cells = [("SPEED", f"{t.speed * 3.6:.0f} km/h"), ("TARGET", f"{t.target_speed * 3.6:.0f} km/h"),
                 ("ACCEL", f"{t.accel:+.1f} m/s2"), ("INFERENCE", f"{fps} FPS"),
                 ("LEAD", gap), ("SENSORS", t.lead.agreement.value.replace("_", " ")),
                 ("CONFIDENCE", f"{t.seg.confidence:.1f}" if t.seg else "--"),
                 ("LANE FROM", "markings" if t.lane.centre else "route")]
        for i, (k, v) in enumerate(cells):
            x, y = 18 + 155 * (i % 4), 114 + 54 * (i // 4)
            _text(img, k, x, y, 0.38, DIM)
            _text(img, v, x, y + 24, 0.62)
        deg = np.degrees(t.steer_rad)
        _text(img, "STEERING", 18, 226, 0.38, DIM)
        _text(img, f"{abs(deg):.1f} deg {'left' if deg > 0.05 else 'right' if deg < -0.05 else ''}", 18, 250, 0.62)
        mid, y = 400, 242
        cv2.line(img, _s(180, y), _s(620, y), RULE, 10, cv2.LINE_AA)
        cv2.line(img, _s(mid, y), _s(np.clip(mid - deg / 30 * 220, 180, 620), y), LEFT, 10, cv2.LINE_AA)
        cv2.line(img, _s(mid, y - 9), _s(mid, y + 9), INK, 2)
        _text(img, "SPEED (white) / TARGET (blue), last 10 s", 18, 284, 0.38, DIM)
        top, bot = 294, 370
        cv2.line(img, _s(18, bot), _s(622, bot), RULE, 2)
        for series, col in ((self.target, LEFT), (self.v, INK)):
            if len(series) > 1:
                xs = 18 + np.arange(len(series)) * 604 / (self.HISTORY - 1)
                ys = bot - np.clip(np.array(series) / 11.0, 0, 1) * (bot - top)
                cv2.polylines(img, [(np.stack([xs, ys], 1) * K).astype(np.int32)], False, col, 3, cv2.LINE_AA)
        _title(img, "TELEMETRY")
        return img

    def panels(self, t: Telemetry, view: np.ndarray | None) -> list[np.ndarray]:
        """All four panels for one control cycle. `view` is the camera image to show, BGR, any resolution."""
        self.v.append(t.speed)
        self.target.append(t.target_speed)
        if t.seg:
            self.ms.append(t.seg.latency_ms)
        return [camera_panel(t, view), segmentation_panel(t, view), bev_panel(t), self._telemetry(t)]

    @staticmethod
    def compose(p: list[np.ndarray]) -> np.ndarray:
        out = np.vstack([np.hstack(p[:2]), np.hstack(p[2:])])
        out[:, PW - 1:PW + 1] = out[PH - 1:PH + 1] = 0
        return out

    def render(self, t: Telemetry) -> np.ndarray:
        """One dashboard image from what the stack itself received, without the HD camera."""
        return self.compose(self.panels(t, None if t.rgb is None else t.rgb[..., ::-1]))


class FaultView:
    """Applies the injected camera fault to the HD image, so the video shows what the stack had to work with."""

    def __init__(self) -> None:
        self.last: np.ndarray | None = None

    def __call__(self, img: np.ndarray, fault: str, stack_rgb: np.ndarray | None) -> np.ndarray | None:
        if fault == "camera_lost":
            return None
        if fault == "camera_freeze" and self.last is not None:
            return self.last
        if fault == "camera_glare":
            a = cv2.resize(glare_mask(), img.shape[1::-1], interpolation=cv2.INTER_LINEAR)[..., None]
            img = (img * (1 - a) + 255 * a).astype(np.uint8)
        elif fault in ("camera_blackout", "camera_noise") and stack_rgb is not None:
            img = cv2.resize(stack_rgb[..., ::-1], img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        self.last = img
        return img


class DashboardVideo:
    """Callable for run_episode(on_frame=...). Real-time H.264: camera at `fps`, the other panels at the 10 Hz of the stack."""

    def __init__(self, path: str, camera: Callable, fps: int) -> None:
        """`camera(on_image)` returns an object with render() -> BGR image and close(). It also calls on_image with
        every image between two control steps, so that motion looks smooth."""
        import imageio.v2 as imageio

        self.dash, self.now, self.shown = Dashboard(), None, []
        self.camera, self.fault_view, self.hd = camera, FaultView(), None
        self.w = imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=2,
                                    output_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"])

    def __call__(self, t: Telemetry) -> None:
        if self.hd is None:  # the simulator may create its renderer only on the first reset
            self.hd = self.camera(self._between)
        self.now = t
        self.shown = self.dash.panels(t, self.fault_view(self.hd.render(), t.fault, t.rgb))

    def _between(self, img: np.ndarray) -> None:
        if self.now is None:
            return
        self.shown[0] = camera_panel(self.now, self.fault_view(img, self.now.fault, self.now.rgb))
        self.w.append_data(self.dash.compose(self.shown)[..., ::-1])

    def close(self) -> None:
        if self.hd:
            self.hd.close()
        self.w.close()
