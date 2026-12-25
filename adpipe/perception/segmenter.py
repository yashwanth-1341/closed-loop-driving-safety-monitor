"""The only learned component. RGB in, class mask + confidence out. It never sees or issues commands."""
import time
from dataclasses import dataclass

import numpy as np

from .. import config as C

ONNX_PATH = C.SEG / "segnet.onnx"


@dataclass
class SegResult:
    mask: np.ndarray  # (H, W) uint8 class ids
    confidence: float  # 5th percentile of the winning logit over the lower half (road region)
    latency_ms: float


class Segmenter:
    def __init__(self, path=ONNX_PATH, threads: int = 2, cpu_clock: bool = False):
        """cpu_clock: report CPU time of this thread instead of wall time. Batch evaluation runs several simulators
        at once, and waiting for a busy core must not count as the network missing its deadline."""
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1 if cpu_clock else threads
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # do not burn cores while idle
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.clock = time.thread_time if cpu_clock else time.perf_counter

    def __call__(self, rgb: np.ndarray) -> SegResult:
        t = self.clock()
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
        z = self.sess.run(None, {"rgb": x})[0][0]
        conf = float(np.percentile(z[:, C.H // 2:].max(0), 5))
        return SegResult(z.argmax(0).astype(np.uint8), conf, (self.clock() - t) * 1e3)
