"""Choose the AEB confidence threshold from data instead of by feel.

Usage: python -m adpipe.perception.calibrate
Compares clean validation frames with the same frames under increasing glare and writes runs/seg/confidence.json.
"""
import json

import numpy as np

from .. import config as C
from ..simulation.faults import glare
from .dataset import load_split
from .segmenter import Segmenter


def main() -> None:
    x, y, _ = load_split("val")
    x, y = x[::5].permute(0, 2, 3, 1).numpy(), y[::5].numpy()
    seg, report = Segmenter(threads=4), {}
    for strength in (0.0, 0.5, 0.7, 0.9, 1.1):
        conf, iou = [], []
        for rgb, label in zip(x, y):
            r = seg(glare(rgb, strength))
            pred, true = r.mask == C.DRIVABLE, label == C.DRIVABLE
            conf.append(r.confidence)
            iou.append((pred & true).sum() / (pred | true).sum())
        report[strength] = np.array(conf), float(np.median(iou))
    clean = report[0.0][0]
    threshold = round(0.9 * float(clean.min()), 2)  # margin: drives see far more frames than this sample
    out = dict(threshold=threshold, clean_min=float(clean.min()), clean_median=float(np.median(clean)),
               frames=len(clean), glare={str(k): dict(road_iou=i, median_confidence=float(np.median(c)),
                                                      flagged=float((c < threshold).mean()))
                                         for k, (c, i) in report.items()})
    (C.SEG / "confidence.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
