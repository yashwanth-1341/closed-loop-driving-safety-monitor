"""Export the trained network to ONNX, prove it matches PyTorch, and benchmark latency.

Usage: python -m adpipe.perception.export
"""
import argparse
import json
import platform
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .. import config as C
from ..perception.dataset import load_split
from ..perception.model import load_checkpoint


def bench(fn, n=200, warmup=30) -> dict:
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1e3)
    t = np.array(t)
    return dict(mean_ms=t.mean(), p50_ms=np.percentile(t, 50), p95_ms=np.percentile(t, 95),
                p99_ms=np.percentile(t, 99), max_ms=t.max(), fps=1e3 / t.mean())


def session(path, provider: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if provider == "coreml":
        prov = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL",
                                             "RequireStaticInputShapes": "1"}), "CPUExecutionProvider"]
    else:
        prov = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), so, providers=prov)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=C.SEG.name)
    a = ap.parse_args()
    out = C.RUNS / a.run
    model = load_checkpoint(out / "best.pt")
    path = out / "segnet.onnx"
    dummy = torch.zeros(1, 3, C.H, C.W)
    torch.onnx.export(model, (dummy,), str(path), input_names=["rgb"], output_names=["logits"],
                      opset_version=18, dynamo=True, external_data=False)
    onnx.checker.check_model(str(path))

    x, _, _ = load_split("test")
    x = x[:: max(1, len(x) // 50)][:50].float() / 255
    report = dict(machine=f"{platform.machine()} {platform.platform()}", input=[1, 3, C.H, C.W],
                  params_M=sum(p.numel() for p in model.parameters()) / 1e6,
                  onnx_MB=path.stat().st_size / 1e6, parity={}, latency={})
    with torch.no_grad():
        ref = torch.cat([model(i[None]) for i in x]).numpy()
    one = x[:1].numpy()
    for prov in ("cpu", "coreml"):
        s = session(path, prov)
        got = np.concatenate([s.run(None, {"rgb": i[None].numpy()})[0] for i in x])
        report["parity"][f"onnx_{prov}"] = dict(max_abs_logit_diff=float(np.abs(got - ref).max()),
                                                argmax_agreement=float((got.argmax(1) == ref.argmax(1)).mean()))
        report["latency"][f"onnx_{prov}"] = bench(lambda: s.run(None, {"rgb": one}))
    if torch.backends.mps.is_available():
        m, xi = model.to("mps"), x[:1]

        def step():  # includes the copy to and from the GPU, which a real pipeline also pays
            with torch.no_grad():
                m(xi.to("mps")).argmax(1).cpu()
        report["latency"]["torch_mps"] = bench(step)
    (out / "export_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
