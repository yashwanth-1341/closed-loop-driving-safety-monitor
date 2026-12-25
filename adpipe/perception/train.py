"""Phase 2: train the segmentation network on the Apple GPU and score it on held-out maps.

Usage: python -m adpipe.perception.train [--epochs 15]
"""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from .. import config as C
from ..perception.dataset import load_split
from ..perception.model import SegNet, load_checkpoint


def augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs on the GPU. x is float RGB in [0, 1]."""
    b, dev = x.shape[0], x.device
    r = lambda lo, hi: torch.empty(b, 1, 1, 1, device=dev).uniform_(lo, hi)
    flip = torch.rand(b, device=dev) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    y = torch.where(flip.view(-1, 1, 1), y.flip(2), y)
    x = x * r(0.6, 1.4)  # exposure
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * r(0.7, 1.3) + m  # contrast
    x = x * torch.empty(b, 3, 1, 1, device=dev).uniform_(0.92, 1.08)  # white balance
    x = x + torch.randn_like(x) * r(0.0, 0.04)  # sensor noise
    return x.clamp(0, 1), y


def confusion(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    n = len(C.CLASSES)
    return torch.bincount((y.long() * n + pred.long()).flatten().cpu(), minlength=n * n).view(n, n)


def scores(cm: torch.Tensor) -> dict:
    cm = cm.double()
    tp = cm.diag()
    iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp(min=1)
    rec = tp / cm.sum(1).clamp(min=1)
    return dict(mIoU=iou.mean().item(),
                road_obstacle_mIoU=iou[[C.DRIVABLE, C.OBSTACLE]].mean().item(),
                pixel_acc=(tp.sum() / cm.sum()).item(),
                IoU=dict(zip(C.CLASSES, iou.tolist())), recall=dict(zip(C.CLASSES, rec.tolist())))


@torch.no_grad()
def evaluate(model, x, y, dev, families=None, bs=32):
    model.eval()
    total, per = torch.zeros(4, 4, dtype=torch.long), {}
    for i in range(0, len(x), bs):
        pred = model(x[i:i + bs].to(dev).float() / 255).argmax(1).cpu()
        if families is None:
            total += confusion(pred, y[i:i + bs])
        else:
            for k in range(len(pred)):
                c = confusion(pred[k], y[i + k])
                total += c
                per[families[i + k]] = per.get(families[i + k], 0) + c
    out = scores(total)
    if families is not None:
        out["per_family"] = {f: scores(c) for f, c in per.items()}
        out["confusion_rows_true_cols_pred"] = total.tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop early, for smoke tests")
    ap.add_argument("--out", default=C.SEG.name, help="run name under runs/")
    ap.add_argument("--init", help="checkpoint to start from (fine-tuning)")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = C.RUNS / a.out
    out.mkdir(parents=True, exist_ok=True)

    xtr, ytr, _ = load_split("train")
    xva, yva, _ = load_split("val")
    print(f"device={dev} train={len(xtr)} val={len(xva)}", flush=True)
    # Lane lines and vehicles are ~2% of pixels each, so plain cross-entropy would neglect them.
    freq = torch.bincount(ytr[::7].flatten().long(), minlength=4).float().clamp(min=1)  # a class may be absent
    weight = (freq.sum() / freq).pow(0.4)
    weight = (weight / weight.mean()).to(dev)
    print("class share", (freq / freq.sum()).tolist(), "loss weight", weight.tolist(), flush=True)

    model = (load_checkpoint(a.init).train() if a.init else SegNet()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    steps = a.epochs * (len(xtr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    log, best, t0 = [], -1.0, time.time()
    for ep in range(a.epochs):
        model.train()
        perm, run, te = torch.randperm(len(xtr)), 0.0, time.time()
        for b in range(len(xtr) // a.bs):
            idx = perm[b * a.bs:(b + 1) * a.bs]
            x, y = augment(xtr[idx].to(dev).float() / 255, ytr[idx].to(dev).long())
            logits = model(x)
            ce = F.cross_entropy(logits, y, weight=weight)
            p, oh = logits.softmax(1), F.one_hot(y, 4).permute(0, 3, 1, 2).float()
            dice = 1 - ((2 * (p * oh).sum((0, 2, 3)) + 1) / ((p + oh).sum((0, 2, 3)) + 1)).mean()
            loss = ce + dice
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} in epoch {ep}, batch {b}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if b % 20 == 0:
                run = loss.item()
            if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
                break
        s = evaluate(model, xva, yva, dev)
        log.append(dict(epoch=ep, loss=run, seconds=time.time() - te, **s))
        print(f"ep {ep:2d} loss {run:.3f} val mIoU {s['mIoU']:.4f} IoU "
              + " ".join(f"{k}={v:.3f}" for k, v in s["IoU"].items()) + f" ({time.time() - te:.0f}s)", flush=True)
        if s["mIoU"] > best:
            best = s["mIoU"]
            torch.save(dict(model=model.state_dict(), epoch=ep, val=s), out / "best.pt")
        (out / "train_log.json").write_text(json.dumps(log, indent=1))
        if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
            break

    # The test maps are touched exactly once, with the checkpoint chosen on validation.
    del xtr, ytr
    xte, yte, fam = load_split("test")
    res = evaluate(load_checkpoint(out / "best.pt").to(dev), xte, yte, dev, fam)
    (out / "test_metrics.json").write_text(json.dumps(res, indent=1))
    print("TEST", json.dumps({k: res[k] for k in ("mIoU", "road_obstacle_mIoU", "IoU", "recall")}, indent=1))


if __name__ == "__main__":
    main()
