"""Train the gesture classifier.

    python train.py [--config config.yaml]
"""
import argparse
import json
import random
import shutil
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn

from common import ROOT, load_clip, load_config, resample
from export import export
from model import GestureNet


def load_samples(data_dir):
    """data_dir/<session>/<label>/<clip>.npz"""
    samples = []
    for path in sorted(data_dir.glob("*/*/*.npz")):
        landmarks, valid, t = load_clip(path)
        samples.append({"label": path.parent.name, "session": path.parent.parent.name,
                        "landmarks": landmarks, "valid": valid, "t": t})
    return samples


def split_samples(samples, val_fraction, test_fraction, seed):
    """Hold out whole sessions, so scores reflect a new person or place."""
    sessions = sorted({s["session"] for s in samples})
    if len(sessions) >= 3:
        random.Random(seed).shuffle(sessions)
        n_test = max(1, round(len(sessions) * test_fraction))
        n_val = max(1, round(len(sessions) * val_fraction))
        test_s = set(sessions[:n_test])
        val_s = set(sessions[n_test:n_test + n_val])
        return ([s for s in samples if s["session"] not in test_s | val_s],
                [s for s in samples if s["session"] in val_s],
                [s for s in samples if s["session"] in test_s])

    print("WARNING: fewer than 3 sessions. Splitting clips within each session; "
          "validation/test scores will be optimistic.")
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["session"], sample["label"]].append(sample)
    train, val, test = [], [], []
    for group in groups.values():
        n_test = max(1, round(len(group) * test_fraction))
        n_val = max(1, round(len(group) * val_fraction))
        n_train = max(0, len(group) - n_val - n_test)
        train += group[:n_train]
        val += group[n_train:n_train + n_val]
        test += group[n_train + n_val:]
    return train, val, test


# Time range cached per clip, in clip lengths. It covers the augmented speed and offset.
LOW, HIGH = -0.15, 1.30


def to_device(samples, cfg, device, low, high, frames):
    """Resample every clip to a regular time grid and move all of them to the device."""
    d = cfg["clip_seconds"]
    clips = [resample(s["landmarks"], s["valid"], s["t"], low * d, (high - low) * d, frames)
             for s in samples]
    points, valid = (np.stack(column) for column in zip(*clips))
    return (torch.from_numpy(points).to(device),
            torch.from_numpy(valid).float().to(device))


def augment(points, valid, idx, seq_len, flip):
    """Build one augmented batch from the cached clips, entirely on their device:
    speed, timing, rotation, stretch, mirroring, jitter and dropped frames.
    Shapes: points (N, frames, 2, 21, 3), valid (N, frames, 2)."""
    device, b, frames = points.device, len(idx), points.shape[1]

    def uniform(low, high, *shape):
        return torch.rand(shape, device=device) * (high - low) + low

    times = uniform(-0.15, 0.15, b, 1) + uniform(0.85, 1.15, b, 1) * torch.linspace(
        0, 1, seq_len, device=device)
    pos = ((times - LOW) / (HIGH - LOW) * (frames - 1)).clamp(0, frames - 1)
    i0 = pos.long().clamp(max=frames - 2)
    w = (pos - i0)[..., None, None, None]
    row = idx[:, None]
    x = torch.lerp(points[row, i0], points[row, i0 + 1], w)
    v = valid[row, pos.round().long()]

    angle = uniform(-0.26, 0.26, b)
    c, s, zero, one = angle.cos(), angle.sin(), angle * 0, angle * 0 + 1
    rotation = torch.stack([c, s, zero, -s, c, zero, zero, zero, one], dim=1).view(b, 3, 3)
    x = torch.einsum("bthjk,bkl->bthjl", x, rotation) * uniform(0.9, 1.1, b, 1, 1, 1, 3)
    if flip:  # a mirrored left hand looks like a right hand: swap the slots too
        flipped = torch.rand(b, device=device) < 0.5
        mirror = torch.tensor([-1.0, 1.0, 1.0], device=device)
        x = torch.where(flipped[:, None, None, None, None], x.flip(2) * mirror, x)
        v = torch.where(flipped[:, None, None], v.flip(2), v)
    x = x + torch.randn_like(x) * 0.003
    return x, v * (torch.rand_like(v) > 0.05)


@torch.inference_mode()
def evaluate(model, data, y, criterion, num_classes):
    model.eval()
    out = model(*data)
    confusion = torch.bincount(y * num_classes + out.argmax(1), minlength=num_classes ** 2)
    return criterion(out, y).item(), confusion.view(num_classes, num_classes).cpu()


def metrics(confusion):
    tp = confusion.diag().float()
    precision = tp / confusion.sum(0).clamp(min=1)
    recall = tp / confusion.sum(1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-9)
    return {"accuracy": (tp.sum() / confusion.sum()).item(), "macro_f1": f1.mean().item(),
            "precision": precision.tolist(), "recall": recall.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=ROOT / "config.yaml")
    p.add_argument("--device", choices=("cuda", "cpu"), help="overrides the config")
    args = p.parse_args()
    cfg = load_config(args.config)

    torch.manual_seed(cfg["seed"])
    device = torch.device(args.device or cfg["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available. Check the torch build (see README), "
                             "or run with --device cpu.")
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    print(f"Device: {torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'}")

    samples = load_samples(cfg["data_dir"])
    classes = sorted({s["label"] for s in samples})
    if len(classes) < 2:
        raise SystemExit(f"Need clips of at least 2 gestures in {cfg['data_dir']}"
                         "/<session>/<gesture>/")
    splits = split_samples(samples, cfg["val_fraction"], cfg["test_fraction"], cfg["seed"])
    for name, split in zip(("train", "val", "test"), splits):
        counts = Counter(s["label"] for s in split)
        print(f"{name:5s} {len(split):5d}  {dict(sorted(counts.items()))}")
        if set(classes) - set(counts):
            raise SystemExit(f"The {name} split has no clips of {sorted(set(classes) - set(counts))}. "
                             "Record every gesture in every session.")

    def labels(split):
        return torch.tensor([classes.index(s["label"]) for s in split], device=device)

    train, val, test = splits
    y_train, y_val, y_test = labels(train), labels(val), labels(test)
    dense = round(cfg["seq_len"] * (HIGH - LOW) * 2)
    points, valid = to_device(train, cfg, device, LOW, HIGH, dense)
    x_val = to_device(val, cfg, device, 0.0, 1.0, cfg["seq_len"])  # same as live use
    x_test = to_device(test, cfg, device, 0.0, 1.0, cfg["seq_len"])

    model = GestureNet(len(classes)).to(device)
    weights = len(train) / (len(classes) * torch.bincount(y_train, minlength=len(classes)))
    criterion = nn.CrossEntropyLoss(weight=weights.float(),
                                    label_smoothing=cfg["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"],
                                  fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"])

    run_dir = cfg["output_dir"] / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    best, stale = float("inf"), 0
    with open(run_dir / "history.csv", "w") as log:
        log.write("epoch,train_loss,val_loss,val_accuracy,val_macro_f1\n")
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            total, seen = torch.zeros((), device=device), 0
            for idx in torch.randperm(len(train), device=device).split(cfg["batch_size"]):
                if len(idx) < 2:  # BatchNorm needs at least two clips
                    continue
                x = augment(points, valid, idx, cfg["seq_len"], cfg["horizontal_flip"])
                loss = criterion(model(*x), y_train[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                # no .item() here: it would make the CPU wait for the GPU on every batch
                total, seen = total + loss.detach() * len(idx), seen + len(idx)
            scheduler.step()
            train_loss = total.item() / seen

            val_loss, confusion = evaluate(model, x_val, y_val, criterion, len(classes))
            m = metrics(confusion)
            log.write(f"{epoch},{train_loss},{val_loss},{m['accuracy']},{m['macro_f1']}\n")
            print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                  f"acc {m['accuracy']:.3f}  f1 {m['macro_f1']:.3f}")
            if val_loss < best:
                best, stale = val_loss, 0
                torch.save({"model_state": model.state_dict(), "classes": classes, "hands": 2,
                            "seq_len": cfg["seq_len"], "clip_seconds": cfg["clip_seconds"]},
                           run_dir / "best.pt")
            else:
                stale += 1
                if stale >= cfg["patience"]:
                    print("Early stopping")
                    break

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device,
                                     weights_only=True)["model_state"])
    _, confusion = evaluate(model, x_test, y_test, criterion, len(classes))
    result = {"classes": classes, **metrics(confusion), "confusion_matrix": confusion.tolist()}
    (run_dir / "test_metrics.json").write_text(json.dumps(result, indent=2))
    print(f"\nTEST accuracy {result['accuracy']:.3f}  macro-F1 {result['macro_f1']:.3f}")
    for c, prec, rec in zip(classes, result["precision"], result["recall"]):
        print(f"  {c:20s} precision {prec:.3f}  recall {rec:.3f}")
    print(f"Run saved to {run_dir}")

    export(run_dir / "best.pt", run_dir / "gesture_model.onnx")
    latest = ROOT / cfg["export_dir"] / "gesture_model.onnx"
    latest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "gesture_model.onnx", latest)
    print(f"Model to use elsewhere: {latest}")


if __name__ == "__main__":
    main()
