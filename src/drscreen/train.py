"""Training with checkpoints. A stopped run continues from the last finished epoch."""
import json
import math
import os
import platform
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from . import metrics
from .splits import check_split, split_fingerprint


def colour_scaling(model_name):
    """Mean and std the pretrained model expects. They differ between models."""
    c = timm.get_pretrained_cfg(model_name)
    return tuple(c.mean), tuple(c.std)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FundusDataset(Dataset):
    def __init__(self, table, size, train, mean, std):
        self.paths = table["cached"].tolist()
        self.grades = table["grade"].tolist()
        steps = [v2.ToImage()]
        if train:
            # A flipped or slightly turned retina is still a plausible retina (left/right eye,
            # tilted camera). Colour changes stay mild: red lesions are the evidence.
            steps += [v2.RandomHorizontalFlip(), v2.RandomRotation(20, v2.InterpolationMode.BILINEAR),
                      v2.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05), antialias=True),
                      v2.ColorJitter(0.15, 0.15, 0.1, 0.02)]
        else:
            steps += [v2.Resize((size, size), antialias=True)]
        steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
        self.transform = v2.Compose(steps)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB")), self.grades[i]


def class_weights(grades):
    """Rare grades count more. Square root: full inverse weighting overreacts to tiny classes."""
    counts = np.bincount(grades, minlength=5)
    w = np.sqrt(counts.sum() / counts)
    return torch.tensor(w / np.average(w, weights=counts), dtype=torch.float32)


def _loader(table, cfg, train, batch, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(FundusDataset(table, cfg.image_size, train, *colour_scaling(cfg.model)), batch_size=batch,
                      shuffle=train, drop_last=train and len(table) > batch, num_workers=cfg.workers,
                      generator=g, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(net, table, cfg, device, batch):
    net.eval()
    out = []
    for x, _ in _loader(table, cfg, False, batch):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = net(x.to(device, non_blocking=True))
        out.append(logits.float().softmax(1).cpu())
    return torch.cat(out).numpy()


def _save(obj, path):
    # Write to a second file first: a session killed mid-save must not destroy the good checkpoint.
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def restore(search_root, out_dir):
    """Copy the furthest checkpoint of this run found below `search_root` into `out_dir`.

    Kaggle starts every session with an empty output folder; earlier output is attached as input.
    """
    out = Path(out_dir)
    if (out / "last.pt").exists():
        return True
    found = [f for f in Path(search_root).rglob("last.pt") if f.parent.name == out.name]
    if not found:
        return False
    epochs = {f: len(torch.load(f, map_location="cpu", weights_only=True)["history"]) for f in found}
    source = max(found, key=epochs.get)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("last.pt", "best.pt", "history.csv"):
        shutil.copy(source.parent / name, out / name)
    print(f"Found earlier progress ({epochs[source]} epochs) in {source.parent}")
    return True


def train(cfg, table, out_dir, stop_after_epochs=None):
    """Train, or continue, a run. Returns the history as a table."""
    started = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    check_split(table)
    fingerprint = split_fingerprint(table)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpus = max(1, torch.cuda.device_count())
    batch = cfg.batch_size * gpus
    train_t, val_t = (table[table["split"] == s].reset_index(drop=True) for s in ("train", "val"))

    last = out / "last.pt"
    # weights_only=True: refuse checkpoints that contain anything other than plain data.
    state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    if state:
        if state["split"] != fingerprint:
            raise ValueError("This checkpoint was trained on a different split. Continuing could leak "
                             "test images into training. Use a new output folder.")
        if state["config"] != cfg.training_identity():
            raise ValueError("This checkpoint used different settings. Use a new output folder.")
        batch = state["batch"]  # keep the same schedule even if the number of GPUs changed

    set_seed(cfg.seed)
    model = timm.create_model(cfg.model, pretrained=cfg.pretrained and state is None, num_classes=5)
    model.to(device)
    net = nn.DataParallel(model) if gpus > 1 else model
    loss_fn = nn.CrossEntropyLoss(class_weights(train_t["grade"]).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = len(_loader(train_t, cfg, True, batch))
    total, warm = steps * cfg.epochs, max(1, int(steps * cfg.epochs * cfg.warmup_frac))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history, best, best_epoch, first = [], -math.inf, 0, 0
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        first = len(history)
        print(f"Continuing after epoch {first} (best validation kappa {best:.3f})")

    gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    meta = {"config": cfg.to_dict(), "split": fingerprint, "gpus": gpu_names, "batch": batch,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "timm": timm.__version__, "numpy": np.__version__, "pandas": pd.__version__},
            "images": table.groupby("split").size().to_dict()}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{cfg.model} on {gpu_names or 'CPU'} | {len(train_t)} train, {len(val_t)} validation images")

    longest = 0.0
    for epoch in range(first, cfg.epochs):
        if best_epoch and epoch - best_epoch >= cfg.patience:
            print(f"No improvement for {cfg.patience} epochs: finished.")
            break
        if (time.time() - started + longest) / 3600 > cfg.max_hours:
            print("Time limit reached. Run again to continue from the checkpoint.")
            break
        if stop_after_epochs is not None and epoch - first >= stop_after_epochs:
            break

        tick = time.time()
        set_seed(cfg.seed + 1000 + epoch)  # so a resumed epoch equals an uninterrupted one
        net.train()
        loss_sum = torch.zeros((), device=device)
        for x, y in _loader(train_t, cfg, True, batch, seed=cfg.seed + 1000 + epoch):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = net(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach()
        train_loss = loss_sum.item() / steps
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Loss became {train_loss} in epoch {epoch + 1}. Try a lower learning rate.")

        probs = predict(net, val_t, cfg, device, batch)
        y = val_t["grade"].to_numpy()
        w = class_weights(train_t["grade"]).numpy()[y]
        val_loss = float(np.average(-np.log(probs[np.arange(len(y)), y] + 1e-7), weights=w))
        s = metrics.scores(y, probs, 0.5)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                        "val_kappa": s["kappa"], "val_auc": s["auc"], "minutes": (time.time() - tick) / 60})
        h = history[-1]
        if s["kappa"] > best:
            best, best_epoch = s["kappa"], epoch + 1
            _save({"model": model.state_dict(), "config": cfg.to_dict(), "split": fingerprint,
                   "epoch": best_epoch}, out / "best.pt")
        _save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
               "scaler": scaler.state_dict(), "history": history, "best": best, "best_epoch": best_epoch,
               "split": fingerprint, "config": cfg.training_identity(), "batch": batch}, last)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        longest = max(longest, time.time() - tick)
        print(f"epoch {epoch + 1:>2}/{cfg.epochs}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  "
              f"kappa {s['kappa']:.3f}  AUC {s['auc']:.3f}  {h['minutes']:.1f} min"
              f"{'  <- best' if best_epoch == epoch + 1 else ''}")
    return pd.DataFrame(history)


def evaluate(cfg, table, out_dir, split="val"):
    """Score the best checkpoint. The referral threshold always comes from validation data."""
    out = Path(out_dir)
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    if best["split"] != split_fingerprint(table):
        raise ValueError("best.pt was trained on a different split, so its scores would not be honest.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(cfg.model, pretrained=False, num_classes=5)
    model.load_state_dict(best["model"])
    model.to(device)

    val_t = table[table["split"] == "val"].reset_index(drop=True)
    val_p = predict(model, val_t, cfg, device, cfg.batch_size)
    threshold = metrics.pick_threshold(val_t["grade"], val_p, cfg.target_sensitivity)
    t = val_t if split == "val" else table[table["split"] == split].reset_index(drop=True)
    p = val_p if split == "val" else predict(model, t, cfg, device, cfg.batch_size)

    result = metrics.scores_with_ci(t["grade"], p, t["group"], threshold, seed=cfg.seed)
    report = {"split": split, "images": len(t), "best_epoch": best["epoch"], "threshold": threshold,
              "scores": result, "confusion": metrics.confusion(t["grade"], p).tolist()}
    (out / f"report_{split}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pred = t[["image_id", "source", "grade", "cached"]].copy()
    pred[[f"p{k}" for k in range(5)]] = p
    pred.to_csv(out / f"predictions_{split}.csv", index=False)
    return report, pred
