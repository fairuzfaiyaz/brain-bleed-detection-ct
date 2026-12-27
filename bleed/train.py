"""Training loop: binary cross-entropy on six independent outputs."""

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import CLASSES
from .model import normalize


class SliceDataset(Dataset):
    """Reads uint8 images from the cache made by data.build_cache."""

    def __init__(self, table, cache_path):
        self.rows = table["row"].to_numpy()
        self.targets = torch.from_numpy(table[CLASSES].to_numpy("float32", copy=True))
        self.cache_path = str(cache_path)
        self.cache = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.cache is None:  # open once per worker
            self.cache = np.load(self.cache_path, mmap_mode="r")
        return torch.from_numpy(np.array(self.cache[self.rows[i]])), self.targets[i]


def augment(x):
    """Random flip, small rotation, zoom and shift, done on the GPU in one batch."""
    n = len(x)
    r = lambda scale: (torch.rand(n, device=x.device) * 2 - 1) * scale
    angle, zoom = r(0.26), 1 + r(0.1)  # about 15 degrees, 10 percent
    flip = torch.where(torch.rand(n, device=x.device) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([
        torch.stack([cos * flip, -sin, r(0.06)], 1),
        torch.stack([sin * flip, cos, r(0.06)], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def make_loader(table, cache_path, batch_size, train, workers):
    return DataLoader(
        SliceDataset(table, cache_path), batch_size=batch_size, shuffle=train,
        drop_last=train and len(table) > batch_size, num_workers=workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
    )


@torch.no_grad()
def predict(model, loader, device):
    """Probabilities for every slice in the loader, in order."""
    model.eval()
    out = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(normalize(images).to(memory_format=torch.channels_last))
        out.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(out).numpy()


def mean_bce(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit(model, train_table, val_table, cache_path, device, epochs=5, batch_size=64,
        lr=2e-4, weight_decay=1e-2, workers=4, seed=0):
    """Train and return (validation probabilities, history).

    The weights of the last epoch are kept. Picking the best epoch by validation
    score would make that same validation score look better than it is.
    """
    torch.manual_seed(seed)
    train_loader = make_loader(train_table, cache_path, batch_size, True, workers)
    val_loader = make_loader(val_table, cache_path, batch_size * 2, False, workers)
    model.to(device, memory_format=torch.channels_last)

    # Start each output at its real frequency, not at 50 percent.
    prevalence = train_loader.dataset.targets.mean(0).clamp(1e-4, 1 - 1e-4)
    with torch.no_grad():
        model.fc.bias.copy_(torch.logit(prevalence).to(device))

    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.15)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    y_val = val_table[CLASSES].to_numpy("float32")

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        start, total, seen = time.time(), 0.0, 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            x = augment(normalize(images)).to(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item() * len(images)
            seen += len(images)
        probs = predict(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": total / seen,
                        "val_loss": mean_bce(y_val, probs),
                        "minutes": (time.time() - start) / 60})
        print("epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, "
              "{minutes:.1f} min".format(**history[-1]), flush=True)
    return probs, pd.DataFrame(history)
