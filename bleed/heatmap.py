"""Draw a heatmap over a CT slice."""

from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from . import CLASSES
from .model import predict_with_heatmaps


def overlay(gray, cam, strength=0.55):
    """gray: H x W uint8, cam: H x W in 0..1 -> H x W x 3 uint8."""
    color = matplotlib.colormaps["inferno"](cam)[..., :3]
    alpha = (cam * strength)[..., None]
    return ((gray[..., None] / 255 * (1 - alpha) + color * alpha) * 255).astype(np.uint8)


def save_examples(model, table, cache_path, probs, folder, device, per_class=4):
    """For each output, save its most confident correct slices: scan | heatmap.

    These are pictures of real scans. Keep the folder private.
    """
    import torch

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cache = np.load(cache_path, mmap_mode="r")
    saved = 0
    for k, c in enumerate(CLASSES):
        positives = np.flatnonzero(table[c].to_numpy() == 1)
        best = positives[np.argsort(-probs[positives, k])]
        seen = set()
        for i in best:
            patient = table["patient"].iloc[i]
            if patient in seen:  # one slice per patient
                continue
            seen.add(patient)
            image = np.array(cache[table["row"].iloc[i]])
            _, cams = predict_with_heatmaps(model, torch.from_numpy(image)[None].to(device))
            gray = image[..., 0]
            pair = np.hstack([np.repeat(gray[..., None], 3, -1),
                              overlay(gray, cams[0, k].cpu().numpy())])
            Image.fromarray(pair).save(folder / f"{c}_{len(seen)}_p{probs[i, k]:.2f}.png")
            saved += 1
            if len(seen) == per_class:
                break
    return saved
