"""Labels, DICOM reading, CT windowing, patient subset and patient-level split."""

import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit

from . import CLASSES

# (level, width) in Hounsfield units. One window per color channel.
WINDOWS = {"brain": (40, 80), "blood": (80, 200), "soft tissue": (40, 380)}


# ---------------------------------------------------------------- labels

def load_labels(csv_path):
    """One row per (image, subtype) -> one row per image with 6 columns."""
    df = pd.read_csv(csv_path)
    df[["image", "subtype"]] = df["ID"].str.rsplit("_", n=1, expand=True)
    labels = (
        df.drop_duplicates(["image", "subtype"])  # pivot fails on duplicate pairs
        .pivot(index="image", columns="subtype", values="Label")
    )
    labels.columns.name = None
    return labels[CLASSES].astype("float32")


# ---------------------------------------------------------------- pixels

def window(hu, level, width):
    """Clip to one contrast window and scale it to 0..1."""
    lo, hi = level - width / 2, level + width / 2
    return (np.clip(hu, lo, hi) - lo) / (hi - lo)


def to_hounsfield(d):
    """Raw pixels -> Hounsfield units."""
    raw = d.pixel_array.astype(np.float32)
    slope, intercept = float(d.RescaleSlope), float(d.RescaleIntercept)
    # Some 12-bit RSNA files were stored with the -1000 offset wrapped around, and
    # their header says "no offset". Undo the wrap, or air would look like metal.
    if int(d.BitsStored) == 12 and int(d.PixelRepresentation) == 0 and intercept > -100:
        raw = raw + 1000
        raw[raw >= 4096] -= 4096
        intercept = -1000.0
    return raw * slope + intercept


def windowed_channels(hu):
    """Brain, blood and soft-tissue windows as an H x W x 3 array in 0..1."""
    return np.stack([window(hu, *w) for w in WINDOWS.values()], -1)


def load_slice(path, size):
    """DICOM file -> size x size x 3 uint8 image, ready for the CNN."""
    img = windowed_channels(to_hounsfield(pydicom.dcmread(path)))
    t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)[None]
    if t.shape[-2:] != (size, size):
        t = F.interpolate(t, size=(size, size), mode="bilinear",
                          antialias=True, align_corners=False)
    return (t[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy()


# ---------------------------------------------------------------- patients

def _read_patient_ids(job):
    folder, images = job
    out = []
    for image in images:
        try:
            d = pydicom.dcmread(f"{folder}/{image}.dcm", stop_before_pixels=True,
                                specific_tags=["PatientID"])
            out.append((image, str(d.PatientID)))
        except Exception:  # unreadable file: leave it out
            pass
    return out


def scan_patient_ids(folder, images, workers=16, max_minutes=90, limit=None, seed=0):
    """Read PatientID from the DICOM headers, in parallel and in random order.

    The training set has about 750,000 files, so the scan has a time limit. If it
    runs out, the patients found so far have fewer slices each, but the split by
    patient is still valid.
    """
    images = np.random.default_rng(seed).permutation(np.asarray(images))[:limit]
    chunks = [(str(folder), images[i:i + 250]) for i in range(0, len(images), 250)]
    rows, start, last = [], time.time(), time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, part in enumerate(pool.imap_unordered(_read_patient_ids, chunks), 1):
            rows += part
            now = time.time()
            if now - last > 60:
                last = now
                left = (now - start) / n * (len(chunks) - n) / 60
                print(f"  {n * 250:,} of {len(images):,} headers, about {left:.0f} min left",
                      flush=True)
            if now - start > max_minutes * 60:
                print(f"  time limit reached after {len(rows):,} headers", flush=True)
                break
    print(f"  read {len(rows):,} headers in {(time.time() - start) / 60:.1f} min")
    return pd.Series(dict(rows), name="patient")


def save_patient_ids(patients, path):
    patients.rename_axis("image").to_csv(path)


def load_patient_ids(input_dir, skip):
    """Patient IDs saved by the step 1 notebook, or None if it is not attached.

    `skip` names the competition folders, which are far too large to search.
    """
    for folder in sorted(Path(input_dir).iterdir()):
        if folder.name not in skip:
            for path in folder.rglob("patient_ids.csv"):
                return pd.read_csv(path, index_col="image", dtype=str)["patient"]
    return None


def choose_patients(patients, n_patients, seed=0):
    """Keep every scanned slice of a random subset of patients."""
    ids = np.sort(patients.unique())
    keep = np.random.default_rng(seed).permutation(ids)[:n_patients]
    return patients[patients.isin(keep)].sort_index()


def split_by_patient(table, val_fraction=0.15, seed=0):
    """Grouped split: no patient is in both training and validation."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(table, groups=table["patient"]))
    train, val = table.iloc[train_idx], table.iloc[val_idx]
    assert not set(train["patient"]) & set(val["patient"]), "patient in both splits"
    return train, val


def class_counts(train, val):
    """Positive slices and positive patients per output, for both splits."""
    rows = {}
    for c in CLASSES:
        rows[c] = {}
        for name, part in (("train", train), ("val", val)):
            pos = part[part[c] == 1]
            rows[c][f"{name}_slices"] = len(pos)
            rows[c][f"{name}_patients"] = pos["patient"].nunique()
    rows["(all slices)"] = {
        "train_slices": len(train), "train_patients": train["patient"].nunique(),
        "val_slices": len(val), "val_patients": val["patient"].nunique(),
    }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- image cache

def _cache_chunk(job):
    folder, cache_path, shape, rows = job
    out = np.lib.format.open_memmap(cache_path, mode="r+", shape=shape, dtype=np.uint8)
    failed = []
    for i, image in rows:
        try:
            out[i] = load_slice(f"{folder}/{image}.dcm", shape[1])
        except Exception as e:
            failed.append((image, f"{type(e).__name__}: {e}"))
    out.flush()
    return failed


def _one_thread():
    torch.set_num_threads(1)


def build_cache(folder, table, size, cache_path, workers=8):
    """Decode every slice once into one uint8 file, so each epoch reads fast.

    Returns the table without unreadable slices, plus a `row` column that points
    into the cache.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(table), size, size, 3)
    np.lib.format.open_memmap(cache_path, mode="w+", shape=shape, dtype=np.uint8).flush()
    table = table.assign(row=np.arange(len(table)))
    rows = list(zip(table["row"].tolist(), table.index.tolist()))
    jobs = [(str(folder), str(cache_path), shape, rows[i:i + 100])
            for i in range(0, len(rows), 100)]
    failed, start, last = [], time.time(), time.time()
    with get_context("fork").Pool(workers, initializer=_one_thread) as pool:
        for n, bad in enumerate(pool.imap_unordered(_cache_chunk, jobs), 1):
            failed += bad
            if time.time() - last > 60:
                last = time.time()
                print(f"  {min(n * 100, len(rows)):,} of {len(rows):,} slices", flush=True)
    print(f"  cached {len(rows) - len(failed):,} slices in {(time.time() - start) / 60:.1f} min")
    for image, why in failed[:5]:
        print(f"  skipped {image}: {why}")
    if len(failed) > 0.02 * len(rows):
        raise RuntimeError(f"{len(failed)} of {len(rows)} slices could not be read")
    return table.drop(index=[image for image, _ in failed])
