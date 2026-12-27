"""Fake head CT files for tests and the demo. No real patient data.

The shapes are simple ellipses in Hounsfield units. They check that the code works;
they say nothing about how well the model reads real scans.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from . import CLASSES


def head(bleeds=(), size=512, rng=None):
    """Hounsfield image of a head phantom with the given bleed subtypes."""
    rng = rng or np.random.default_rng(0)
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    cx, cy = rng.uniform(-0.05, 0.05, 2)
    a, b = rng.uniform(0.62, 0.70), rng.uniform(0.78, 0.86)
    x, y = xx - cx, yy - cy
    r = np.sqrt((x / a) ** 2 + (y / b) ** 2)
    hu = np.full((size, size), -1000.0)
    hu[r < 1.12] = 40        # scalp
    hu[r < 1.06] = 1000      # skull
    inside = r < 0.96
    hu[inside] = 34          # brain
    ventricles = (((np.abs(x) - 0.12) / 0.07) ** 2 + ((y + 0.05) / 0.24) ** 2) < 1
    hu[ventricles] = 8
    side = rng.choice([-1, 1])
    blood = rng.uniform(62, 78)

    def ellipse(ex, ey, ea, eb):
        return ((x - ex) / ea) ** 2 + ((y - ey) / eb) ** 2 < 1

    if "epidural" in bleeds:          # lens shape against the skull
        hu[ellipse(side * a * 0.98, rng.uniform(-0.2, 0.2), 0.17, 0.30) & inside] = blood
    if "subdural" in bleeds:          # thin crescent along the skull
        hu[inside & (r > 0.86) & (x * side > 0.05)] = blood
    if "intraparenchymal" in bleeds:  # round, inside the brain
        hu[ellipse(side * 0.35, rng.uniform(-0.3, 0.3), 0.11, 0.12)] = blood
    if "intraventricular" in bleeds:  # fills one ventricle
        hu[ventricles & (x * side > 0)] = blood
    if "subarachnoid" in bleeds:      # streaks in the grooves
        streaks = np.sin(18 * np.arctan2(y, x)) > 0.75
        hu[inside & (r > 0.62) & (r < 0.93) & streaks & (x * side > 0)] = blood
    return hu + rng.normal(0, 3, hu.shape)


def write_dicom(path, hu, patient, wrapped=False):
    """Save Hounsfield values as a DICOM slice, like the RSNA files.

    wrapped=True imitates the 12-bit files whose offset wrapped around.
    """
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    d = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    d.SOPClassUID = CTImageStorage
    d.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    d.Modality = "CT"
    d.PatientID = patient
    d.Rows, d.Columns = hu.shape
    d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
    d.BitsAllocated, d.RescaleSlope = 16, 1
    if wrapped:
        raw = np.round(hu).clip(-1000, 3000).astype(int)
        raw = np.where(raw < 0, raw + 4096, raw)
        d.BitsStored, d.HighBit, d.PixelRepresentation, d.RescaleIntercept = 12, 11, 0, 0
        d.PixelData = raw.astype("<u2").tobytes()
    else:
        d.BitsStored, d.HighBit, d.PixelRepresentation, d.RescaleIntercept = 16, 15, 1, -1024
        d.PixelData = (np.round(hu) + 1024).astype("<i2").tobytes()
    d.save_as(path, enforce_file_format=True)


def make_dataset(root, n_patients=60, slices=8, size=128, seed=0):
    """A small folder laid out like the competition data, quirks included:
    duplicate label rows, one unreadable file and some wrapped 12-bit files."""
    root = Path(root)
    folder = root / "stage_2_train"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, n = [], 0
    for p in range(n_patients):
        kinds = []
        if rng.random() < 0.6:
            kinds = list(rng.choice(CLASSES[1:], size=rng.integers(1, 3), replace=False))
        for _ in range(slices):
            here = [k for k in kinds if rng.random() < 0.7]
            image = f"ID_{n:09x}"
            path = folder / f"{image}.dcm"
            write_dicom(path, head(here, size, rng), f"ID_p{p:05d}", wrapped=n % 10 == 3)
            for c in CLASSES:
                rows.append((f"{image}_{c}", int(c in here or (c == "any" and bool(here)))))
            n += 1
    broken = folder / "ID_000000000.dcm"
    broken.write_bytes(broken.read_bytes()[:-size * size])
    df = pd.DataFrame(rows + rows[:24], columns=["ID", "Label"])
    df.to_csv(root / "stage_2_train.csv", index=False)
    return root
