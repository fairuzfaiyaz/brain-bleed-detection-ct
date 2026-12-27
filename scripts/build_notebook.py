"""Build notebooks/brain_bleed_kaggle.ipynb from the code in bleed/.

    python scripts/build_notebook.py

The notebook carries its own copy of the code, so it runs on Kaggle as one file.
Edit bleed/*.py, then run this script again. Do not edit the notebook by hand.
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "brain_bleed_kaggle.ipynb"
MODULES = ["__init__", "data", "model", "train", "evaluate", "heatmap"]

INTRO = """\
# Brain bleed detection on head CT

A pretrained ResNet-50 looks at one CT slice and answers six yes/no questions: is there
**any** bleed, and is it **epidural, intraparenchymal, intraventricular, subarachnoid**
or **subdural**. Data: RSNA Intracranial Hemorrhage Detection.

**Before you run it**, in the editor:
1. **Add Input**: the competition *RSNA Intracranial Hemorrhage Detection*.
2. **Settings > Accelerator > GPU T4 x2**.
3. **Settings > Turn on internet**.

Run it once with `QUICK_TEST = True`. If it reaches "ALL DONE", set `QUICK_TEST = False`
and use **Save Version > Save & Run All (Commit)**.

**Keep this notebook private.** The dataset is for non-commercial use and may not be
redistributed, and the output folder `private_do_not_share` holds pictures of real scans.
Research and education only, not for diagnosis.
"""

SETTINGS = """\
QUICK_TEST = True     # True: a short check of every step. False: the real training run.

N_PATIENTS = 1000     # patients in the subset, about 40 slices each
IMAGE_SIZE = 320      # pixels per side
EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 2e-4
VAL_FRACTION = 0.15   # share of patients kept for validation
MAX_SCAN_MINUTES = 90 # time limit for reading patient IDs
SEED = 0

HEADER_LIMIT = None   # None: read the patient ID of every file
if QUICK_TEST:
    HEADER_LIMIT, EPOCHS = 4000, 1
"""

CHECKS = """\
import os, shutil, zipfile
from pathlib import Path
import torch

# 1. GPU
fix = "In the editor choose Settings > Accelerator > GPU T4 x2, then run again."
if torch.cuda.is_available():
    device = torch.device("cuda")
    try:
        torch.nn.Conv2d(3, 8, 3).to(device)(torch.rand(1, 3, 32, 32, device=device))
    except Exception as e:
        raise RuntimeError(f"This GPU does not work with this PyTorch. {fix}") from e
    print("GPU:", torch.cuda.get_device_name(0))
elif os.environ.get("BLEED_ALLOW_CPU"):  # only for testing outside Kaggle
    device = torch.device("cpu")
else:
    raise RuntimeError(f"No GPU found. {fix}")

# 2. Competition data
slug = "rsna-intracranial-hemorrhage-detection"
places = [Path("/kaggle/input") / a / b for a in (slug, f"competitions/{slug}") for b in ("", slug)]
DATA = next((p for p in places if (p / "stage_2_train.csv").exists()), None)
if DATA is None:
    raise RuntimeError("Competition data not found. Use Add Input and add the competition "
                       "'RSNA Intracranial Hemorrhage Detection'. If it asks, accept its rules.")
TRAIN_DIR = DATA / "stage_2_train"
print("Data:", DATA)

# 3. Folders. Images go to scratch space, which Kaggle deletes after the run.
WORK, SCRATCH = Path("/kaggle/working"), Path("/tmp/bleed")
SCRATCH.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
Path("bleed").mkdir(exist_ok=True)
"""

PRETRAINED = """\
from bleed import CLASSES, data, evaluate, heatmap, model as M, train

try:
    model = M.build_model(pretrained=not os.environ.get("BLEED_ALLOW_CPU"))
except Exception as e:
    raise RuntimeError("Could not download the pretrained weights. In the editor choose "
                       "Settings > Turn on internet, then run again.") from e
print("ResNet-50 ready with", len(CLASSES), "outputs")
"""

LABELS = """\
labels = data.load_labels(DATA / "stage_2_train.csv")
print(f"{len(labels):,} slices")
(labels.mean() * 100).round(2).rename("% of slices").to_frame()
"""

PATIENTS = """\
print("Reading patient IDs")
patients = data.scan_patient_ids(TRAIN_DIR, labels.index, max_minutes=MAX_SCAN_MINUTES,
                                 limit=HEADER_LIMIT, seed=SEED)
table = labels.join(data.choose_patients(patients, N_PATIENTS, SEED), how="inner")
print(f"Subset: {table['patient'].nunique():,} patients, {len(table):,} slices")
"""

CACHE = """\
need = len(table) * IMAGE_SIZE**2 * 3 / 1e9
free = shutil.disk_usage(SCRATCH).free / 1e9
print(f"Needs {need:.1f} GB of scratch space, {free:.0f} GB free")
if need > free - 2:
    raise RuntimeError("Not enough scratch space. Lower IMAGE_SIZE or N_PATIENTS.")
CACHE = SCRATCH / "images.npy"
table = data.build_cache(TRAIN_DIR, table, IMAGE_SIZE, CACHE)
"""

SPLIT = """\
train_table, val_table = data.split_by_patient(table, VAL_FRACTION, SEED)
counts = data.class_counts(train_table, val_table)
counts
"""

TRAIN = """\
config = dict(image_size=IMAGE_SIZE, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE,
              patients=int(table["patient"].nunique()), slices=len(table),
              val_fraction=VAL_FRACTION, seed=SEED, quick_test=QUICK_TEST)
probs, history = train.fit(model, train_table, val_table, CACHE, device, epochs=EPOCHS,
                           batch_size=BATCH_SIZE, lr=LEARNING_RATE,
                           workers=os.cpu_count(), seed=SEED)
M.save_checkpoint(WORK / "model.pt", model, config)
"""

EVALUATE = """\
metrics = evaluate.metrics_table(val_table, probs, train_table)
summary = evaluate.save_results(WORK / "results", metrics, history, counts, val_table, probs, config)
print(f"Weighted log loss: {summary['weighted_log_loss']:.4f} "
      f"(always guessing the average: {summary['weighted_baseline_log_loss']:.4f})")
metrics.round(3)
"""

CHARTS = """\
from IPython.display import Image, display
for name in ("auc", "roc", "training"):
    display(Image(str(WORK / "results" / f"{name}.png"), width=760))
"""

HEATMAPS = """\
n = heatmap.save_examples(model.eval(), val_table, CACHE, probs, WORK / "private_do_not_share", device)
print(n, "heatmap pictures saved in private_do_not_share. Look at them, but do not publish them.")
"""

FINISH = """\
with zipfile.ZipFile(WORK / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((WORK / "results").iterdir()):
        z.write(f, f.name)
print("ALL DONE" + (" (quick test: these scores mean nothing yet)" if QUICK_TEST else ""))
print("results.zip: scores and charts, safe to share")
print("model.pt: trained weights, for the demo app")
"""


def build():
    md, code = new_markdown_cell, new_code_cell
    cells = [md(INTRO), md("## 1. Settings"), code(SETTINGS),
             md("## 2. Check the GPU and the data"), code(CHECKS),
             md("## 3. Project code\nThese cells write the project's Python files, the same "
                "ones as in the GitHub repo.")]
    for m in MODULES:
        source = (ROOT / "bleed" / f"{m}.py").read_text().rstrip()
        cells.append(code(f"%%writefile bleed/{m}.py\n{source}"))
    cells += [
        md("## 4. Pretrained model"), code(PRETRAINED),
        md("## 5. Labels\nOne row per image and subtype becomes one row per image, after "
           "dropping duplicate rows."), code(LABELS),
        md("## 6. Choose the patients\nThe patient ID is only in each file's header, so this "
           "reads the headers of all files in parallel. It is the slow part before training "
           "and prints the time left."), code(PATIENTS),
        md("## 7. Prepare the images\nRaw pixels to Hounsfield units, then three contrast "
           "windows as the three color channels."), code(CACHE),
        md("## 8. Split by patient\nCheck the counts: a subtype with few validation patients "
           "will have an uncertain score."), code(SPLIT),
        md("## 9. Train"), code(TRAIN),
        md("## 10. Scores per output\n`log_loss` should be below `baseline_log_loss`. "
           "`auc_low` and `auc_high` are a 95% interval over patients, left empty when "
           "fewer than 5 validation patients have that bleed."), code(EVALUATE),
        code(CHARTS),
        md("## 11. Heatmaps (private)"), code(HEATMAPS),
        md("## 12. Pack the results"), code(FINISH),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    return new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    nbformat.write(build(), OUT)
    print("wrote", OUT)
