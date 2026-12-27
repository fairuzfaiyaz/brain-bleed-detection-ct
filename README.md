# Brain bleed detection on CT

Multi-label detection of intracranial hemorrhage and its five subtypes on head CT slices,
using a pretrained ResNet-50 in PyTorch.

For each slice the model answers six yes/no questions: is there **any** bleed, and is it
**epidural**, **intraparenchymal**, **intraventricular**, **subarachnoid** or **subdural**.
A slice can have several types at once.

> Research and education only. This is not a medical device and must not be used for diagnosis.

## Results

The model has not been trained on the real data yet. This section will hold the log loss and
AUC of each output, measured on patients the model never saw.

## How it works

1. **Labels.** One row per image and subtype becomes one row per image with 6 columns, after
   dropping duplicate rows.
2. **Hounsfield units.** Raw pixels are rescaled with each file's slope and intercept. Some
   12-bit files have a wrapped offset, which is repaired.
3. **Three windows.** Brain (level 40, width 80), blood (80, 200) and soft tissue (40, 380)
   become the three color channels.
4. **Split by patient.** About 1,000 random patients, 15% of them for validation. No patient
   is in both parts, because neighboring slices are nearly identical.
5. **Training.** ImageNet weights, six sigmoid outputs, binary cross-entropy. The last epoch is
   kept, so the validation score is not used to choose the model.
6. **Evaluation.** Log loss and AUC per output, a 95% interval over patients, and the log loss
   of always guessing the average as a baseline. Plain accuracy is left out: most slices have
   no bleed, so a useless model would score high.
7. **Heatmaps.** Grad-CAM shows which part of the slice pushed each output up.

## Train it on Kaggle

Follow the [step-by-step guide](docs/KAGGLE_GUIDE.md). It uses two notebooks that need no
installation: [step 1](notebooks/step1_patient_ids.ipynb) collects the patient IDs without a GPU,
and [the main notebook](notebooks/brain_bleed_kaggle.ipynb) trains and scores the model on a free
Kaggle GPU.

## Demo app

Put `model.pt` from your Kaggle run next to `app.py`, then:

```bash
pip install -r requirements.txt
python app.py --weights model.pt
```

Upload a CT slice (`.dcm`) to see the six probabilities and a heatmap. The app runs on your own
computer. Its built-in examples are computer-made shapes, not real scans.

## Code

| Path | What it does |
|---|---|
| `bleed/data.py` | Labels, Hounsfield units, windows, patient subset and split |
| `bleed/model.py` | ResNet-50 with 6 outputs, and Grad-CAM |
| `bleed/train.py` | Training loop |
| `bleed/evaluate.py` | Scores, intervals and charts |
| `bleed/heatmap.py` | Heatmap pictures |
| `bleed/synthetic.py` | Fake CT files for the tests and the demo |
| `app.py` | Demo app |
| `scripts/build_notebook.py` | Builds the Kaggle notebooks from `bleed/` |

Run the tests, which use only fake scans:

```bash
pip install -r requirements-dev.txt
pytest
```

After changing anything in `bleed/`, run `python scripts/build_notebook.py`.

## Data

[RSNA Intracranial Hemorrhage Detection](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection):
more than 25,000 head CT exams, labeled by over 60 volunteer radiologists
([Flanders et al., 2020](https://pubs.rsna.org/doi/10.1148/ryai.2020190211)). It is for
non-commercial use and may not be redistributed, so this repo has no scans, no images made
from them, no label file and no trained weights.

## Limits

- The model sees one slice at a time and not the rest of the scan.
- The rarest subtype, epidural, has few examples in a 1,000-patient subset, so its score is the
  least certain.
- It was only checked on data from the same source, so it may do worse on other scanners and
  hospitals.
