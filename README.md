# Brain bleed detection on CT

Multi-label detection of intracranial hemorrhage and its five subtypes on head CT slices,
using a pretrained ResNet-50 in PyTorch.

For each slice the model answers six yes/no questions: is there **any** bleed, and is it
**epidural**, **intraparenchymal**, **intraventricular**, **subarachnoid** or **subdural**.
A slice can have several types at once.

> Research and education only. This is not a medical device and must not be used for diagnosis.

## Results

Trained on 134,988 slices from 3,400 patients and scored on 23,726 slices from 600 other patients.
Five epochs took about 85 minutes on a free Kaggle T4 GPU.

The weighted log loss, which counts "any" twice as the competition did, is **0.081**. Always
guessing the average would give 0.218. Lower is better.

| Output | Bleed slices | Bleed patients | Log loss | Log loss of guessing | AUC | AUC, 95% interval |
|---|---|---|---|---|---|---|
| any | 3,094 | 229 | 0.131 | 0.388 | **0.973** | 0.968 to 0.978 |
| epidural | 79 | 8 | 0.020 | 0.022 | **0.934** | 0.862 to 0.977 |
| intraparenchymal | 1,068 | 153 | 0.056 | 0.184 | **0.982** | 0.976 to 0.987 |
| intraventricular | 717 | 99 | 0.033 | 0.136 | **0.993** | 0.991 to 0.995 |
| subarachnoid | 1,079 | 114 | 0.089 | 0.185 | **0.955** | 0.943 to 0.965 |
| subdural | 1,392 | 99 | 0.109 | 0.224 | **0.961** | 0.950 to 0.971 |

![AUC per output with 95% intervals](docs/images/auc.png)

- **All six outputs beat guessing**, with an AUC from 0.93 to 0.99.
- **Epidural is the weakest and least certain.** Only 52 training patients and 8 validation patients
  have it, and its log loss is only a little better than guessing.
- **Overfitting is small.** Validation loss was lowest after epoch 4 (0.071) and ended at 0.073. The
  last epoch is reported because that was decided before training.

These are scores on a random 4,000-patient subset, not on the competition's test set, so they
cannot be compared with its leaderboard.

### More patients helped

| | 1,000 patients | 4,000 patients |
|---|---|---|
| Weighted log loss | 0.126 | 0.081 |
| Weighted log loss of guessing | 0.253 | 0.218 |
| AUC, any | 0.947 | 0.973 |
| AUC, epidural | 0.564 | 0.934 |
| AUC, intraparenchymal | 0.978 | 0.982 |
| AUC, intraventricular | 0.982 | 0.993 |
| AUC, subarachnoid | 0.950 | 0.955 |
| AUC, subdural | 0.927 | 0.961 |

The two runs were scored on different validation patients, so small differences mean little. The
first run had only 2 validation patients with an epidural bleed.

<details>
<summary>ROC curves and training curve</summary>

![ROC curve per output](docs/images/roc.png)

![Training and validation loss per epoch](docs/images/training.png)

</details>

## How it works

1. **Labels.** One row per image and subtype becomes one row per image with 6 columns, after
   dropping duplicate rows.
2. **Hounsfield units.** Raw pixels are rescaled with each file's slope and intercept. Some
   12-bit files have a wrapped offset, which is repaired.
3. **Three windows.** Brain (level 40, width 80), blood (80, 200) and soft tissue (40, 380)
   become the three color channels.
4. **Split by patient.** A random subset of patients, 15% of them for validation. No patient
   is in both parts, because neighboring slices are nearly identical.
5. **Training.** ImageNet weights, six sigmoid outputs, binary cross-entropy. The last epoch is
   kept, so the validation score is not used to choose the model.
6. **Evaluation.** Log loss and AUC per output, a 95% interval over patients, and the log loss
   of always guessing the average as a baseline. Plain accuracy is left out: most slices have
   no bleed, so a useless model would score high.
7. **Heatmaps.** Grad-CAM shows which part of the slice pushed each output up.

## Train it on Kaggle

Follow the [step-by-step guide](docs/KAGGLE_GUIDE.md). It uses one notebook,
[brain_bleed_kaggle.ipynb](notebooks/brain_bleed_kaggle.ipynb), with the competition data as its only
input. It runs on a free Kaggle GPU and needs no installation. It trains on 4,000 patients, the run
shown under Results, in about 4 hours.

## Demo app

You need Python 3.10 or newer. Put the `.pt` file from your Kaggle run next to `app.py`, open
a terminal in that folder, then:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py --weights model_4000_patients.pt
```

Open http://127.0.0.1:7860 in your browser.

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
| `scripts/build_notebook.py` | Builds the Kaggle notebook from `bleed/` |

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
- Epidural bleeds are rare, so that output is the least certain. More patients would help to train and
  to measure it.
- It was only checked on data from the same source, so it may do worse on other scanners and
  hospitals.

## License

The code is under the [MIT License](LICENSE). It does not cover the RSNA dataset, which has its own
non-commercial terms.
