# Train the model on Kaggle

One notebook, one input, nothing to edit. You need a Kaggle account with a verified phone number.
Kaggle changes its menus now and then, so a label may differ a little from what is written here.

## 1. Accept the competition rules

Open the [competition page](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection), go to
**Rules**, and check that you have accepted them. The data stays locked until you do.

## 2. Import the notebook

1. Open [brain_bleed_kaggle.ipynb](../notebooks/brain_bleed_kaggle.ipynb) on GitHub and click the
   **Download raw file** icon at the top right.
2. Go to [kaggle.com/code](https://www.kaggle.com/code) and click **New Notebook**.
3. Open **File > Import Notebook** (some versions say **Upload Notebook**) and choose the file.

## 3. Add the data

In the right panel, click **Add Input**, search for `RSNA Intracranial Hemorrhage Detection` and add
the **competition**, not a dataset that someone else uploaded. That is the only input.

## 4. Turn on the GPU and the internet

Under **Settings**, set **Accelerator** to **GPU T4 x2**, and click **Turn on internet** if you see it.
If Kaggle says your account is too new for accelerators, try again later. It does not say how long
that lasts.

## 5. Run it

Click **Save Version**, choose **Save & Run All (Commit)**, then **Save**. You can close the browser.

| Part | Time with 4,000 patients |
|---|---|
| Reading the patient ID of 750,000 files | Not measured, limited to 4 hours |
| Preparing about 160,000 images | About 45 minutes (estimate) |
| Training, 5 epochs | About 1 hour 40 minutes (estimate) |

The version's **Logs** show the progress. Kaggle gives about 30 GPU hours a week and stops a run at
12 hours.

## 6. Get the results

When the log says **ALL DONE**, open that version's **Output** tab and download these files one by one:

- `scores_4000_patients.zip`: scores and charts, safe to share
- `model_4000_patients.pt`: the trained model, for the demo app. If your browser saves it as `.zip`,
  rename it back to `.pt` without unzipping it.

Do not use **Download All** for anything you plan to share. That file also contains
`private_do_not_share`, the pictures made from real scans.

## Keep these private

- **The notebook.** Its output has pictures made from real scans.
- **`private_do_not_share`.** Look at these heatmaps, but do not post them or put them on GitHub. The
  dataset may not be redistributed.

## If something goes wrong

| Message | What to do |
|---|---|
| The real training run needs a GPU, or this GPU does not work | Step 4, choose **GPU T4 x2** |
| Competition data not found | Steps 1 and 3 |
| Could not download the pretrained weights | Step 4, turn on internet |
| CUDA out of memory | Set `BATCH_SIZE = 32` in the Settings cell |
| Not enough scratch space | Set `N_PATIENTS = 2000` in the Settings cell |
