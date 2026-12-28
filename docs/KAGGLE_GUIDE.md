# Train the model on Kaggle

There are two notebooks:

| Notebook | GPU | What it does |
|---|---|---|
| `step1_patient_ids.ipynb` | No | Reads the patient ID of every scan file, once |
| `brain_bleed_kaggle.ipynb` | Yes | Trains and scores the model. Its short test also runs without a GPU |

Kaggle changes its menus now and then, so a label may differ a little from what is written here.

**"Your account is too new to use accelerators"?** Kaggle blocks the GPU on new accounts for a
while and does not publish for how long. Do steps 1 to 5 now, because they need no GPU. Try the
GPU again each day, then continue with step 6.

## 1. Get the notebook files

Download both files to your computer. On GitHub, open each one and click the **Download raw
file** icon at the top right:
[step1_patient_ids.ipynb](../notebooks/step1_patient_ids.ipynb) and
[brain_bleed_kaggle.ipynb](../notebooks/brain_bleed_kaggle.ipynb).

## 2. Accept the competition rules

Open the [competition page](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection),
go to **Rules**, and check that you have accepted them. The data stays locked until you do.

## 3. Import a notebook and add the data

Do this for each of the two notebooks:

1. Go to [kaggle.com/code](https://www.kaggle.com/code) and click **New Notebook**.
2. In the editor, open **File > Import Notebook** (some versions say **Upload Notebook**).
   Choose the file and confirm.
3. In the right panel, click **Add Input**. Search for
   `RSNA Intracranial Hemorrhage Detection` and choose the **competition**, not a dataset that
   someone else uploaded. Click the **+** next to it.
4. Open **Settings**. If you see **Turn on internet**, click it.

Nothing is downloaded to your computer.

## 4. Run step 1 (no GPU)

1. In `step1_patient_ids`, click **Save Version** at the top right.
2. Choose **Save & Run All (Commit)** and click **Save**.

You can close the browser. It reads about 750,000 small headers, and the version's **Logs** show
the time left. It is done when the log says **ALL DONE: patient_ids.csv saved**.

## 5. Run the short test (GPU not needed)

1. In `brain_bleed_kaggle`, leave `QUICK_TEST = True` in the Settings cell.
2. Click **Run All**.
3. Wait until the last cell prints **ALL DONE (quick test: these scores mean nothing yet)**. Its
   files start with `quick_test_`. You do not need them.

If a cell turns red, stop there. The last lines under it say what went wrong, and the table at the
end of this page covers the common cases.

## 6. Turn on the GPU

In `brain_bleed_kaggle`, open **Settings > Accelerator** and choose **GPU T4 x2**. If it is gray,
verify your phone number in your Kaggle account settings and reload the page.

## 7. Start the real run

1. Click **Add Input**, find your own step 1 notebook (filter by your work or by notebooks), and
   click the **+**. Kaggle may have given it an automatic name, such as `notebook1a2b3c4d5e`. To
   check, open step 1 and look at the name at the top. This is optional. Without it, the run reads
   the headers itself and uses up GPU time.
2. In the Settings cell, change `QUICK_TEST = True` to `QUICK_TEST = False`.
3. Click **Save Version**, then choose **Save & Run All (Commit)**. Under **Advanced Settings**,
   check that it runs with the GPU.
4. Click **Save**.
5. Stop the open session with the power button, so it does not use up your GPU hours.

You can close the browser now. Kaggle runs a fresh copy from the first cell and prints its progress
in the version's **Logs**. If step 1 is attached, they say **Using ... patient IDs from step 1**.
Kaggle gives about 30 GPU hours a week and stops a run at 12 hours.

## 8. Get the results

1. Open the finished version and check its **Logs**. They should say **ALL DONE** without the words
   "quick test". If they mention the quick test, this is not the real run: go back to step 7.
2. Go to the **Output** tab. In the file list, click **scores_and_charts.zip** and download it. It
   has only scores and charts, so it is safe to share.
3. Download **model.pt** the same way and keep it for the demo app.

Pick the files one by one. Kaggle's **Download All** button gives one large file that also contains
`private_do_not_share`, the pictures made from real scans. Never share that file or put it on
GitHub.

## Keep these private

- **Both notebooks.** Leave them private on Kaggle. Their outputs have patient IDs and pictures made
  from real scans.
- **`private_do_not_share`.** These are the heatmaps on real scans. Look at them, but do not post
  them or put them on GitHub. The dataset may not be redistributed.
- **Your Kaggle API key.** You do not need it for any of this.

## If something goes wrong

| Message | What to do |
|---|---|
| The real training run needs a GPU, or this GPU does not work | Step 6, choose **GPU T4 x2** |
| Competition data not found | Steps 2 and 3 |
| Could not download the pretrained weights | Step 3, turn on internet |
| CUDA out of memory | Set `BATCH_SIZE = 32` |
| Not enough scratch space | Set `IMAGE_SIZE = 256` |
