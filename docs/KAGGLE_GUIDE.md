# Train the model on Kaggle

You run one notebook twice: a short test first, then the real run. Kaggle changes its menus now
and then, so a label may differ a little from what is written here.

## 1. Get the notebook file

Download `brain_bleed_kaggle.ipynb` to your computer. On GitHub, open
[the notebook](../notebooks/brain_bleed_kaggle.ipynb) and click the **Download raw file** icon
at the top right.

## 2. Accept the competition rules

Open the [competition page](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection),
go to **Rules**, and check that you have accepted them. The data stays locked until you do.

## 3. Import the notebook

1. Go to [kaggle.com/code](https://www.kaggle.com/code) and click **New Notebook**.
2. In the editor, open **File > Import Notebook** (some versions say **Upload Notebook**).
3. Choose `brain_bleed_kaggle.ipynb` and confirm.

## 4. Add the data

1. In the right panel, click **Add Input**.
2. Search for `RSNA Intracranial Hemorrhage Detection` and choose the **competition**, not a
   dataset that someone else uploaded.
3. Click the **+** next to it. It now appears under **Input**.

Nothing is downloaded to your computer.

## 5. Turn on the GPU and the internet

1. Open **Settings > Accelerator** and choose **GPU T4 x2**. Do not choose P100, because newer
   PyTorch versions no longer support it.
2. Open **Settings**. If you see **Turn on internet**, click it. If it is already on, leave it.

If these are gray, verify your phone number in your Kaggle account settings and reload the page.

## 6. Run the short test

1. Leave `QUICK_TEST = True` in the Settings cell.
2. Click **Run All**.
3. Wait until the last cell prints **ALL DONE (quick test: these scores mean nothing yet)**.

If a cell turns red, stop there. The last lines under it say what went wrong, and the table at the
end of this page covers the common cases.

## 7. Start the real run

1. In the Settings cell, change `QUICK_TEST = True` to `QUICK_TEST = False`.
2. Click **Save Version** at the top right.
3. Choose **Save & Run All (Commit)**. Under **Advanced Settings**, check that it runs with the
   GPU.
4. Click **Save**.
5. Stop the open session with the power button, so it does not use up your GPU hours.

You can close the browser now. Kaggle runs a fresh copy from the first cell. The slow parts are
reading about 750,000 file headers, limited to 90 minutes, and then the training. Both print
their progress in the version's **Logs**. Kaggle gives about 30 GPU hours a week and stops a
run at 12 hours.

## 8. Get the results

1. Open the finished version and go to its **Output** tab.
2. Download **results.zip**. It has only scores and charts, so it is safe to share.
3. Download **model.pt** and keep it for the demo app.

## Keep these private

- **The notebook.** Leave it private on Kaggle. Its output has pictures made from real scans.
- **`private_do_not_share`.** These are the heatmaps on real scans. Look at them, but do not post
  them or put them on GitHub. The dataset may not be redistributed.
- **Your Kaggle API key.** You do not need it for any of this.

## If something goes wrong

| Message | What to do |
|---|---|
| No GPU found, or this GPU does not work | Step 5, choose **GPU T4 x2** |
| Competition data not found | Steps 2 and 4 |
| Could not download the pretrained weights | Step 5, turn on internet |
| CUDA out of memory | Set `BATCH_SIZE = 32` |
| Not enough scratch space | Set `IMAGE_SIZE = 256` |
