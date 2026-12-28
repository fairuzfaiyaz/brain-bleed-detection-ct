"""Local demo: upload a CT slice (DICOM), see six probabilities and a heatmap.

    python app.py --weights model.pt
"""

import argparse
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import torch

from bleed import CLASSES
from bleed.data import load_slice
from bleed.heatmap import overlay
from bleed.model import load_checkpoint, predict_with_heatmaps
from bleed.synthetic import head, write_dicom

NOTE = (
    "**Research and education only. This is not a medical device and must not be used "
    "for diagnosis.** Files are processed on your own computer."
)


QUICK_TEST_WARNING = (
    "\n\n**These weights come from the quick test, so the predictions mean nothing.** "
    "Use the model file from the real training run."
)


def make_predictor(model, size):

    def run(path, target):
        if not path:
            raise gr.Error("Choose a DICOM file first.")
        try:
            image = load_slice(path, size)
        except Exception as e:
            raise gr.Error(f"Could not read this file as a CT slice: {e}")
        probs, cams = predict_with_heatmaps(model, torch.from_numpy(image)[None])
        probs = probs[0].numpy()
        gray = image[..., 0]
        heat = overlay(gray, cams[0, CLASSES.index(target)].numpy())
        rows = [[c, f"{p:.1%}"] for c, p in zip(CLASSES, probs)]
        return rows, gray, heat

    return run


def example_files():
    """Two made-up slices, so the demo works without any patient data."""
    folder = Path(tempfile.mkdtemp())
    for name, bleeds in (("phantom_no_bleed", []), ("phantom_bleed", ["intraparenchymal"])):
        write_dicom(folder / f"{name}.dcm", head(bleeds, rng=np.random.default_rng(1)), "PHANTOM")
    return [[str(p), "any"] for p in sorted(folder.glob("*.dcm"))]


def build(weights):
    model, config = load_checkpoint(weights)
    run = make_predictor(model, config["image_size"])
    note = NOTE + (QUICK_TEST_WARNING if config.get("quick_test") else "")
    with gr.Blocks(title="Brain bleed detection on CT", analytics_enabled=False) as demo:
        gr.Markdown(f"# Brain bleed detection on CT\n{note}")
        with gr.Row():
            with gr.Column():
                file = gr.File(label="CT slice (.dcm)", type="filepath")
                target = gr.Dropdown(CLASSES, value="any", label="Heatmap for")
                button = gr.Button("Analyze", variant="primary")
            table = gr.Dataframe(headers=["Output", "Probability"], label="Prediction",
                                 interactive=False)
        with gr.Row():
            scan = gr.Image(label="Brain window")
            heat = gr.Image(label="Where the model looks (scaled to its own maximum)")
        outputs = [table, scan, heat]
        button.click(run, [file, target], outputs)
        gr.Examples(example_files(), [file, target],
                    label="Computer-made test shapes, not real scans")
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="model.pt")
    args = parser.parse_args()
    if not Path(args.weights).exists():
        raise SystemExit(f"{args.weights} not found. Download the .pt file from your "
                         "Kaggle notebook's Output tab, put it next to app.py, and pass its "
                         "name with --weights.")
    build(args.weights).launch()
