"""Per-subtype log loss and AUC with patient-level confidence intervals, and charts."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from . import CLASSES

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# The competition counts "any" twice.
COMPETITION_WEIGHTS = np.array([2, 1, 1, 1, 1, 1]) / 7
# With fewer positive patients than this, an interval would look far too certain.
MIN_PATIENTS_FOR_INTERVAL = 5


def log_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def bootstrap_auc(y, p, patients, n=300, seed=0):
    """95% interval for each AUC. Resamples patients, because slices of one patient
    are too alike to count as independent."""
    rng = np.random.default_rng(seed)
    codes, ids = pd.factorize(patients)
    groups = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    draws = []
    for _ in range(n):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(ids), len(ids))])
        draws.append([auc(y[idx, k], p[idx, k]) for k in range(y.shape[1])])
    draws = np.array(draws)
    out = np.full((2, y.shape[1]), np.nan)
    for k in range(y.shape[1]):
        ok = draws[~np.isnan(draws[:, k]), k]
        if len(ok) >= n / 2:
            out[:, k] = np.percentile(ok, [2.5, 97.5])
    return out


def metrics_table(val, probs, train):
    """One row per output. `baseline_log_loss` is what you get by always predicting
    the training frequency, so a useful model must be below it."""
    y = val[CLASSES].to_numpy("float64")
    low, high = bootstrap_auc(y, probs, val["patient"].to_numpy())
    rows = []
    for k, c in enumerate(CLASSES):
        n_patients = int(val.loc[val[c] == 1, "patient"].nunique())
        if n_patients < MIN_PATIENTS_FOR_INTERVAL:
            low[k] = high[k] = np.nan
        rows.append({
            "output": c,
            "positive_slices": int(y[:, k].sum()),
            "positive_patients": n_patients,
            "log_loss": log_loss(y[:, k], probs[:, k]),
            "baseline_log_loss": log_loss(y[:, k], np.full(len(y), train[c].mean())),
            "auc": auc(y[:, k], probs[:, k]),
            "auc_low": low[k],
            "auc_high": high[k],
        })
    return pd.DataFrame(rows).set_index("output")


def weighted_log_loss(metrics, column="log_loss"):
    return float((metrics[column].to_numpy() * COMPETITION_WEIGHTS).sum())


# ---------------------------------------------------------------- charts

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_roc(val, probs, metrics):
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4), sharex=True, sharey=True,
                             layout="constrained")
    for k, (ax, c) in enumerate(zip(axes.flat, CLASSES)):
        _style(ax)
        y = val[c].to_numpy()
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, dashes=(4, 2.7))
        if 0 < y.sum() < len(y):
            fpr, tpr, _ = roc_curve(y, probs[:, k])
            ax.plot(fpr, tpr, color=BLUE, linewidth=2, solid_capstyle="round")
            note = f"AUC {metrics.loc[c, 'auc']:.3f}"
        else:
            note = "no positive slices"
        ax.set_title(f"{c}\n{note}", fontsize=10, color=INK, loc="left")
        ax.set_aspect("equal")
    fig.supxlabel("False positive rate", fontsize=10, color=MUTED)
    fig.supylabel("True positive rate", fontsize=10, color=MUTED)
    fig.suptitle("ROC curve per output, validation patients (dashed: chance)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    return fig


def plot_auc(metrics):
    m = metrics.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
    _style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(m))
    ax.hlines(y, m["auc_low"], m["auc_high"], color=BLUE, linewidth=2)
    ax.plot(m["auc"], y, "o", color=BLUE, markersize=9, markeredgecolor="white",
            markeredgewidth=2)
    for i, v in enumerate(m["auc"]):
        if not np.isnan(v):
            ax.annotate(f"{v:.3f}", (v, i), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
    ax.set_yticks(y, [f"{c} ({int(n)} patient{'' if n == 1 else 's'})" for c, n in
                      zip(m.index, m["positive_patients"])])
    ax.set_ylim(-0.5, len(m) - 0.3)
    ax.set_xlabel("AUC", fontsize=10, color=MUTED)
    ax.set_title("Validation AUC with 95% interval", fontsize=12, color=INK, loc="left")
    return fig


def plot_history(history):
    fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
    _style(ax)
    for col, name, color in (("train_loss", "Training", BLUE),
                             ("val_loss", "Validation", ORANGE)):
        ax.plot(history["epoch"], history[col], color=color, linewidth=2, marker="o",
                markersize=8, markeredgecolor="white", markeredgewidth=2, label=name)
    ax.set_xticks(history["epoch"])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Epoch", fontsize=10, color=MUTED)
    ax.set_title("Log loss, mean of the 6 outputs", fontsize=12, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    return fig


def save_results(folder, metrics, history, counts, val, probs, config):
    """Totals and charts only: no scans, image names, patient IDs or labels."""
    folder.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(folder / "metrics.csv")
    history.to_csv(folder / "history.csv", index=False)
    counts.to_csv(folder / "class_counts.csv")
    summary = {
        "weighted_log_loss": weighted_log_loss(metrics),
        "weighted_baseline_log_loss": weighted_log_loss(metrics, "baseline_log_loss"),
        "mean_auc": float(metrics["auc"].mean()),
        "config": config,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, fig in (("roc", plot_roc(val, probs, metrics)), ("auc", plot_auc(metrics)),
                      ("training", plot_history(history))):
        fig.savefig(folder / f"{name}.png", dpi=150)
        plt.close(fig)
    return summary
