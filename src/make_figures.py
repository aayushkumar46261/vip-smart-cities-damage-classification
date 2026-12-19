"""Generate publication-quality report figures from saved CSV/JSON experiment logs.

Run:
    python -m src.make_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs.config import FIGURES_DIR, RESULTS_DIR


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )


def plot_model_progression(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "model_progression.csv")
    df["pct"] = df["val_accuracy"] * 100

    color_map = {
        "Transfer Learning CNN": "#4E79A7",
        "Frozen ViT + Linear": "#F28E2B",
        "CNN Ensemble": "#76B7B2",
        "Multi-Family Ensemble": "#218677",
    }
    colors = [color_map.get(fam, "#6286A4") for fam in df["family"]]

    fig, ax = plt.subplots(figsize=(9.5, 6.2), layout="constrained")
    bars = ax.barh(df["method"], df["pct"], color=colors, height=0.68)
    ax.bar_label(bars, labels=[f"{v:.2f}%" for v in df["pct"]], padding=4, fontsize=9.5)
    ax.set(
        xlabel="Validation Accuracy (%) — 828 Holdout Images",
        title="Model Progression: Baseline to Multi-Family Ensemble",
        xlim=(55, 85),
    )
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in color_map.values()]
    ax.legend(handles, color_map.keys(), loc="lower right", frameon=True, fontsize=9)
    fig.savefig(figures_dir / "model_progression.png", dpi=300)
    plt.close(fig)


def plot_training_curves(
    csv_path: Path,
    title_prefix: str,
    stage_breaks: list[tuple[float, str]],
    out_path: Path,
) -> None:
    df = pd.read_csv(csv_path)
    epochs = df["epoch"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, col, label in zip(axes, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        ax.plot(epochs, df[col], color="#237DAD", linewidth=2, label="Training")
        ax.plot(epochs, df[f"val_{col}"], color="#CF7034", linewidth=2, label="Validation")
        for x_pos, text in stage_breaks:
            ax.axvline(x_pos, color="gray", linestyle="--", linewidth=1.2, alpha=0.8)
            ax.text(x_pos + 0.15, ax.get_ylim()[0], text, fontsize=8, color="#555555", rotation=90, va="bottom")
        ax.set(xlabel="Epoch", ylabel=label, title=f"{title_prefix} — {label}")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_confusion_matrix(summary_path: Path, figures_dir: Path) -> None:
    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)
    cm = np.array(data["efficientnet_confusion_matrix"]["matrix"])
    labels = data["efficientnet_confusion_matrix"]["labels"]

    fig, ax = plt.subplots(figsize=(5.4, 4.5), layout="constrained")
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Class",
        ylabel="Actual Class",
        title="EfficientNetB0 Confusion Matrix (593/828)",
    )
    thresh = cm.max() / 2
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=12,
                color="white" if cm[i, j] > thresh else "#142A40",
            )
    fig.colorbar(im, ax=ax, label="Number of Images", shrink=0.85)
    fig.savefig(figures_dir / "efficientnet_confusion_matrix.png", dpi=300)
    plt.close(fig)


def plot_dinov2_cv(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "dinov2_cv_results.csv")
    labels = [f"{r.classifier}\n({r.features}, C={r.C:g})" for r in df.itertuples()]
    means = df["oof_accuracy"].to_numpy() * 100
    fold_cols = ["fold_1", "fold_2", "fold_3", "fold_4", "fold_5"]
    stds = df[fold_cols].to_numpy().std(axis=1) * 100

    fig, ax = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color="#218677", alpha=0.9, width=0.6)
    ax.bar_label(bars, labels=[f"{m:.2f}%" for m in means], padding=10, fontsize=9.5)
    ax.set(
        xticks=x,
        xticklabels=labels,
        ylabel="5-Fold Out-of-Fold Accuracy (%)",
        title="DINOv2-base Frozen Feature Classifiers (5-Fold CV)",
        ylim=(64, 79),
    )
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(figures_dir / "dinov2_cv_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    set_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_model_progression(RESULTS_DIR, FIGURES_DIR)
    plot_training_curves(
        RESULTS_DIR / "convnext_training_log.csv",
        "ConvNeXt-Tiny",
        [(6.5, "Fine-tuning"), (19.5, "LR -> 5e-6")],
        FIGURES_DIR / "convnext_training_curves.png",
    )
    plot_training_curves(
        RESULTS_DIR / "efficientnet_training_log.csv",
        "EfficientNetB0",
        [(6.5, "Weighted FT"), (16.5, "Unweighted FT")],
        FIGURES_DIR / "efficientnet_full_curves.png",
    )
    plot_confusion_matrix(RESULTS_DIR / "summary_metrics.json", FIGURES_DIR)
    plot_dinov2_cv(RESULTS_DIR, FIGURES_DIR)
    print(f"Generated figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
