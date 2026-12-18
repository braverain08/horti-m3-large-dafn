#!/usr/bin/env python3
"""Generate figures supported by the completed data audit."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-cache")

import matplotlib.pyplot as plt
import csv


OUT = Path("revision_v2/figures")
OUT.mkdir(parents=True, exist_ok=True)


def style_axes(axis) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#d8ddd9", linewidth=0.8)
    axis.set_axisbelow(True)


def label_distribution() -> None:
    seasons = ["2024", "2025"]
    healthy = [4785, 60]
    stress = [0, 2802]
    other = [237, 0]
    x = range(len(seasons))
    width = 0.58

    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    axis.bar(x, healthy, width, label="Healthy", color="#3d8b62")
    axis.bar(x, stress, width, bottom=healthy, label="Stress", color="#d06b3c")
    axis.bar(
        x,
        other,
        width,
        bottom=[healthy[index] + stress[index] for index in range(len(seasons))],
        label="Other",
        color="#d5a63d",
    )
    axis.set_xticks(list(x), seasons)
    axis.set_ylabel("Plant-date records with crops")
    axis.set_xlabel("Season")
    axis.set_title("Label distribution in the cropped evaluation manifest")
    axis.legend(frameon=False, ncol=3, loc="upper right")
    style_axes(axis)
    fig.tight_layout()
    fig.savefig(OUT / "label_distribution_by_season.png", dpi=220)
    plt.close(fig)


def shortcut_baselines() -> None:
    labels = [
        "Season",
        "Date",
        "Season +\\ntreatment",
        "Season + treatment\\n+ date",
    ]
    accuracy = [99.22, 99.90, 99.22, 100.0]
    colors = ["#3d8b62", "#4c78a8", "#8064a2", "#d06b3c"]

    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    bars = axis.bar(labels, accuracy, color=colors, width=0.62)
    axis.set_ylim(98.5, 100.25)
    axis.set_ylabel("Binary accuracy (%)")
    axis.set_title("Accuracy of non-visual shortcut rules")
    for bar, value in zip(bars, accuracy):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.05,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
        )
    style_axes(axis)
    fig.tight_layout()
    fig.savefig(OUT / "shortcut_baselines.png", dpi=220)
    plt.close(fig)


def treatment_distribution() -> None:
    with open("data/experiment_manifest.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    treatments = ["1", "2", "3", "4", "5", "6", "CK"]
    folds = ["0", "1", "2", "3", "4"]
    counts = {
        fold: [sum(row["camera_fold"] == fold and row["label_treatment"] == treatment for row in rows) for treatment in treatments]
        for fold in folds
    }
    colors = ["#3d8b62", "#4c78a8", "#8064a2", "#d06b3c", "#d5a63d", "#65a6a1", "#7c6f64"]
    bottom = [0] * len(folds)
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for index, treatment in enumerate(treatments):
        values = [counts[fold][index] for fold in folds]
        axis.bar(folds, values, bottom=bottom, label=treatment, color=colors[index], width=0.62)
        bottom = [bottom[pos] + values[pos] for pos in range(len(folds))]
    axis.set_xlabel("Camera-disjoint fold")
    axis.set_ylabel("Plant-date records with crops")
    axis.set_title("Treatment distribution across camera-disjoint folds")
    axis.legend(title="Treatment", frameon=False, ncol=4, loc="upper right")
    style_axes(axis)
    fig.tight_layout()
    fig.savefig(OUT / "treatment_distribution_by_fold.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    label_distribution()
    shortcut_baselines()
    treatment_distribution()
    print(f"Wrote figures to {OUT}")
