#!/usr/bin/env python3
"""Generate figures for the corrected treatment-classification results."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np


OUT = Path("revision_v2/figures")
OUT.mkdir(parents=True, exist_ok=True)


def style(axis) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#d8ddd9", linewidth=0.8)
    axis.set_axisbelow(True)


def mean_metric(path: str, key: str) -> float:
    runs = json.loads(Path(path).read_text(encoding="utf-8"))
    return 100.0 * float(np.mean([run[key] for run in runs]))


def main_comparison() -> None:
    baselines = json.loads(Path("experiments/results/treatment_baselines.json").read_text(encoding="utf-8"))
    baseline_lookup = {
        (item["model"], item["features"]): 100.0 * float(item["accuracy"])
        for item in baselines
    }
    labels = ["DAFN-T", "No MRDS", "No GRU", "RGB only", "Climate only", "Logistic\nRGB+climate", "RF\nclimate"]
    values = [
        mean_metric("experiments/results/dafn_treatment_full_cv.json", "accuracy"),
        mean_metric("experiments/results/dafn_ablation_no_mrds.json", "accuracy"),
        mean_metric("experiments/results/dafn_ablation_no_gru.json", "accuracy"),
        mean_metric("experiments/results/dafn_ablation_rgb_only.json", "accuracy"),
        mean_metric("experiments/results/dafn_ablation_climate_only.json", "accuracy"),
        baseline_lookup[("logistic", "rgb_climate")],
        baseline_lookup[("random_forest", "climate")],
    ]
    colors = ["#4c78a8", "#72b7b2", "#72b7b2", "#f58518", "#54a24b", "#b279a2", "#e45756"]
    fig, axis = plt.subplots(figsize=(8.2, 4.5))
    bars = axis.bar(labels, values, color=colors, width=0.65)
    axis.axhline(14.3, color="#555555", linestyle="--", linewidth=1.0, label="Uniform 7-class baseline")
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(0, 22)
    axis.set_title("Camera-disjoint treatment classification")
    axis.legend(frameon=False, loc="upper right")
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.4, f"{value:.1f}", ha="center", va="bottom")
    style(axis)
    fig.tight_layout()
    fig.savefig(OUT / "camera_disjoint_main.png", dpi=220)
    plt.close(fig)


def shortcut_gap() -> None:
    timeblock_path = Path("experiments/results/dafn_treatment_timeblock_cv_3seed.json")
    if not timeblock_path.is_file():
        timeblock_path = Path("experiments/results/dafn_treatment_timeblock_cv.json")
    timeblock_time = json.loads(timeblock_path.read_text(encoding="utf-8"))
    shortcut = json.loads(Path("experiments/results/time_shortcut_check.json").read_text(encoding="utf-8"))
    logistic = {item["features"]: item for item in shortcut}

    labels = ["DAFN-T", "Logistic RGB+climate"]
    camera = [
        mean_metric("experiments/results/dafn_treatment_full_cv.json", "accuracy"),
        100.0 * float(logistic["rgb_climate"]["accuracy"]),
    ]
    time_block = [
        100.0 * float(np.mean([run["accuracy"] for run in timeblock_time])),
        100.0 * float(logistic["rgb_climate"]["accuracy"]),
    ]
    x = np.arange(len(labels))
    width = 0.34
    fig, axis = plt.subplots(figsize=(7.2, 4.5))
    bars_camera = axis.bar(x - width / 2, camera, width, label="Camera-disjoint", color="#4c78a8")
    bars_time = axis.bar(x + width / 2, time_block, width, label="Time-block", color="#f58518")
    axis.set_xticks(x, labels)
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(0, 100)
    axis.set_title("Camera-disjoint versus time-block evaluation")
    axis.legend(frameon=False)
    for bars in (bars_camera, bars_time):
        for bar in bars:
            value = bar.get_height()
            axis.text(bar.get_x() + bar.get_width() / 2, value + 1.2, f"{value:.1f}", ha="center", va="bottom")
    style(axis)
    fig.tight_layout()
    fig.savefig(OUT / "shortcut_gap.png", dpi=220)
    plt.close(fig)


def degradation() -> None:
    conditions = ["Clean", "Noise", "Brightness", "Occlusion", "Combined"]
    files = [
        "experiments/results/eval_clean.json",
        "experiments/results/eval_noise.json",
        "experiments/results/eval_brightness.json",
        "experiments/results/eval_occlusion.json",
        "experiments/results/eval_combined.json",
    ]
    accuracy = [mean_metric(path, "accuracy") for path in files]
    balanced = [mean_metric(path, "balanced_accuracy") for path in files]
    x = np.arange(len(conditions))
    width = 0.34
    fig, axis = plt.subplots(figsize=(7.2, 4.5))
    axis.bar(x - width / 2, accuracy, width, label="Accuracy", color="#4c78a8")
    axis.bar(x + width / 2, balanced, width, label="Balanced accuracy", color="#54a24b")
    axis.axhline(14.3, color="#555555", linestyle="--", linewidth=1.0, label="Uniform 7-class baseline")
    axis.set_xticks(x, conditions)
    axis.set_ylabel("Percent")
    axis.set_ylim(0, 18)
    axis.set_title("DAFN-T under fixed synthetic degradation")
    axis.legend(frameon=False, loc="upper right")
    style(axis)
    fig.tight_layout()
    fig.savefig(OUT / "degradation_results.png", dpi=220)
    plt.close(fig)


def shortcut_positions() -> None:
    audit = json.loads(Path("experiments/results/shortcut_position_audit.json").read_text(encoding="utf-8"))
    time_results = audit["models"]["time_block"]
    camera_results = audit["models"]["camera"]
    labels = [
        "Position\nlookup",
        "Plant\nlookup",
        "Camera\nlookup",
        "Plant centroid\nto treatment",
        "Camera centroid\nto treatment",
        "DAFN-T\ntime-block",
        "DAFN-T\ncamera-disjoint",
    ]
    values = [
        100.0 * time_results["position_lookup"]["accuracy_with_uncovered_as_wrong"],
        100.0 * time_results["plant_lookup"]["accuracy_with_uncovered_as_wrong"],
        100.0 * time_results["camera_lookup"]["accuracy_with_uncovered_as_wrong"],
        100.0 * time_results["plant_centroid"]["treatment_accuracy_from_predicted_group"],
        100.0 * time_results["camera_centroid"]["treatment_accuracy_from_predicted_group"],
        84.12,
        7.86,
    ]
    colors = ["#f58518", "#f58518", "#e45756", "#54a24b", "#54a24b", "#4c78a8", "#4c78a8"]
    fig, axis = plt.subplots(figsize=(9.2, 5.4))
    bars = axis.bar(labels, values, color=colors, width=0.66)
    axis.axhline(14.3, color="#555555", linestyle="--", linewidth=1.0, label="Uniform 7-class baseline")
    axis.set_ylabel("Accuracy / lookup coverage (%)")
    axis.set_ylim(0, 118)
    axis.set_yticks([0, 20, 40, 60, 80, 100])
    axis.tick_params(axis="x", labelsize=8.5)
    axis.set_title("Shortcut diagnostics: labels are tied to physical positions", pad=10)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2.2,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.text(
        0.5,
        0.012,
        "Camera-disjoint lookup coverage: position, plant, and camera = 0.0%",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#444444",
    )
    axis.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.88))
    style(axis)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(OUT / "shortcut_position_audit.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def mrds_weights() -> None:
    summary = json.loads(Path("experiments/results/mrds_weight_analysis.json").read_text(encoding="utf-8"))
    conditions = ["clean", "noise", "brightness", "occlusion", "combined"]
    visual = [100.0 * summary[condition]["visual_mean"] for condition in conditions]
    climate = [100.0 * summary[condition]["climate_mean"] for condition in conditions]
    x = np.arange(len(conditions))
    width = 0.34
    fig, axis = plt.subplots(figsize=(7.8, 4.5))
    bars_visual = axis.bar(x - width / 2, visual, width, label="Visual weight", color="#4c78a8")
    bars_climate = axis.bar(x + width / 2, climate, width, label="Climate weight", color="#54a24b")
    axis.set_xticks(x, [value.capitalize() for value in conditions])
    axis.set_ylabel("Mean modality weight (%)")
    axis.set_ylim(0, 100)
    axis.set_title("MRDS modality weights under fixed degradation")
    for bars in (bars_visual, bars_climate):
        for bar in bars:
            value = bar.get_height()
            axis.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.2f}", ha="center", va="bottom")
    axis.text(
        0.02,
        0.06,
        "Visual-weight change from clean: +0.0025 to +0.0032 percentage points; 0/15 runs decreased",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        color="#444444",
    )
    axis.legend(frameon=False, loc="upper right")
    style(axis)
    fig.tight_layout()
    fig.savefig(OUT / "mrds_weights_by_condition.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main_comparison()
    shortcut_gap()
    degradation()
    shortcut_positions()
    mrds_weights()
    print(f"Wrote figures to {OUT}")
