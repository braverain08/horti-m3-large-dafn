#!/usr/bin/env python3
"""Create representative masked-crop examples with true/predicted treatment labels."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.extract_visual_features_v2 import load_rows  # noqa: E402
from experiments.evaluate_dafn_features import build_windows  # noqa: E402
from experiments.train_features_cv import (  # noqa: E402
    CLIMATE_FIELDS,
    TREATMENT_MAP,
    assign_split_folds,
    standardize_climate,
)
from tools.paper_tag_masking import apply_mask_boxes  # noqa: E402


def plant_mask_map(path: Path) -> dict[str, list[list[float]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    masks = {}
    for plant in data.get("plants", []):
        boxes = [
            box
            for date_masks in plant.get("masks_by_date", {}).values()
            for box in date_masks
        ]
        if boxes:
            masks[plant["plant_id"]] = boxes
    return masks


def load_visual(features_path: Path):
    data = np.load(features_path, allow_pickle=True)
    visual = data["visual"].astype(np.float32)
    rows = []
    with Path("data/experiment_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest = {row["sample_uid"]: row for row in csv.DictReader(handle)}
    for index in range(len(data["sample_uid"])):
        uid = str(data["sample_uid"][index])
        manifest_row = manifest[uid]
        rows.append(
            {
                "sample_uid": uid,
                "camera_fold": int(data["camera_fold"][index]),
                "Source": str(data["season"][index]),
                "Date": str(data["date"][index]),
                "Number": str(data["plant_id"][index]),
                "camera_view": str(data["camera_view"][index]),
                "label_3class": str(data["label_3class"][index]),
                "label_treatment": str(data["label_treatment"][index]),
                "source_image_ids": (
                    str(data["source_image_ids"][index])
                    if "source_image_ids" in data.files
                    else ""
                ),
                "crop_paths": str(manifest_row["crop_paths"]),
            }
        )
    raw_climate = np.asarray(
        [
            [float(manifest[row["sample_uid"]][field] or 0.0) for field in CLIMATE_FIELDS]
            for row in rows
        ],
        dtype=np.float32,
    )
    return visual, rows, raw_climate


def masked_image(path: Path, boxes):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    output = apply_mask_boxes(rgb, boxes)
    draw = ImageDraw.Draw(output)
    width, height = output.size
    for box in boxes:
        x, y, box_width, box_height = [float(value) for value in box]
        left = max(0, round(x * width - 0.01 * width))
        top = max(0, round(y * height - 0.01 * height))
        right = min(width - 1, round((x + box_width) * width + 0.01 * width))
        bottom = min(height - 1, round((y + box_height) * height + 0.01 * height))
        draw.rectangle((left, top, right, bottom), outline=(255, 190, 0), width=3)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features_clean_masked.npz")
    parser.add_argument("--results", default="experiments/results/dafn_treatment_full_cv.json")
    parser.add_argument("--tag-masks", default="tooling/tag_masks.json")
    parser.add_argument("--output", default="revision_v2/figures/qualitative_examples.png")
    parser.add_argument("--metadata", default="experiments/results/qualitative_examples.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    visual, rows, raw_climate = load_visual(Path(args.features))
    assign_split_folds(rows, "camera")
    masks = plant_mask_map(Path(args.tag_masks))
    runs = json.loads(Path(args.results).read_text(encoding="utf-8"))
    runs_by_fold = {int(run["fold"]): run for run in runs if int(run["seed"]) == 0}

    candidates = []
    for fold in range(5):
        train_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) != fold]
        val_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) == fold]
        climate = standardize_climate(raw_climate, train_rows)
        val_windows = build_windows(rows, val_rows, visual, climate, 5, 2)
        run = runs_by_fold[fold]
        targets = np.asarray(run["targets"], dtype=np.int64)
        predictions = np.asarray(run["predictions"], dtype=np.int64)
        probabilities = np.asarray(run["probabilities"], dtype=np.float64)
        if len(val_windows) != len(targets):
            raise RuntimeError(f"Window mismatch in fold {fold}: {len(val_windows)} vs {len(targets)}")
        for window_index, sample in enumerate(val_windows):
            end_index = sample[3][-1]
            row = rows[end_index]
            boxes = masks.get(row["Number"], [])
            if not boxes:
                continue
            candidates.append(
                {
                    "fold": fold,
                    "window_index": window_index,
                    "sample_uid": row["sample_uid"],
                    "plant_id": row["Number"],
                    "date": row["Date"],
                    "camera_view": row["camera_view"],
                    "path": row["crop_paths"].split(";")[0],
                    "boxes": boxes,
                    "target": int(targets[window_index]),
                    "prediction": int(predictions[window_index]),
                    "confidence": float(probabilities[window_index, predictions[window_index]]),
                    "correct": bool(targets[window_index] == predictions[window_index]),
                }
            )

    rng = np.random.default_rng(args.seed)
    correct = [item for item in candidates if item["correct"]]
    incorrect = [item for item in candidates if not item["correct"]]
    selected = []
    for pool, count in ((correct, 4), (incorrect, 4)):
        if len(pool) < count:
            raise RuntimeError(f"Not enough examples: need {count}, found {len(pool)}")
        indices = rng.choice(len(pool), size=count, replace=False)
        selected.extend(pool[index] for index in indices)
    rng.shuffle(selected)

    fig, axes = plt.subplots(2, 4, figsize=(11.0, 6.6))
    for axis, item in zip(axes.flat, selected):
        image = masked_image(Path(item["path"]), item["boxes"])
        axis.imshow(image)
        axis.axis("off")
        border = "#2f8f5b" if item["correct"] else "#c44e52"
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(border)
            spine.set_linewidth(3)
        true_label = list(TREATMENT_MAP.keys())[item["target"]]
        pred_label = list(TREATMENT_MAP.keys())[item["prediction"]]
        axis.set_title(
            f"Fold {item['fold']} | {item['plant_id']} | {item['date']}\n"
            f"True {true_label} | Pred {pred_label} | p={item['confidence']:.2f}",
            fontsize=9,
            color=border,
        )
    fig.suptitle(
        "Representative held-out plant crops after per-plant paper-label masking\n"
        "Green: correct; red: incorrect; yellow boxes: masked label regions",
        fontsize=12,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)

    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output} and {metadata_path}")


if __name__ == "__main__":
    main()
