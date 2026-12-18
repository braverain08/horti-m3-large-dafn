#!/usr/bin/env python3
"""CPU-only audit of position, camera, and plant-identity shortcut predictors."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.evaluate_baselines import (
    CLIMATE_FIELDS,
    TREATMENT_MAP,
    assign_split_folds,
    build_windows,
    standardize_climate,
)


def load_rows(features_path: Path):
    data = np.load(features_path, allow_pickle=True)
    visual = data["visual"].astype(np.float32)
    with Path("data/experiment_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest = {row["sample_uid"]: row for row in csv.DictReader(handle)}
    rows = []
    for index in range(len(data["sample_uid"])):
        uid = str(data["sample_uid"][index])
        source_row = manifest[uid]
        rows.append(
            {
                "sample_uid": uid,
                "camera_fold": int(data["camera_fold"][index]),
                "camera_view": str(data["camera_view"][index]),
                "Source": str(data["season"][index]),
                "Date": str(data["date"][index]),
                "Number": str(data["plant_id"][index]),
                "label_treatment": str(data["label_treatment"][index]),
                "roi_slot_id": str(source_row["roi_slot_id"]),
                "source_image_ids": (
                    str(data["source_image_ids"][index])
                    if "source_image_ids" in data.files
                    else ""
                ),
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


def mode_label(labels):
    return Counter(labels).most_common(1)[0][0]


def accuracy(targets, predictions):
    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    valid = predictions >= 0
    return {
        "n": int(len(targets)),
        "covered": int(valid.sum()),
        "coverage": float(valid.mean()) if len(targets) else 0.0,
        "accuracy_if_covered": float((targets[valid] == predictions[valid]).mean())
        if valid.any()
        else 0.0,
        "accuracy_with_uncovered_as_wrong": float((targets[valid] == predictions[valid]).sum() / max(len(targets), 1)),
    }


def categorical_key(row, kind: str):
    if kind == "position":
        return (row["camera_view"], row["roi_slot_id"])
    if kind == "plant":
        return (row["Source"], row["Number"])
    if kind == "camera":
        return (row["Source"], row["camera_view"])
    raise ValueError(kind)


def lookup_fold(rows, train_windows, val_windows, kind: str):
    key_to_labels = defaultdict(list)
    for sample in train_windows:
        end_row = rows[sample["indices"][-1]]
        key_to_labels[categorical_key(end_row, kind)].append(sample["label"])
    mapping = {key: mode_label(values) for key, values in key_to_labels.items()}
    targets, predictions = [], []
    for sample in val_windows:
        end_row = rows[sample["indices"][-1]]
        key = categorical_key(end_row, kind)
        target = sample["label"]
        targets.append(target)
        predictions.append(mapping.get(key, -1))
    return accuracy(targets, predictions)


def centroid_fold(rows, visual, train_windows, val_windows, kind: str):
    if kind == "plant":
        def group_key(row):
            return (row["Source"], row["Number"])
        group_rows = defaultdict(list)
    elif kind == "camera":
        def group_key(row):
            return (row["Source"], row["camera_view"])
        group_rows = defaultdict(list)
    else:
        raise ValueError(kind)

    # Use training row features, not window means, so centroids represent identities.
    required_rows = sorted({index for sample in train_windows for index in sample["indices"]})
    for index in required_rows:
        group_rows[group_key(rows[index])].append(index)
    groups = sorted(group_rows)
    group_to_index = {group: index for index, group in enumerate(groups)}
    centroids = np.stack([visual[group_rows[group]].mean(axis=0) for group in groups]).astype(np.float32)
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)

    group_to_treatment = {}
    for group, indices in group_rows.items():
        counts = Counter(rows[index]["label_treatment"] for index in indices)
        group_to_treatment[group] = TREATMENT_MAP[counts.most_common(1)[0][0]]

    val_features = np.stack([visual[sample["indices"]].mean(axis=0) for sample in val_windows]).astype(np.float32)
    val_features /= np.maximum(np.linalg.norm(val_features, axis=1, keepdims=True), 1e-8)
    similarities = val_features @ centroids.T
    best = similarities.argmax(axis=1)
    predicted_groups = [groups[index] for index in best]
    predicted_treatments = [group_to_treatment[group] for group in predicted_groups]
    targets = np.asarray([sample["label"] for sample in val_windows], dtype=np.int64)
    predicted_treatments = np.asarray(predicted_treatments, dtype=np.int64)
    true_groups = [group_key(rows[sample["indices"][-1]]) for sample in val_windows]
    covered = [group in group_to_index for group in true_groups]
    plant_top1 = np.asarray([predicted == true for predicted, true in zip(predicted_groups, true_groups)])
    return {
        "n": int(len(targets)),
        "group_coverage": float(np.mean(covered)) if covered else 0.0,
        "group_top1_accuracy_if_covered": float(plant_top1[np.asarray(covered)].mean())
        if np.any(covered)
        else 0.0,
        "treatment_accuracy_from_predicted_group": float((targets == predicted_treatments).mean()),
    }


def summarize_folds(results):
    total = sum(item["n"] for item in results)
    if "accuracy_with_uncovered_as_wrong" in results[0]:
        weighted_acc = sum(item["n"] * item["accuracy_with_uncovered_as_wrong"] for item in results)
        return {
            "folds": results,
            "n": total,
            "accuracy_with_uncovered_as_wrong": weighted_acc / max(total, 1),
            "mean_fold_accuracy_if_covered": float(
                np.mean([item["accuracy_if_covered"] for item in results])
            ),
            "mean_coverage": float(np.mean([item["coverage"] for item in results])),
        }
    weighted_acc = sum(
        item["n"] * item["treatment_accuracy_from_predicted_group"] for item in results
    )
    return {
        "folds": results,
        "n": total,
        "treatment_accuracy_from_predicted_group": weighted_acc / max(total, 1),
        "mean_group_coverage": float(np.mean([item["group_coverage"] for item in results])),
        "mean_group_top1_accuracy_if_covered": float(
            np.mean([item["group_top1_accuracy_if_covered"] for item in results])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features_clean_masked.npz")
    parser.add_argument("--output", default="experiments/results/shortcut_position_audit.json")
    parser.add_argument("--folds", default="0,1,2,3,4")
    args = parser.parse_args()

    visual, rows, raw_climate = load_rows(Path(args.features))
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    position_labels = defaultdict(list)
    for row in rows:
        position_labels[categorical_key(row, "position")].append(row["label_treatment"])
    position_purity = sum(
        max(Counter(values).values()) for values in position_labels.values()
    ) / max(len(rows), 1)
    output = {
        "features": args.features,
        "position_label_purity": float(position_purity),
        "unique_positions": len(position_labels),
        "models": {},
    }
    for split_mode in ("camera", "time_block"):
        assign_split_folds(rows, split_mode)
        split_result = {}
        for fold in folds:
            train_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) != fold]
            val_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) == fold]
            climate = standardize_climate(raw_climate, train_rows)
            train_windows = build_windows(rows, train_rows, climate, visual, 5, 2)
            val_windows = build_windows(rows, val_rows, climate, visual, 5, 2)
            split_result[fold] = {
                "train_windows": len(train_windows),
                "validation_windows": len(val_windows),
                "position_lookup": lookup_fold(rows, train_windows, val_windows, "position"),
                "plant_lookup": lookup_fold(rows, train_windows, val_windows, "plant"),
                "camera_lookup": lookup_fold(rows, train_windows, val_windows, "camera"),
                "plant_centroid": centroid_fold(rows, visual, train_windows, val_windows, "plant"),
                "camera_centroid": centroid_fold(rows, visual, train_windows, val_windows, "camera"),
            }
        output["models"][split_mode] = {
            key: summarize_folds([split_result[fold][key] for fold in folds])
            for key in ("position_lookup", "plant_lookup", "camera_lookup", "plant_centroid", "camera_centroid")
        }
        output["models"][split_mode]["fold_details"] = split_result

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["models"], indent=2))
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
