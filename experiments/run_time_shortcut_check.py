#!/usr/bin/env python3
"""Diagnostic: compare camera-disjoint and time-block splits with a fixed probe."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.evaluate_baselines import (
    CLIMATE_FIELDS,
    TREATMENT_MAP,
    assign_split_folds,
    build_windows,
    make_features,
    metric_summary,
    standardize_climate,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features_clean_masked.npz")
    parser.add_argument("--output", default="experiments/results/time_shortcut_check.json")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--max-gap-days", type=int, default=2)
    args = parser.parse_args()

    data = np.load(args.features, allow_pickle=True)
    visual = data["visual"].astype(np.float32)
    rows = [
        {
            "sample_uid": str(data["sample_uid"][index]),
            "camera_fold": int(data["camera_fold"][index]),
            "Source": str(data["season"][index]),
            "Date": str(data["date"][index]),
            "Number": str(data["plant_id"][index]),
            "label_treatment": str(data["label_treatment"][index]),
            "source_image_ids": (
                str(data["source_image_ids"][index])
                if "source_image_ids" in data.files
                else ""
            ),
        }
        for index in range(len(data["sample_uid"]))
    ]
    with Path("data/experiment_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest = {row["sample_uid"]: row for row in csv.DictReader(handle)}
    raw_climate = np.asarray(
        [
            [float(manifest[row["sample_uid"]][field] or 0.0) for field in CLIMATE_FIELDS]
            for row in rows
        ],
        dtype=np.float32,
    )
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    assign_split_folds(rows, "time_block")

    output = []
    for feature_mode in ("rgb", "climate", "rgb_climate"):
        targets, predictions = [], []
        fold_results = []
        for fold in folds:
            train_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) != fold]
            val_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) == fold]
            climate = standardize_climate(raw_climate, train_rows)
            train_windows = build_windows(
                rows, train_rows, climate, visual, args.window, args.max_gap_days
            )
            val_windows = build_windows(
                rows, val_rows, climate, visual, args.window, args.max_gap_days
            )
            x_train = make_features(train_windows, visual, climate, feature_mode)
            x_val = make_features(val_windows, visual, climate, feature_mode)
            y_train = np.asarray([sample["label"] for sample in train_windows], dtype=np.int64)
            y_val = np.asarray([sample["label"] for sample in val_windows], dtype=np.int64)
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"),
            )
            model.fit(x_train, y_train)
            fold_predictions = model.predict(x_val).astype(np.int64)
            fold_result = metric_summary(y_val, fold_predictions)
            fold_result.update({"fold": fold, "validation_windows": len(val_windows)})
            fold_results.append(fold_result)
            targets.extend(y_val.tolist())
            predictions.extend(fold_predictions.tolist())
            print(
                f"mode={feature_mode} fold={fold} accuracy={fold_result['accuracy']:.4f} "
                f"balanced_acc={fold_result['balanced_accuracy']:.4f}",
                flush=True,
            )
        overall = metric_summary(targets, predictions)
        overall.update({"features": feature_mode, "split_mode": "time_block", "folds": fold_results})
        output.append(overall)

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
