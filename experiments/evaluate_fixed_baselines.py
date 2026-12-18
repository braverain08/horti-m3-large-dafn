#!/usr/bin/env python3
"""Fixed-budget linear SVM and random-forest baselines."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.evaluate_baselines import (
    CLIMATE_FIELDS,
    assign_split_folds,
    build_windows,
    make_features,
    metric_summary,
    predict_scores,
    standardize_climate,
)


def make_model(name: str):
    if name == "linear_svm":
        return make_pipeline(
            StandardScaler(),
            LinearSVC(
                C=0.01,
                class_weight="balanced",
                dual=False,
                max_iter=2000,
                tol=1e-3,
            ),
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=150,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features_clean_masked.npz")
    parser.add_argument("--output", default="experiments/results/treatment_fixed_baselines.json")
    parser.add_argument("--models", default="linear_svm,random_forest")
    parser.add_argument("--feature-sets", default="rgb,climate,rgb_climate")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--max-gap-days", type=int, default=2)
    parser.add_argument("--split-mode", choices=["camera", "time_block"], default="camera")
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
    assign_split_folds(rows, args.split_mode)
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    models = [value.strip() for value in args.models.split(",") if value.strip()]
    feature_sets = [value.strip() for value in args.feature_sets.split(",") if value.strip()]

    results = []
    for feature_mode in feature_sets:
        for model_name in models:
            print(f"model={model_name} features={feature_mode}", flush=True)
            targets, predictions, scores_list, fold_results = [], [], [], []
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
                model = make_model(model_name)
                model.fit(x_train, y_train)
                fold_predictions = model.predict(x_val).astype(np.int64)
                scores = predict_scores(model, x_val)
                fold_result = metric_summary(y_val, fold_predictions, scores)
                fold_result["fold"] = fold
                fold_results.append(fold_result)
                targets.extend(y_val.tolist())
                predictions.extend(fold_predictions.tolist())
                if scores is not None:
                    scores_list.append(scores)
                print(
                    f"  fold={fold} acc={fold_result['accuracy']:.4f} "
                    f"bal={fold_result['balanced_accuracy']:.4f}",
                    flush=True,
                )
            overall_scores = np.concatenate(scores_list, axis=0) if scores_list else None
            overall = metric_summary(targets, predictions, overall_scores)
            overall.update(
                {
                    "model": model_name,
                    "features": feature_mode,
                    "split_mode": args.split_mode,
                    "folds": fold_results,
                }
            )
            results.append(overall)
            print(
                f"  overall acc={overall['accuracy']:.4f} "
                f"bal={overall['balanced_accuracy']:.4f} f1={overall['macro_f1']:.4f}",
                flush=True,
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
