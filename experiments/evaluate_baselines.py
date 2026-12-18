#!/usr/bin/env python3
"""Evaluate tuned non-neural baselines on camera-disjoint treatment windows."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


CLIMATE_FIELDS = [
    "Air_Temperature",
    "Relative_Humidity",
    "Light_Intensity",
    "CO2",
    "Soil_Moisture",
    "Soil_Temperature",
]
TREATMENT_MAP = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 4, "6": 5, "CK": 6}
LABELS = list(range(7))


def standardize_climate(raw_climate: np.ndarray, train_indices: list[int]) -> np.ndarray:
    values = np.nan_to_num(raw_climate[train_indices], nan=0.0, posinf=0.0, neginf=0.0)
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return np.nan_to_num((raw_climate - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)


def assign_split_folds(rows, split_mode: str) -> None:
    if split_mode == "camera":
        for row in rows:
            row["split_fold"] = int(row["camera_fold"])
        return
    dates_by_source = defaultdict(list)
    for row in rows:
        if row["Date"] not in dates_by_source[row["Source"]]:
            dates_by_source[row["Source"]].append(row["Date"])
    date_folds = {}
    for source, dates in dates_by_source.items():
        dates.sort()
        for index, date in enumerate(dates):
            date_folds[(source, date)] = min(4, index * 5 // len(dates))
    for row in rows:
        row["split_fold"] = date_folds[(row["Source"], row["Date"])]


def build_windows(rows, allowed_rows, climate, visual, window: int, max_gap_days: int):
    allowed = set(allowed_rows)
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        if index not in allowed:
            continue
        label = row["label_treatment"]
        if label not in TREATMENT_MAP:
            continue
        grouped[(row["Source"], row["Number"])].append((row["Date"], index, TREATMENT_MAP[label]))

    output = []
    for plant_key, items in grouped.items():
        items.sort(key=lambda item: item[0])
        dates = [datetime.strptime(item[0], "%Y%m%d").date() for item in items]
        for end in range(window - 1, len(items)):
            start = end - window + 1
            if any((dates[index + 1] - dates[index]).days > max_gap_days for index in range(start, end)):
                continue
            window_items = items[start : end + 1]
            indices = [item[1] for item in window_items]
            output.append(
                {
                    "indices": indices,
                    "label": window_items[-1][2],
                    "plant": f"{plant_key[0]}:{plant_key[1]}",
                    "source_images": "|".join(
                        sorted(
                            {
                                source_id
                                for index in indices
                                for source_id in rows[index].get("source_image_ids", "").split(";")
                                if source_id
                            }
                        )
                    ),
                    "date": window_items[-1][0],
                }
            )
    return output


def make_features(samples, visual, climate, mode: str) -> np.ndarray:
    values = []
    for sample in samples:
        indices = sample["indices"]
        image = visual[indices].mean(axis=0)
        env = climate[indices].reshape(-1)
        if mode == "rgb":
            values.append(image)
        elif mode == "climate":
            values.append(env)
        elif mode == "rgb_climate":
            values.append(np.concatenate([image, env]))
        else:
            raise ValueError(mode)
    return np.asarray(values, dtype=np.float32)


def metric_summary(targets, predictions, probabilities=None) -> dict:
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=LABELS, zero_division=0
    )
    result = {
        "n": int(len(targets)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=LABELS, average="macro", zero_division=0)),
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "support_per_class": support.tolist(),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=LABELS).tolist(),
    }
    if probabilities is not None and len(np.unique(targets)) > 1:
        try:
            result["auroc_ovr"] = float(
                roc_auc_score(targets, probabilities, multi_class="ovr", average="macro", labels=LABELS)
            )
        except ValueError:
            result["auroc_ovr"] = None
    else:
        result["auroc_ovr"] = None
    return result


def classifier_candidates(name: str):
    if name == "logistic":
        return [
            (
                f"C={value}",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=value,
                        max_iter=3000,
                        class_weight="balanced",
                        solver="lbfgs",
                    ),
                ),
            )
            for value in (0.01, 0.1, 1.0)
        ]
    if name == "linear_svm":
        return [
            (
                f"C={value}",
                make_pipeline(
                    StandardScaler(),
                    LinearSVC(
                        C=value,
                        class_weight="balanced",
                        dual=False,
                        max_iter=5000,
                        tol=1e-3,
                    ),
                ),
            )
            for value in (0.01, 0.1)
        ]
    if name == "random_forest":
        return [
            (
                f"max_features={value}",
                RandomForestClassifier(
                    n_estimators=150,
                    max_features=value,
                    min_samples_leaf=1,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=42,
                ),
            )
            for value in ("sqrt", 0.1)
        ]
    raise ValueError(name)


def fit_with_inner_selection(name, train_samples, x_train, y_train, groups):
    groups = np.asarray(groups)
    splitter = GroupKFold(n_splits=3)
    best_model = None
    best_score = -1.0
    best_settings = None
    for setting, model in classifier_candidates(name):
        scores = []
        for inner_train, inner_val in splitter.split(x_train, y_train, groups):
            model.fit(x_train[inner_train], y_train[inner_train])
            predictions = model.predict(x_train[inner_val])
            scores.append(balanced_accuracy_score(y_train[inner_val], predictions))
        mean_score = float(np.mean(scores))
        if mean_score > best_score:
            best_score = mean_score
            best_model = model
            best_settings = setting
    best_model.fit(x_train, y_train)
    return best_model, best_settings, best_score


def predict_scores(model, x_values):
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(x_values)
    elif hasattr(model, "decision_function"):
        raw = model.decision_function(x_values)
        if raw.ndim == 1:
            raw = np.stack([-raw, raw], axis=1)
    else:
        return None

    if raw.ndim == 1:
        raw = raw[:, None]
    if raw.shape[1] == len(LABELS):
        return raw

    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "steps"):
        classes = model.steps[-1][1].classes_
    output = np.full((len(x_values), len(LABELS)), -1e9, dtype=np.float64)
    for column, class_index in enumerate(classes):
        output[:, int(class_index)] = raw[:, column]
    return output


def run(model_name, rows, visual, raw_climate, folds, window, max_gap_days, feature_mode, split_mode):
    all_targets, all_predictions, all_scores = [], [], []
    all_plant_groups, all_source_groups = [], []
    fold_results = []
    for fold in folds:
        train_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) != fold]
        val_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) == fold]
        climate = standardize_climate(raw_climate, train_rows)
        train_samples = build_windows(rows, train_rows, climate, visual, window, max_gap_days)
        val_samples = build_windows(rows, val_rows, climate, visual, window, max_gap_days)
        x_train = make_features(train_samples, visual, climate, feature_mode)
        x_val = make_features(val_samples, visual, climate, feature_mode)
        y_train = np.asarray([sample["label"] for sample in train_samples], dtype=np.int64)
        y_val = np.asarray([sample["label"] for sample in val_samples], dtype=np.int64)
        groups = np.asarray([sample["plant"] for sample in train_samples])

        model, setting, inner_score = fit_with_inner_selection(
            model_name, train_samples, x_train, y_train, groups
        )
        predictions = model.predict(x_val).astype(np.int64)
        scores = predict_scores(model, x_val)
        fold_result = metric_summary(y_val, predictions, scores)
        fold_result.update(
            {
                "fold": fold,
                "model": model_name,
                "features": feature_mode,
                "split_mode": split_mode,
                "selected_setting": setting,
                "inner_balanced_accuracy": inner_score,
            }
        )
        fold_results.append(fold_result)
        all_targets.extend(y_val.tolist())
        all_predictions.extend(predictions.tolist())
        all_plant_groups.extend(sample["plant"] for sample in val_samples)
        all_source_groups.extend(sample["source_images"] for sample in val_samples)
        if scores is not None:
            all_scores.append(scores)

    overall_scores = np.concatenate(all_scores, axis=0) if all_scores else None
    overall = metric_summary(all_targets, all_predictions, overall_scores)
    overall["predictions"] = all_predictions
    overall["targets"] = all_targets
    overall["validation_plant_groups"] = all_plant_groups
    overall["validation_source_image_groups"] = all_source_groups
    overall.update(
        {
            "model": model_name,
            "features": feature_mode,
            "split_mode": split_mode,
            "folds": fold_results,
        }
    )
    return overall


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features_frozen_masked.npz")
    parser.add_argument("--output", default="experiments/results/treatment_baselines.json")
    parser.add_argument("--models", default="logistic,linear_svm,random_forest")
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
            print(f"Evaluating model={model_name} features={feature_mode}", flush=True)
            result = run(
                model_name,
                rows,
                visual,
                raw_climate,
                folds,
                args.window,
                args.max_gap_days,
                feature_mode,
                args.split_mode,
            )
            results.append(result)
            print(
                f"  accuracy={result['accuracy']:.4f} "
                f"balanced_acc={result['balanced_accuracy']:.4f} "
                f"macro_f1={result['macro_f1']:.4f}",
                flush=True,
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
