#!/usr/bin/env python3
"""Aggregate OOF predictions and grouped-bootstrap confidence intervals."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


LABELS = list(range(7))


def binary_auroc(scores, positives):
    scores = np.asarray(scores, dtype=np.float64)
    positives = np.asarray(positives, dtype=bool)
    n_pos = int(positives.sum())
    n_neg = len(positives) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + end + 1) / 2.0
        start = end
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def metrics_from_matrix(matrix: np.ndarray) -> dict:
    matrix = np.asarray(matrix, dtype=np.int64)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    true_positive = np.diag(matrix).astype(np.float64)
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=support > 0)
    precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    result = {
        "n": int(matrix.sum()),
        "accuracy": float(np.trace(matrix) / max(matrix.sum(), 1)),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1.mean()),
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "confusion_matrix": matrix.tolist(),
    }
    return result


def compute_metrics(targets, predictions, probabilities=None) -> dict:
    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        matrix[target, prediction] += 1
    result = metrics_from_matrix(matrix)
    if probabilities is not None and len(np.unique(targets)) > 1:
        probabilities = np.asarray(probabilities, dtype=np.float64)
        per_class = [
            binary_auroc(probabilities[:, class_index], targets == class_index)
            for class_index in LABELS
        ]
        valid = [value for value in per_class if value is not None]
        result["auroc_ovr"] = float(np.mean(valid)) if valid else None
        result["auroc_per_class"] = per_class
    else:
        result["auroc_ovr"] = None
    return result


def grouped_bootstrap(targets, predictions, groups, repetitions=2000, seed=42) -> dict:
    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    group_matrices = defaultdict(lambda: np.zeros((len(LABELS), len(LABELS)), dtype=np.int64))
    for target, prediction, group in zip(targets, predictions, groups):
        group_matrices[str(group)][target, prediction] += 1
    matrices = np.stack(list(group_matrices.values()))
    rng = np.random.default_rng(seed)
    values = {"accuracy": [], "balanced_accuracy": [], "macro_f1": []}
    for _ in range(repetitions):
        chosen = rng.integers(0, len(matrices), size=len(matrices))
        metrics = metrics_from_matrix(matrices[chosen].sum(axis=0))
        for key in values:
            values[key].append(metrics[key])
    return {
        key: {
            "low": float(np.percentile(scores, 2.5)),
            "high": float(np.percentile(scores, 97.5)),
        }
        for key, scores in values.items()
    }


def summarize_main(path: Path) -> list[dict]:
    runs = json.loads(path.read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    for run in runs:
        grouped[(run["task"], run["variant"], run["input_mode"])].append(run)

    summaries = []
    for (task, variant, input_mode), items in sorted(grouped.items()):
        per_seed = defaultdict(list)
        for item in items:
            per_seed[int(item["seed"])].append(item)
        oof_results = []
        for seed, seed_items in sorted(per_seed.items()):
            seed_items = sorted(seed_items, key=lambda item: int(item["fold"]))
            targets, predictions, probabilities = [], [], []
            plant_groups, source_groups = [], []
            for item in seed_items:
                targets.extend(item["targets"])
                predictions.extend(item["predictions"])
                probabilities.append(np.asarray(item["probabilities"], dtype=np.float64))
                plant_groups.extend(item["validation_plant_groups"])
                source_groups.extend(item["validation_source_image_groups"])
            probabilities = np.concatenate(probabilities, axis=0)
            result = compute_metrics(targets, predictions, probabilities)
            result["seed"] = seed
            result["folds"] = len(seed_items)
            result["plant_bootstrap"] = grouped_bootstrap(targets, predictions, plant_groups)
            result["source_bootstrap"] = grouped_bootstrap(targets, predictions, source_groups)
            oof_results.append(result)

        summaries.append(
            {
                "task": task,
                "variant": variant,
                "input_mode": input_mode,
                "parameters": int(items[0]["parameters"]),
                "runs": len(items),
                "accuracy_mean": float(np.mean([item["accuracy"] for item in items])),
                "accuracy_std": float(np.std([item["accuracy"] for item in items], ddof=1))
                if len(items) > 1
                else 0.0,
                "balanced_accuracy_mean": float(np.mean([item["balanced_accuracy"] for item in items])),
                "balanced_accuracy_std": float(
                    np.std([item["balanced_accuracy"] for item in items], ddof=1)
                )
                if len(items) > 1
                else 0.0,
                "macro_f1_mean": float(np.mean([item["macro_f1"] for item in items])),
                "macro_f1_std": float(np.std([item["macro_f1"] for item in items], ddof=1))
                if len(items) > 1
                else 0.0,
                "auroc_ovr_mean": float(
                    np.mean(
                        [
                            item["auroc_ovr"]
                            for item in items
                            if item.get("auroc_ovr") is not None
                        ]
                    )
                ),
                "oof_by_seed": oof_results,
            }
        )
    return summaries


def summarize_baselines(path: Path) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))
    summaries = []
    for item in items:
        result = {
            key: value
            for key, value in item.items()
            if key not in {"folds", "predictions", "targets", "validation_plant_groups", "validation_source_image_groups"}
        }
        if {
            "targets",
            "predictions",
            "validation_plant_groups",
            "validation_source_image_groups",
        }.issubset(item):
            result["plant_bootstrap"] = grouped_bootstrap(
                item["targets"], item["predictions"], item["validation_plant_groups"]
            )
            result["source_bootstrap"] = grouped_bootstrap(
                item["targets"], item["predictions"], item["validation_source_image_groups"]
            )
        else:
            result["plant_bootstrap"] = None
            result["source_bootstrap"] = None
        summaries.append(result)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", default="experiments/results/dafn_treatment_cv.json")
    parser.add_argument("--baselines", default="experiments/results/treatment_baselines.json")
    parser.add_argument("--output", default="experiments/results/treatment_summary.json")
    args = parser.parse_args()

    summary = {}
    if Path(args.main).is_file():
        summary["dafn"] = summarize_main(Path(args.main))
    if Path(args.baselines).is_file():
        summary["baselines"] = summarize_baselines(Path(args.baselines))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
