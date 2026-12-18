#!/usr/bin/env python3
"""Train camera-disjoint DAFN-T models from precomputed crop features."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.checkpoint_loader import DAFN_T_Checkpoint  # noqa: E402


CLIMATE_FIELDS = [
    "Air_Temperature",
    "Relative_Humidity",
    "Light_Intensity",
    "CO2",
    "Soil_Moisture",
    "Soil_Temperature",
]
TREATMENT_MAP = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 4, "6": 5, "CK": 6}


class SequenceDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        visual, climate, label = self.samples[index][:3]
        return (
            torch.from_numpy(np.asarray(visual, dtype=np.float32)),
            torch.from_numpy(np.asarray(climate, dtype=np.float32)),
            torch.tensor(label, dtype=torch.long),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(value: str | None) -> torch.device:
    if value:
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def standardize_climate(raw_climate, train_indices):
    values = np.nan_to_num(
        raw_climate[train_indices],
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (raw_climate - mean) / std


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


def evaluate(model, loader, device):
    model.eval()
    predictions, targets, probabilities = [], [], []
    with torch.no_grad():
        for visual, climate, labels in loader:
            logits, _ = model(visual.to(device), climate.to(device))
            probability = torch.softmax(logits, dim=1).cpu().numpy()
            predictions.extend(probability.argmax(axis=1).tolist())
            targets.extend(labels.numpy().tolist())
            probabilities.append(probability)
    probabilities = np.concatenate(probabilities, axis=0)
    num_classes = probabilities.shape[1]
    labels = list(range(num_classes))
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        matrix[target, prediction] += 1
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
    active = (support > 0) | (predicted > 0)
    result = {
        "accuracy": float(np.trace(matrix) / max(len(targets), 1)),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1[active].mean()),
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "confusion_matrix": matrix.tolist(),
    }
    if probabilities.shape[1] == 2:
        scores = probabilities[:, 1]
        positives = np.asarray(targets) == 1
        auroc = binary_auroc(scores, positives)
        if auroc is not None:
            result["auroc"] = auroc
    else:
        target_array = np.asarray(targets)
        per_class_auroc = [
            binary_auroc(probabilities[:, class_index], target_array == class_index)
            for class_index in range(num_classes)
        ]
        valid = [value for value in per_class_auroc if value is not None]
        result["auroc_ovr"] = float(np.mean(valid)) if valid else None
        result["auroc_per_class"] = per_class_auroc
    return result, predictions, targets, probabilities


def train_fold(
    rows,
    visual,
    raw_climate,
    fold,
    task,
    seed,
    epochs,
    batch_size,
    window,
    max_gap_days,
    device,
    variant="full",
    input_mode="full",
    checkpoint_dir=None,
    split_mode="camera",
):
    train_row_indices = [index for index, row in enumerate(rows) if int(row["split_fold"]) != fold]
    val_row_indices = [index for index, row in enumerate(rows) if int(row["split_fold"]) == fold]
    climate = standardize_climate(raw_climate, train_row_indices)
    def filtered_windows(allowed_rows):
        allowed = set(allowed_rows)
        grouped = defaultdict(list)
        for index, row in enumerate(rows):
            if index not in allowed:
                continue
            if task == "treatment":
                if row["label_treatment"] not in TREATMENT_MAP:
                    continue
                target = TREATMENT_MAP[row["label_treatment"]]
            else:
                label = row["label_3class"]
                if task == "binary_strict" and label == "Other":
                    continue
                target = (
                    (0 if label == "Healthy" else 1)
                    if task == "binary_strict"
                    else {"Healthy": 0, "Stress": 1, "Other": 2}[label]
                )
            grouped[(row["Source"], row["Number"])].append((row["Date"], index, target))
        output = []
        for items in grouped.values():
            items.sort(key=lambda item: item[0])
            dates = [datetime.strptime(item[0], "%Y%m%d").date() for item in items]
            for end in range(window - 1, len(items)):
                start = end - window + 1
                if any((dates[index + 1] - dates[index]).days > max_gap_days for index in range(start, end)):
                    continue
                window_items = items[start : end + 1]
                indices = [item[1] for item in window_items]
                output.append(
                    (
                        visual[indices],
                        climate[indices],
                        window_items[-1][2],
                        indices,
                        {
                            "plant": rows[indices[-1]]["Source"] + ":" + rows[indices[-1]]["Number"],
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
                        },
                    )
                )
        return output

    train_windows = filtered_windows(train_row_indices)
    val_windows = filtered_windows(val_row_indices)
    if not train_windows or not val_windows:
        raise RuntimeError(f"Fold {fold}/{task}: empty train or validation windows")

    labels = [sample[2] for sample in train_windows]
    class_values = np.unique(labels)
    num_classes = 7 if task == "treatment" else (2 if task == "binary_strict" else 3)
    class_weight = torch.ones(num_classes, dtype=torch.float32)
    counts = np.bincount(labels, minlength=num_classes)
    present = counts[counts > 0]
    for class_index in class_values:
        class_weight[int(class_index)] = len(labels) / (len(present) * counts[int(class_index)])

    set_seed(seed)
    model = DAFN_T_Checkpoint(
        window_size=window,
        fam_dim=128,
        gru_hidden=80,
        agronomic_dim=6,
        sensor_dim=6,
        num_classes=num_classes,
        use_sensor=False,
        use_mrds=variant != "no_mrds",
        use_gru=variant != "no_gru",
        use_vision=input_mode != "climate_only",
        use_climate=input_mode != "rgb_only",
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss(weight=class_weight.to(device))
    loader = DataLoader(
        SequenceDataset(train_windows),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=len(train_windows) % batch_size == 1,
    )
    val_loader = DataLoader(SequenceDataset(val_windows), batch_size=batch_size, shuffle=False)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = total = 0
        for visual_batch, climate_batch, labels_batch in loader:
            visual_batch = visual_batch.to(device)
            climate_batch = climate_batch.to(device)
            labels_batch = labels_batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(visual_batch, climate_batch)
            loss = criterion(logits, labels_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(1) == labels_batch).sum().item()
            total += labels_batch.numel()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  fold={fold} seed={seed} epoch={epoch}/{epochs} "
                f"loss={total_loss / len(loader):.4f} train_acc={correct / total:.4f}"
            )

    checkpoint_path = None
    if checkpoint_dir:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"{task}_{input_mode}_{variant}_fold{fold}_seed{seed}.pt"
        torch.save(model.state_dict(), checkpoint_path)

    result, predictions, targets, probabilities = evaluate(model, val_loader, device)
    result.update(
        {
            "fold": fold,
            "seed": seed,
            "task": task,
            "variant": variant,
            "input_mode": input_mode,
            "split_mode": split_mode,
            "train_windows": len(train_windows),
            "validation_windows": len(val_windows),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "checkpoint": str(checkpoint_path) if checkpoint_path else None,
            "validation_plant_groups": [sample[4]["plant"] for sample in val_windows],
            "validation_source_image_groups": [sample[4]["source_images"] for sample in val_windows],
        }
    )
    return result, predictions, targets, probabilities


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features_frozen.npz")
    parser.add_argument("--output", default="experiments/results/dafn_cv_frozen.json")
    parser.add_argument("--tasks", default="treatment")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--max-gap-days", type=int, default=2)
    parser.add_argument("--variant", choices=["full", "no_mrds", "no_gru"], default="full")
    parser.add_argument("--input-mode", choices=["full", "rgb_only", "climate_only"], default="full")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--split-mode", choices=["camera", "time_block"], default="camera")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"Device: {device}")
    data = np.load(args.features, allow_pickle=True)
    visual = data["visual"].astype(np.float32)
    rows = []
    for index in range(len(data["sample_uid"])):
        rows.append(
            {
                "sample_uid": str(data["sample_uid"][index]),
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
            }
        )

    # Climate values are read from the final manifest by sample UID.
    import csv

    with open("data/experiment_manifest.csv", newline="", encoding="utf-8-sig") as handle:
        manifest = {row["sample_uid"]: row for row in csv.DictReader(handle)}
    raw_climate = np.array(
        [
            [float(manifest[row["sample_uid"]][field] or 0.0) for field in CLIMATE_FIELDS]
            for row in rows
        ],
        dtype=np.float32,
    )
    assign_split_folds(rows, args.split_mode)

    tasks = [value.strip() for value in args.tasks.split(",") if value.strip()]
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    results = []
    for task in tasks:
        for fold in folds:
            for seed in seeds:
                print(f"Training task={task} fold={fold} seed={seed}")
                result, predictions, targets, probabilities = train_fold(
                    rows,
                    visual,
                    raw_climate,
                    fold,
                    task,
                    seed,
                    args.epochs,
                    args.batch_size,
                    args.window,
                    args.max_gap_days,
                    device,
                    args.variant,
                    args.input_mode,
                    args.checkpoint_dir,
                    args.split_mode,
                )
                result["predictions"] = predictions
                result["targets"] = targets
                result["probabilities"] = probabilities.tolist()
                results.append(result)
                print(
                    f"  accuracy={result['accuracy']:.4f} "
                    f"balanced_acc={result['balanced_accuracy']:.4f} "
                    f"macro_f1={result['macro_f1']:.4f}"
                )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
