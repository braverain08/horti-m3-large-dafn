#!/usr/bin/env python3
"""Evaluate saved DAFN-T checkpoints on clean or degraded feature files."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.train_features_cv import (
    CLIMATE_FIELDS,
    TREATMENT_MAP,
    SequenceDataset,
    assign_split_folds,
    evaluate,
    select_device,
    standardize_climate,
)
from models.checkpoint_loader import DAFN_T_Checkpoint


def build_windows(rows, allowed_rows, visual, climate, window: int, max_gap_days: int):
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
                (
                    visual[indices],
                    climate[indices],
                    window_items[-1][2],
                    indices,
                    {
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
                    },
                )
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", default="treatment")
    parser.add_argument("--variant", choices=["full", "no_mrds", "no_gru"], default="full")
    parser.add_argument("--input-mode", choices=["full", "rgb_only", "climate_only"], default="full")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--max-gap-days", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--split-mode", choices=["camera", "time_block"], default="camera")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = select_device(args.device)
    data = np.load(args.features, allow_pickle=True)
    visual = data["visual"].astype(np.float32)
    rows = [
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
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    results = []
    for fold in folds:
        train_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) != fold]
        val_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) == fold]
        climate = standardize_climate(raw_climate, train_rows)
        val_windows = build_windows(
            rows,
            val_rows,
            visual,
            climate,
            args.window,
            args.max_gap_days,
        )
        val_loader = DataLoader(SequenceDataset(val_windows), batch_size=args.batch_size, shuffle=False)
        for seed in seeds:
            checkpoint = (
                Path(args.checkpoint_dir)
                / f"{args.task}_{args.input_mode}_{args.variant}_fold{fold}_seed{seed}.pt"
            )
            model = DAFN_T_Checkpoint(
                window_size=args.window,
                fam_dim=128,
                gru_hidden=80,
                agronomic_dim=6,
                sensor_dim=6,
                num_classes=7,
                use_sensor=False,
                use_mrds=args.variant != "no_mrds",
                use_gru=args.variant != "no_gru",
                use_vision=args.input_mode != "climate_only",
                use_climate=args.input_mode != "rgb_only",
            ).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            model.eval()
            result, predictions, targets, probabilities = evaluate(model, val_loader, device)
            result.update(
                {
                    "fold": fold,
                    "seed": seed,
                    "task": args.task,
                    "variant": args.variant,
                    "input_mode": args.input_mode,
                    "split_mode": args.split_mode,
                    "features_file": args.features,
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "validation_windows": len(val_windows),
                    "validation_plant_groups": [sample[4]["plant"] for sample in val_windows],
                    "validation_source_image_groups": [
                        sample[4]["source_images"] for sample in val_windows
                    ],
                    "predictions": predictions,
                    "targets": targets,
                    "probabilities": probabilities.tolist(),
                }
            )
            results.append(result)
            print(
                f"fold={fold} seed={seed} accuracy={result['accuracy']:.4f} "
                f"balanced_acc={result['balanced_accuracy']:.4f} "
                f"macro_f1={result['macro_f1']:.4f}"
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
