#!/usr/bin/env python3
"""Export DAFN-T MRDS modality weights under clean and degraded conditions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.evaluate_dafn_features import build_windows  # noqa: E402
from experiments.train_features_cv import (  # noqa: E402
    CLIMATE_FIELDS,
    SequenceDataset,
    TREATMENT_MAP,
    assign_split_folds,
    select_device,
    standardize_climate,
)
from models.checkpoint_loader import DAFN_T_Checkpoint  # noqa: E402


def load_features(path: Path):
    data = np.load(path, allow_pickle=True)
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
    with Path("data/experiment_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest = {row["sample_uid"]: row for row in csv.DictReader(handle)}
    raw_climate = np.asarray(
        [
            [float(manifest[row["sample_uid"]][field] or 0.0) for field in CLIMATE_FIELDS]
            for row in rows
        ],
        dtype=np.float32,
    )
    return visual, rows, raw_climate


def checkpoint_path(checkpoint_dir: Path, fold: int, seed: int) -> Path:
    return checkpoint_dir / f"treatment_full_full_fold{fold}_seed{seed}.pt"


def run_condition(
    feature_path: Path,
    checkpoint_dir: Path,
    folds: list[int],
    seeds: list[int],
    batch_size: int,
    device: torch.device,
    split_mode: str,
):
    visual, rows, raw_climate = load_features(feature_path)
    assign_split_folds(rows, split_mode)
    runs = []
    for fold in folds:
        train_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) != fold]
        val_rows = [index for index, row in enumerate(rows) if int(row["split_fold"]) == fold]
        climate = standardize_climate(raw_climate, train_rows)
        val_windows = build_windows(rows, val_rows, visual, climate, 5, 2)
        loader = DataLoader(
            SequenceDataset(val_windows),
            batch_size=batch_size,
            shuffle=False,
        )
        for seed in seeds:
            model = DAFN_T_Checkpoint(
                window_size=5,
                fam_dim=128,
                gru_hidden=80,
                agronomic_dim=6,
                sensor_dim=6,
                num_classes=7,
                use_sensor=False,
                use_mrds=True,
                use_gru=True,
                use_vision=True,
                use_climate=True,
            ).to(device)
            path = checkpoint_path(checkpoint_dir, fold, seed)
            model.load_state_dict(torch.load(path, map_location=device))
            model.eval()
            gamma_visual = float(model.mrds_vis["gamma"].detach().cpu().item())
            gamma_climate = float(model.mrds_agro["gamma"].detach().cpu().item())

            weight_batches = []
            target_batches = []
            with torch.no_grad():
                for visual_batch, climate_batch, labels_batch in loader:
                    _, weight_list = model(
                        visual_batch.to(device),
                        climate_batch.to(device),
                    )
                    # weight_list is [T] tensors of shape [B, 2]: visual, climate.
                    stacked = torch.stack(weight_list, dim=1).detach().cpu().numpy()
                    weight_batches.append(stacked.mean(axis=1))
                    target_batches.append(labels_batch.numpy())
            weights = np.concatenate(weight_batches, axis=0)
            targets = np.concatenate(target_batches, axis=0)
            by_class = defaultdict(list)
            for class_index in range(7):
                mask = targets == class_index
                if mask.any():
                    by_class[str(class_index)] = {
                        "n": int(mask.sum()),
                        "visual_mean": float(weights[mask, 0].mean()),
                        "climate_mean": float(weights[mask, 1].mean()),
                    }
            runs.append(
                {
                    "fold": fold,
                    "seed": seed,
                    "n": int(len(weights)),
                    "visual_mean": float(weights[:, 0].mean()),
                    "visual_std": float(weights[:, 0].std()),
                    "climate_mean": float(weights[:, 1].mean()),
                    "climate_std": float(weights[:, 1].std()),
                    "gamma_visual": gamma_visual,
                    "gamma_climate": gamma_climate,
                    "by_class": by_class,
                }
            )
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--conditions",
        default="clean,noise,brightness,occlusion,combined",
    )
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--split-mode", choices=["camera", "time_block"], default="camera")
    args = parser.parse_args()

    device = select_device(args.device)
    conditions = [value.strip() for value in args.conditions.split(",") if value.strip()]
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    feature_dir = Path(args.features_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    output = {}

    for condition in conditions:
        feature_path = feature_dir / f"features_{condition}_masked.npz"
        print(f"Condition={condition} features={feature_path}", flush=True)
        runs = run_condition(
            feature_path,
            checkpoint_dir,
            folds,
            seeds,
            args.batch_size,
            device,
            args.split_mode,
        )
        visual_means = [item["visual_mean"] for item in runs]
        climate_means = [item["climate_mean"] for item in runs]
        gamma_visual_means = [item["gamma_visual"] for item in runs]
        gamma_climate_means = [item["gamma_climate"] for item in runs]
        output[condition] = {
            "runs": runs,
            "visual_mean": float(np.mean(visual_means)),
            "visual_std_across_runs": float(np.std(visual_means, ddof=1))
            if len(visual_means) > 1
            else 0.0,
            "climate_mean": float(np.mean(climate_means)),
            "climate_std_across_runs": float(np.std(climate_means, ddof=1))
            if len(climate_means) > 1
            else 0.0,
            "gamma_visual_mean": float(np.mean(gamma_visual_means)),
            "gamma_climate_mean": float(np.mean(gamma_climate_means)),
        }
        print(
            f"  visual={output[condition]['visual_mean']:.4f} "
            f"climate={output[condition]['climate_mean']:.4f}",
            flush=True,
        )

    if "clean" in output:
        clean_by_key = {
            (item["fold"], item["seed"]): item["visual_mean"] for item in output["clean"]["runs"]
        }
        for condition, summary in output.items():
            if condition == "clean":
                continue
            deltas = [
                clean_by_key[(item["fold"], item["seed"])] - item["visual_mean"]
                for item in summary["runs"]
                if (item["fold"], item["seed"]) in clean_by_key
            ]
            summary["visual_drop_from_clean"] = float(np.mean(deltas)) if deltas else None
            summary["fraction_runs_visual_drop"] = float(np.mean(np.asarray(deltas) > 0)) if deltas else None

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
