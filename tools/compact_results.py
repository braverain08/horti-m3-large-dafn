#!/usr/bin/env python3
"""Create compact, publication-supporting result files without row-level arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


HEAVY_KEYS = {
    "predictions",
    "targets",
    "probabilities",
    "validation_plant_groups",
    "validation_source_image_groups",
}

OUTPUTS = {
    "dafn_treatment_full_cv.json": "dafn_treatment_full_cv.json",
    "dafn_ablation_no_mrds.json": "dafn_ablation_no_mrds.json",
    "dafn_ablation_no_gru.json": "dafn_ablation_no_gru.json",
    "dafn_ablation_rgb_only.json": "dafn_ablation_rgb_only.json",
    "dafn_ablation_climate_only.json": "dafn_ablation_climate_only.json",
    "dafn_treatment_timeblock_cv_3seed.json": "dafn_treatment_timeblock_cv_3seed.json",
    "eval_clean.json": "eval_clean_masked.json",
    "eval_clean_unmasked.json": "eval_clean_unmasked.json",
    "eval_noise.json": "eval_noise_masked.json",
    "eval_brightness.json": "eval_brightness_masked.json",
    "eval_occlusion.json": "eval_occlusion_masked.json",
    "eval_combined.json": "eval_combined_masked.json",
    "treatment_baselines.json": "treatment_baselines.json",
    "time_shortcut_check.json": "time_shortcut_check.json",
    "treatment_summary.json": "treatment_summary.json",
    "mrds_weight_analysis.json": "mrds_weight_analysis.json",
    "shortcut_position_audit.json": "shortcut_position_audit.json",
    "complexity.json": "complexity.json",
}


def strip_heavy(value):
    if isinstance(value, dict):
        return {
            key: strip_heavy(item)
            for key, item in value.items()
            if key not in HEAVY_KEYS
        }
    if isinstance(value, list):
        return [strip_heavy(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="experiments/results")
    parser.add_argument("--output", default="experiments/results")
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    for source_name, output_name in OUTPUTS.items():
        payload = json.loads((source / source_name).read_text(encoding="utf-8"))
        compact = strip_heavy(payload)
        (output / output_name).write_text(
            json.dumps(compact, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"{source_name} -> {output_name}")


if __name__ == "__main__":
    main()
