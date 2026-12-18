#!/usr/bin/env python3
"""Prepare representative dates for manual paper-label mask annotation."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/experiment_manifest.csv")
    parser.add_argument("--output", default="tooling/tag_mask_sessions.json")
    parser.add_argument("--dates-per-plant", type=int, default=5)
    args = parser.parse_args()

    with open(args.manifest, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("crop_ok") == "1"]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["Number"]].append(row)

    plants = []
    for plant_id, items in sorted(grouped.items()):
        items.sort(key=lambda row: row["Date"])
        if len(items) <= args.dates_per_plant:
            selected = items
        else:
            indices = sorted(
                {
                    round(index * (len(items) - 1) / (args.dates_per_plant - 1))
                    for index in range(args.dates_per_plant)
                }
            )
            selected = [items[index] for index in indices]
        images = []
        for row in selected:
            path = row["crop_paths"].split(";")[0]
            images.append({"date": row["Date"], "path": path})
        plants.append(
            {
                "plant_id": plant_id,
                "camera_view": items[0]["camera_view"],
                "images": images,
                "masks_by_date": {image["date"]: [] for image in images},
                "reviewed_dates": {image["date"]: False for image in images},
            }
        )

    output = {
        "format_version": 1,
        "coordinate_system": "normalized_xywh_top_left",
        "plants": plants,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path} with {len(plants)} plants")


if __name__ == "__main__":
    main()
