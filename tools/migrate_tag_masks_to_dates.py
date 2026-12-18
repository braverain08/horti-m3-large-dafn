#!/usr/bin/env python3
"""Migrate plant-level paper-label masks to date-specific masks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", default="tooling/tag_mask_sessions.json")
    parser.add_argument("--masks", default="tooling/tag_masks.json")
    args = parser.parse_args()

    sessions = json.loads(Path(args.sessions).read_text(encoding="utf-8"))
    mask_path = Path(args.masks)
    data = json.loads(mask_path.read_text(encoding="utf-8")) if mask_path.exists() else sessions
    session_by_plant = {plant["plant_id"]: plant for plant in sessions["plants"]}
    for plant in data.get("plants", []):
        if "masks_by_date" in plant and "reviewed_dates" in plant:
            continue
        dates = [image["date"] for image in session_by_plant[plant["plant_id"]]["images"]]
        masks_by_date = {date: [] for date in dates}
        reviewed_dates = {date: False for date in dates}
        legacy_masks = plant.get("masks", [])
        if legacy_masks:
            masks_by_date[dates[0]] = legacy_masks
            reviewed_dates[dates[0]] = True
        elif plant.get("reviewed"):
            for date in dates:
                reviewed_dates[date] = True
        plant["masks_by_date"] = masks_by_date
        plant["reviewed_dates"] = reviewed_dates
        plant.pop("masks", None)
        plant.pop("reviewed", None)
    mask_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Migrated {len(data.get('plants', []))} plants to date-specific masks")


if __name__ == "__main__":
    main()
