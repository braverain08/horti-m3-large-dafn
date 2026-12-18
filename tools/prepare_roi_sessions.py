#!/usr/bin/env python3
"""Build a ROI annotation session from the dataset manifest.

The fixed greenhouse cameras contain multiple plants in each image. This script
selects one representative image per camera view and attaches the plant IDs that
are present in that view. Initial boxes are a 4x3 grid and must be reviewed in
the ROI annotation tool.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path


DEFAULT_DATA_DIR = Path("dataset")


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def view_from_photo_path(photo_path: str) -> str | None:
    paths = [part.strip() for part in photo_path.split(";") if part.strip()]
    if not paths:
        return None
    return Path(paths[0]).parent.name


def normalized_photo_path(path: str) -> str:
    parts = Path(path.replace("\\", "/")).parts
    if "images" in parts:
        parts = parts[parts.index("images") :]
    return "/".join(parts)


def build_image_index(data_dir: Path) -> dict[tuple[str, str], Path]:
    index: dict[tuple[str, str], Path] = {}
    for year in ("2023", "2024", "2025"):
        year_dir = data_dir / year
        if not year_dir.is_dir():
            continue
        for root, _, files in os.walk(year_dir):
            for filename in files:
                if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    path = Path(root) / filename
                    key = (year, normalized_photo_path(str(path)))
                    if key in index:
                        raise RuntimeError(f"Duplicate image path {key}: {index[key]} / {path}")
                    index[key] = path
    return index


def initial_box(index: int, columns: int = 4, rows: int = 3) -> list[float]:
    col = index % columns
    row = index // columns
    x_margin = 0.015
    y_margin = 0.015
    gap = 0.008
    width = (1.0 - 2 * x_margin - (columns - 1) * gap) / columns
    height = (1.0 - 2 * y_margin - (rows - 1) * gap) / rows
    return [
        round(x_margin + col * (width + gap), 6),
        round(y_margin + row * (height + gap), 6),
        round(width, 6),
        round(height, 6),
    ]


def resolve_first_image(
    rows: list[dict[str, str]],
    image_index: dict[tuple[str, str], Path],
) -> Path | None:
    ordered = sorted(rows, key=lambda row: (row.get("Source", ""), row.get("Date", "")))
    for row in ordered:
        for photo_path in row.get("Photo Path", "").split(";"):
            key = (row.get("Source", ""), normalized_photo_path(photo_path.strip()))
            if key in image_index:
                return image_index[key]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/dataset_ready.csv")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", default="tooling/roi_sessions.json")
    args = parser.parse_args()

    with open(args.csv, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    rows_by_view: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        view = view_from_photo_path(row.get("Photo Path", ""))
        if view:
            rows_by_view[view].append(row)

    image_index = build_image_index(args.data_dir)
    sessions = []
    for view, view_rows in sorted(rows_by_view.items()):
        plant_ids = sorted({row["Number"] for row in view_rows}, key=natural_key)
        if len(plant_ids) != 12:
            raise ValueError(f"{view}: expected 12 plant IDs, found {len(plant_ids)}")

        image_path = resolve_first_image(view_rows, image_index)
        if image_path is None:
            raise FileNotFoundError(f"No representative image found for view {view}")

        sessions.append(
            {
                "view_id": view,
                "image_path": str(image_path),
                "plant_ids": plant_ids,
                "boxes": {
                    plant_id: initial_box(index)
                    for index, plant_id in enumerate(plant_ids)
                },
            }
        )

    output = {
        "format_version": 1,
        "dataset_dir": str(args.data_dir),
        "coordinate_system": "normalized_xywh",
        "sessions": sessions,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output_path} with {len(sessions)} camera views")
    for session in sessions:
        print(f"  {session['view_id']}: {session['image_path']}")


if __name__ == "__main__":
    main()
