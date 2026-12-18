#!/usr/bin/env python3
"""Assign expected plant IDs to spatial 3x4 camera grids.

The release README describes each camera folder by the plants in its first row,
first and third columns. The JPEG contains a 3-row x 4-column plant block. This
script maps the expected plant IDs to the reviewed boxes by spatial position.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def normalize(value: str) -> str:
    return re.sub(r"\s+", "", value or "").upper()


def parse_plant_id(plant_id: str) -> tuple[str, int | None, int, int]:
    match = re.match(r"^(CK|[LR])?(\d+)$", normalize(plant_id))
    if not match:
        raise ValueError(f"Unsupported plant ID: {plant_id}")
    prefix = match.group(1) or ""
    digits = match.group(2)
    if prefix == "CK":
        if len(digits) == 2:
            return prefix, None, int(digits[0]), int(digits[1])
        return prefix, int(digits[0]), int(digits[1]), int(digits[2:])
    if len(digits) == 3:
        return prefix, int(digits[0]), int(digits[1]), int(digits[2])
    if len(digits) == 4:
        return prefix, int(digits[0]), int(digits[1]), int(digits[2:])
    raise ValueError(f"Unsupported numeric plant ID: {plant_id}")


def column_key(plant_id: str) -> tuple[str, int | None, int]:
    prefix, treatment, variety, _ = parse_plant_id(plant_id)
    return prefix, treatment, variety


def expected_grid(view_id: str, plant_ids: list[str]) -> list[list[str]]:
    anchors = view_id.split(",")
    by_number = {
        re.sub(r"^(CK|[LR])", "", normalize(plant_id)): plant_id
        for plant_id in plant_ids
    }
    if anchors[0] not in by_number or anchors[1] not in by_number:
        raise ValueError(f"{view_id}: anchors are not present in expected plant IDs")
    first = by_number[anchors[0]]
    third = by_number[anchors[1]]

    def complement(plant_id: str) -> tuple[str, int | None, int]:
        prefix, treatment, variety, _ = parse_plant_id(plant_id)
        return prefix, treatment, 2 if variety == 1 else 1

    keys = [column_key(first), complement(first), column_key(third), complement(third)]
    columns = []
    for key in keys:
        column = sorted(
            [plant_id for plant_id in plant_ids if column_key(plant_id) == key],
            key=lambda plant_id: parse_plant_id(plant_id)[3],
        )
        columns.append(column)
    if any(len(column) != 3 for column in columns):
        raise ValueError(f"{view_id}: expected four columns of three plants")
    return [[columns[column][row] for column in range(4)] for row in range(3)]


def spatial_grid(session: dict) -> list[list[str]]:
    plant_ids = session["plant_ids"]
    centers = {
        plant_id: (
            session["boxes"][plant_id][0] + session["boxes"][plant_id][2] / 2,
            session["boxes"][plant_id][1] + session["boxes"][plant_id][3] / 2,
        )
        for plant_id in plant_ids
    }
    by_x = sorted(plant_ids, key=lambda plant_id: (centers[plant_id][0], centers[plant_id][1]))
    by_y = sorted(plant_ids, key=lambda plant_id: (centers[plant_id][1], centers[plant_id][0]))
    column_by_id = {plant_id: index // 3 for index, plant_id in enumerate(by_x)}
    row_by_id = {plant_id: index // 4 for index, plant_id in enumerate(by_y)}
    grid = [[None for _ in range(4)] for _ in range(3)]
    for plant_id in plant_ids:
        row = row_by_id[plant_id]
        column = column_by_id[plant_id]
        if grid[row][column] is not None:
            raise ValueError(f"{session['view_id']}: duplicate spatial cell")
        grid[row][column] = plant_id
    if any(cell is None for row in grid for cell in row):
        raise ValueError(f"{session['view_id']}: incomplete spatial grid")
    return grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roi-config", default="tooling/roi_configs.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config_path = Path(args.roi_config)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    seen: Counter[str] = Counter()
    summary = {}
    for session in data["sessions"]:
        expected = expected_grid(session["view_id"], session["plant_ids"])
        spatial = spatial_grid(session)
        canonical = {}
        matches = comparisons = 0
        for row in range(3):
            for column in range(4):
                slot_id = spatial[row][column]
                canonical_id = expected[row][column]
                canonical[slot_id] = canonical_id
                seen[canonical_id] += 1
                observed = normalize(session.get("observed_labels", {}).get(slot_id, ""))
                if observed:
                    comparisons += 1
                    matches += observed == canonical_id
        session["canonical_ids"] = canonical
        summary[session["view_id"]] = {
            "paper_matches": matches,
            "paper_comparisons": comparisons,
            "expected_grid": expected,
        }

    duplicates = {plant_id: count for plant_id, count in seen.items() if count != 1}
    if duplicates:
        raise ValueError(f"Canonical IDs are not unique: {duplicates}")
    if len(seen) != 108:
        raise ValueError(f"Expected 108 canonical IDs, found {len(seen)}")

    output_path = Path(args.output) if args.output else config_path
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Assigned {len(seen)} unique canonical IDs")


if __name__ == "__main__":
    main()
