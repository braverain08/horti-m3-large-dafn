#!/usr/bin/env python3
"""Build and audit camera-disjoint experiment folds for plant crops."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


CAMERA_FOLDS = {
    "114,217": 0,
    "214,311": 0,
    "517,617": 1,
    "511,611": 1,
    "14,414": 2,
    "111,211": 2,
    "2110,314": 3,
    "11,411": 3,
    "514,614": 4,
}


def split_source_ids(value: str) -> set[str]:
    return {item.strip() for item in value.split(";") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/crop_rows.csv")
    parser.add_argument("--output", default="data/experiment_manifest.csv")
    parser.add_argument("--audit", default="data/experiment_manifest.audit.json")
    parser.add_argument("--require-crops", action="store_true")
    args = parser.parse_args()

    with open(args.input, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if args.require_crops:
        rows = [row for row in rows if row.get("crop_ok") == "1"]

    seen_uids: set[str] = set()
    fold_sources: dict[int, set[str]] = defaultdict(set)
    fold_cameras: dict[int, set[str]] = defaultdict(set)
    output_rows: list[dict[str, str]] = []

    for row in rows:
        uid = row.get("sample_uid", "")
        if not uid:
            raise ValueError("Missing sample_uid")
        if uid in seen_uids:
            raise ValueError(f"Duplicate sample_uid: {uid}")
        seen_uids.add(uid)
        camera = row.get("camera_view", "")
        if camera not in CAMERA_FOLDS:
            raise ValueError(f"Camera view has no fold assignment: {camera!r}")
        fold = CAMERA_FOLDS[camera]
        sources = split_source_ids(row.get("source_image_ids", ""))
        fold_sources[fold].update(sources)
        fold_cameras[fold].add(camera)

        enriched = dict(row)
        enriched["camera_fold"] = str(fold)
        enriched["label_binary_strict"] = {
            "Healthy": "0",
            "Stress": "1",
            "Other": "",
        }.get(row.get("label_3class", ""), "")
        enriched["label_binary_inclusive"] = {
            "Healthy": "0",
            "Stress": "1",
            "Other": "1",
        }.get(row.get("label_3class", ""), "")
        output_rows.append(enriched)

    overlaps = {}
    for left in sorted(fold_sources):
        for right in sorted(fold_sources):
            if left >= right:
                continue
            overlap = fold_sources[left] & fold_sources[right]
            if overlap:
                overlaps[f"{left}-{right}"] = len(overlap)
    if overlaps:
        raise ValueError(f"Source-image overlap found across camera folds: {overlaps}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(output_rows[0].keys()) if output_rows else []
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    summary = {
        "rows": len(output_rows),
        "unique_sample_uids": len(seen_uids),
        "source_image_overlap": overlaps,
        "folds": {},
    }
    for fold in sorted(fold_cameras):
        fold_rows = [row for row in output_rows if int(row["camera_fold"]) == fold]
        summary["folds"][str(fold)] = {
            "rows": len(fold_rows),
            "cameras": sorted(fold_cameras[fold]),
            "source_images": len(fold_sources[fold]),
            "years": dict(sorted(Counter(row["Source"] for row in fold_rows).items())),
            "labels_3class": dict(sorted(Counter(row["label_3class"] for row in fold_rows).items())),
            "plants": len({(row["Source"], row["Number"]) for row in fold_rows}),
        }

    audit_path = Path(args.audit)
    audit_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
