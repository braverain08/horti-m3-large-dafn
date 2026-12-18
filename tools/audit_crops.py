#!/usr/bin/env python3
"""Audit generated plant crops and build per-camera contact sheets."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageStat


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def crop_paths(row: dict[str, str]) -> list[Path]:
    return [Path(value) for value in row.get("crop_paths", "").split(";") if value]


def make_contact_sheet(rows: list[dict[str, str]], output: Path, tile: int = 240) -> None:
    rows = sorted(rows, key=lambda row: row.get("Number", ""))[:12]
    sheet = Image.new("RGB", (tile * 4, (tile + 38) * 3), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for index, row in enumerate(rows):
        paths = crop_paths(row)
        if not paths:
            continue
        image = Image.open(paths[len(paths) // 2]).convert("RGB")
        image.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        x = (index % 4) * tile + (tile - image.width) // 2
        y = (index // 4) * (tile + 38) + (tile - image.height) // 2
        sheet.paste(image, (x, y))
        label = f"{row['Number']}  {row.get('Date', '')}"
        draw.text(((index % 4) * tile + 8, (index // 4) * (tile + 38) + tile + 6), label, fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/crop_rows.csv")
    parser.add_argument("--output-dir", default="data/crop_qc")
    parser.add_argument("--sample-n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [row for row in load_rows(Path(args.manifest)) if row.get("crop_ok") == "1"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_view: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_view[row["camera_view"]].append(row)

    contact_sheets = []
    for view, view_rows in sorted(by_view.items()):
        output = output_dir / f"{view.replace(',', '_')}.jpg"
        make_contact_sheet(view_rows, output)
        contact_sheets.append(output.name)

    rng = random.Random(args.seed)
    sample_rows = rng.sample(rows, min(args.sample_n, len(rows)))
    samples = []
    for row in sample_rows:
        paths = crop_paths(row)
        if not paths:
            continue
        path = rng.choice(paths)
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                stat = ImageStat.Stat(image)
                mean = sum(stat.mean) / 3
                std = sum(stat.stddev) / 3
                samples.append(
                    {
                        "sample_uid": row["sample_uid"],
                        "path": str(path),
                        "width": image.width,
                        "height": image.height,
                        "mean": round(mean, 3),
                        "std": round(std, 3),
                    }
                )
        except Exception as exc:
            samples.append({"sample_uid": row["sample_uid"], "path": str(path), "error": str(exc)})

    near_blank = [
        item for item in samples
        if "error" not in item and (item["std"] < 8 or item["mean"] < 12 or item["mean"] > 245)
    ]
    report = {
        "rows": len(rows),
        "views": {view: len(view_rows) for view, view_rows in sorted(by_view.items())},
        "contact_sheets": contact_sheets,
        "sampled_images": len(samples),
        "image_errors": sum("error" in item for item in samples),
        "near_blank_images": len(near_blank),
        "near_blank_examples": near_blank[:20],
    }
    (output_dir / "crop_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
