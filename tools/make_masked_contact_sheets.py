#!/usr/bin/env python3
"""Create side-by-side contact sheets for the per-plant union masks used in training."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.paper_tag_masking import apply_mask_boxes  # noqa: E402


def main() -> None:
    data = json.loads(Path("tooling/tag_masks.json").read_text(encoding="utf-8"))
    by_view = defaultdict(list)
    for plant in sorted(data["plants"], key=lambda item: (item["camera_view"], item["plant_id"])):
        by_view[plant["camera_view"]].append(plant)

    output_dir = Path("data/crop_qc/masked")
    output_dir.mkdir(parents=True, exist_ok=True)
    tile = 220
    font = ImageFont.load_default(size=15)
    for view, plants in sorted(by_view.items()):
        selected = plants[:12]
        sheet = Image.new("RGB", (tile * 4, (tile + 34) * 3), "white")
        draw = ImageDraw.Draw(sheet)
        for index, plant in enumerate(selected):
            image_entry = plant["images"][0]
            date = image_entry["date"]
            path = Path(image_entry["path"])
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                boxes = [
                    box
                    for date_masks in plant.get("masks_by_date", {}).values()
                    for box in date_masks
                ]
                masked = apply_mask_boxes(rgb, boxes)
            rgb.thumbnail((tile, tile), Image.Resampling.LANCZOS)
            masked.thumbnail((tile, tile), Image.Resampling.LANCZOS)
            x = (index % 4) * tile
            y = (index // 4) * (tile + 34)
            sheet.paste(rgb, (x, y))
            # A small lower-left inset shows the masked result.
            inset_size = tile // 3
            inset = masked.copy()
            inset.thumbnail((inset_size, inset_size), Image.Resampling.LANCZOS)
            sheet.paste(inset, (x + tile - inset.width - 3, y + tile - inset.height - 3))
            draw.rectangle(
                (
                    x + tile - inset.width - 3,
                    y + tile - inset.height - 3,
                    x + tile - 2,
                    y + tile - 2,
                ),
                outline="white",
                width=2,
            )
            label = f"{plant['plant_id']}  {date}  union={len(boxes)}"
            draw.text((x + 5, y + tile + 5), label, fill="black", font=font)
        sheet.save(output_dir / f"{view.replace(',', '_')}.jpg", quality=93)

    html = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Paper-label Mask QC</title>
<style>
body{margin:0;padding:24px;background:#f4f6f3;color:#17211b;font:15px/1.5 -apple-system,sans-serif}
h1{font-size:24px;margin:0 0 18px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}
figure{margin:0;padding:12px;border:1px solid #ccd5cf;border-radius:6px;background:#fff}
img{display:block;width:100%;height:auto}figcaption{margin-top:8px;font-weight:700}
</style></head><body><h1>Training Mask QC - Per-Plant Union</h1><div class="grid">
"""
    for path in sorted(output_dir.glob("*.jpg")):
        view = path.stem.replace("_", ",")
        html += f'<figure><img src="{path.name}"><figcaption>{view}</figcaption></figure>\n'
    html += "</div></body></html>\n"
    (output_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote masked contact sheets to {output_dir}")


if __name__ == "__main__":
    main()
