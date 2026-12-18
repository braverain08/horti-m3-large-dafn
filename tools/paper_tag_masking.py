#!/usr/bin/env python3
"""Detect and neutralize white paper labels in plant crops."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def mask_paper_tags(image: Image.Image, pad_ratio: float = 0.015) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    from scipy import ndimage

    rgb = image.convert("RGB")
    width, height = rgb.size
    hsv = np.asarray(rgb.convert("HSV"))
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    candidate = (saturation < 48) & (value > 160)
    candidate = ndimage.binary_closing(candidate, iterations=1)
    labeled, count = ndimage.label(candidate)
    boxes: list[tuple[int, int, int, int]] = []
    image_area = width * height
    for component in range(1, count + 1):
        ys, xs = np.where(labeled == component)
        area = len(xs)
        if area < image_area * 0.001 or area > image_area * 0.06:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        box_width = x1 - x0 + 1
        box_height = y1 - y0 + 1
        aspect = max(box_width / max(box_height, 1), box_height / max(box_width, 1))
        fill = area / max(box_width * box_height, 1)
        if box_width < width * 0.04 or box_height < height * 0.025:
            continue
        if box_width > width * 0.42 or box_height > height * 0.35:
            continue
        if aspect < 0.7 or aspect > 7.0 or fill < 0.18:
            continue
        boxes.append((x0, y0, x1, y1))

    output = rgb.copy()
    draw = ImageDraw.Draw(output)
    pad_x = max(2, round(width * pad_ratio))
    pad_y = max(2, round(height * pad_ratio))
    background = tuple(int(value) for value in np.median(np.asarray(rgb).reshape(-1, 3), axis=0))
    for x0, y0, x1, y1 in boxes:
        draw.rectangle(
            (
                max(0, x0 - pad_x),
                max(0, y0 - pad_y),
                min(width - 1, x1 + pad_x),
                min(height - 1, y1 + pad_y),
            ),
            fill=background,
        )
    return output, boxes


def apply_mask_boxes(image: Image.Image, boxes: list[list[float]], pad_ratio: float = 0.01) -> Image.Image:
    rgb = image.convert("RGB")
    if not boxes:
        return rgb
    width, height = rgb.size
    output = rgb.copy()
    draw = ImageDraw.Draw(output)
    background = tuple(int(value) for value in np.median(np.asarray(rgb).reshape(-1, 3), axis=0))
    pad_x = width * pad_ratio
    pad_y = height * pad_ratio
    for box in boxes:
        x, y, box_width, box_height = [float(value) for value in box]
        draw.rectangle(
            (
                max(0, round(x * width - pad_x)),
                max(0, round(y * height - pad_y)),
                min(width - 1, round((x + box_width) * width + pad_x)),
                min(height - 1, round((y + box_height) * height + pad_y)),
            ),
            fill=background,
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Image.open(args.input) as image:
        masked, boxes = mask_paper_tags(image)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    masked.save(args.output, quality=95)
    print(f"Detected {len(boxes)} paper-label regions: {boxes}")


if __name__ == "__main__":
    main()
