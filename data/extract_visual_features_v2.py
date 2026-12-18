#!/usr/bin/env python3
"""Extract per-plant row features from reviewed crop sequences."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.paper_tag_masking import apply_mask_boxes  # noqa: E402


def apply_degradation(
    image: Image.Image,
    mode: str,
    seed_key: str,
    base_seed: int,
) -> Image.Image:
    if mode == "clean":
        return image

    image = image.convert("RGB")
    width, height = image.size
    rng = np.random.default_rng(
        (int(base_seed) * 1000003 + zlib.crc32(seed_key.encode("utf-8"))) & 0xFFFFFFFF
    )

    if mode in {"noise", "combined"}:
        array = np.asarray(image, dtype=np.float32)
        noise = rng.normal(0.0, 0.05 * 255.0, size=array.shape)
        image = Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8))

    if mode in {"brightness", "combined"}:
        image = ImageEnhance.Brightness(image).enhance(0.3)

    if mode in {"occlusion", "combined"}:
        box_width = max(1, round(width * 0.30))
        box_height = max(1, round(height * 0.50))
        x0 = int(rng.integers(0, max(1, width - box_width + 1)))
        y0 = int(rng.integers(0, max(1, height - box_height + 1)))
        draw = ImageDraw.Draw(image)
        draw.rectangle((x0, y0, min(width - 1, x0 + box_width - 1), min(height - 1, y0 + box_height - 1)), fill=(0, 0, 0))

    return image


class CropPathDataset(Dataset):
    def __init__(
        self,
        items,
        transform,
        masks=None,
        trim_border: float = 0.0,
        degradation: str = "clean",
        degradation_seed: int = 42,
    ):
        self.items = items
        self.transform = transform
        self.masks = masks or {}
        self.trim_border = trim_border
        self.degradation = degradation
        self.degradation_seed = degradation_seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        row_index, path, plant_id, date = self.items[index]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            masks = self.masks.get((plant_id, date), [])
            if masks:
                rgb = apply_mask_boxes(rgb, masks)
            rgb = apply_degradation(rgb, self.degradation, str(path), self.degradation_seed)
            if self.trim_border > 0:
                width, height = rgb.size
                inset_x = round(width * self.trim_border)
                inset_y = round(height * self.trim_border)
                rgb = rgb.crop((inset_x, inset_y, width - inset_x, height - inset_y))
            tensor = self.transform(rgb)
        return tensor, row_index


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("crop_ok") == "1"]
    return rows


def build_model(checkpoint: Path | None, device: torch.device, imagenet_weights: bool) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if imagenet_weights else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Identity()
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        cleaned = {
            key.removeprefix("module."): value
            for key, value in state.items()
            if not key.startswith("fc.") and key != "fc.weight" and key != "fc.bias"
        }
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        print(f"Checkpoint loaded. Missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    model.to(device)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/experiment_manifest.csv")
    parser.add_argument("--output", default="data/features_frozen.npz")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-rows", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-imagenet-weights", action="store_true")
    parser.add_argument("--tag-masks", default="tooling/tag_masks.json")
    parser.add_argument("--mask-scope", choices=["date", "plant_union"], default="plant_union")
    parser.add_argument("--trim-border", type=float, default=0.0)
    parser.add_argument(
        "--degradation",
        choices=["clean", "noise", "brightness", "occlusion", "combined"],
        default="clean",
    )
    parser.add_argument("--degradation-seed", type=int, default=42)
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    rows = load_rows(Path(args.manifest))
    if args.limit_rows:
        rows = rows[: args.limit_rows]
    if not rows:
        raise RuntimeError("No crop rows found")

    masks_by_key = {}
    mask_path = Path(args.tag_masks)
    if mask_path.is_file():
        mask_data = json.loads(mask_path.read_text(encoding="utf-8"))
        if args.mask_scope == "date":
            masks_by_key = {
                (plant["plant_id"], date): masks
                for plant in mask_data.get("plants", [])
                for date, masks in plant.get("masks_by_date", {}).items()
                if masks
            }

    items = []
    for row_index, row in enumerate(rows):
        for value in row["crop_paths"].split(";"):
            if value:
                path = Path(value)
                if not path.is_file():
                    raise FileNotFoundError(path)
                items.append((row_index, path, row["Number"], row["Date"]))

    if mask_path.is_file() and args.mask_scope == "plant_union":
        plant_masks = {}
        for plant in mask_data.get("plants", []):
            boxes = [
                box
                for date_masks in plant.get("masks_by_date", {}).values()
                for box in date_masks
            ]
            if boxes:
                plant_masks[plant["plant_id"]] = boxes
        dates_by_plant = {}
        for _, _, plant_id, date in items:
            dates_by_plant.setdefault(plant_id, set()).add(date)
        masks_by_key = {
            (plant_id, date): boxes
            for plant_id, boxes in plant_masks.items()
            for date in dates_by_plant.get(plant_id, set())
        }
    print(f"Loaded paper-label masks for {len(masks_by_key)} plant-date keys")
    print(f"Rows: {len(rows)}, crop frames: {len(items)}")

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = CropPathDataset(
        items,
        transform,
        masks=masks_by_key,
        trim_border=args.trim_border,
        degradation=args.degradation,
        degradation_seed=args.degradation_seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    model = build_model(
        Path(args.checkpoint) if args.checkpoint else None,
        device,
        imagenet_weights=not args.no_imagenet_weights,
    )
    sums = np.zeros((len(rows), 2048), dtype=np.float32)
    counts = np.zeros(len(rows), dtype=np.int32)

    with torch.inference_mode():
        for images, row_indices in tqdm(loader, desc="Extracting features"):
            images = images.to(device, non_blocking=True)
            features = model(images).float().cpu().numpy()
            indices = row_indices.numpy()
            for local_index, row_index in enumerate(indices):
                sums[row_index] += features[local_index]
                counts[row_index] += 1

    if np.any(counts == 0):
        raise RuntimeError(f"Rows without extracted features: {int(np.sum(counts == 0))}")
    visual = sums / counts[:, None]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        visual=visual.astype(np.float16),
        frame_count=counts,
        sample_uid=np.array([row["sample_uid"] for row in rows]),
        camera_fold=np.array([int(row["camera_fold"]) for row in rows], dtype=np.int8),
        season=np.array([row["Source"] for row in rows]),
        date=np.array([row["Date"] for row in rows]),
        plant_id=np.array([row["Number"] for row in rows]),
        camera_view=np.array([row["camera_view"] for row in rows]),
        label_treatment=np.array([row["label_treatment"] for row in rows]),
        label_3class=np.array([row["label_3class"] for row in rows]),
        label_binary_strict=np.array([row["label_binary_strict"] for row in rows]),
        label_binary_inclusive=np.array([row["label_binary_inclusive"] for row in rows]),
        source_image_ids=np.array([row["source_image_ids"] for row in rows]),
    )
    print(f"Wrote {output}: visual={visual.shape}, dtype={visual.dtype}")


if __name__ == "__main__":
    main()
