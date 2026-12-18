#!/usr/bin/env python3
"""Smoke test crop loading, ResNet50 backpropagation, and DAFN-T forward/backward."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.checkpoint_loader import DAFN_T_Checkpoint


def select_rows(path: Path, count: int, fold: int) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row.get("crop_ok") == "1" and int(row.get("camera_fold", "-1")) == fold
        ]
    random.Random(42).shuffle(rows)
    return rows[:count]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/experiment_manifest.csv")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--samples", type=int, default=34)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Torch: {torch.__version__}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    rows = select_rows(Path(args.manifest), args.samples, args.fold)
    if len(rows) < args.batch_size:
        raise RuntimeError(f"Need at least {args.batch_size} rows, found {len(rows)}")

    tfm = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    images = []
    for row in rows[: args.batch_size]:
        path = Path(row["crop_paths"].split(";")[0])
        with Image.open(path) as image:
            images.append(tfm(image.convert("RGB")))
    batch = torch.stack(images).to(device)

    resnet = models.resnet50(weights=None)
    resnet.fc = nn.Linear(2048, 7)
    resnet.to(device)
    resnet.train()
    criterion = nn.CrossEntropyLoss()
    labels = torch.tensor([index % 7 for index in range(args.batch_size)], device=device)
    optimizer = torch.optim.SGD(resnet.parameters(), lr=1e-4)
    optimizer.zero_grad()
    logits = resnet(batch)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()
    print(f"ResNet50 batch: {tuple(batch.shape)}, loss={loss.item():.4f}")

    dafn = DAFN_T_Checkpoint(
        window_size=5,
        fam_dim=128,
        gru_hidden=80,
        agronomic_dim=6,
        sensor_dim=6,
        num_classes=7,
        use_sensor=False,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in dafn.parameters())
    feature_seq = torch.randn(4, 5, 2048, device=device)
    agronomic_seq = torch.randn(4, 5, 6, device=device)
    dafn_labels = torch.tensor([0, 1, 2, 0], device=device)
    dafn_optimizer = torch.optim.Adam(dafn.parameters(), lr=1e-4)
    dafn_optimizer.zero_grad()
    dafn_logits, weights = dafn(feature_seq, agronomic_seq)
    dafn_loss = criterion(dafn_logits, dafn_labels)
    dafn_loss.backward()
    dafn_optimizer.step()
    print(f"DAFN-T parameters: {parameter_count:,}")
    print(f"DAFN-T sequence logits: {tuple(dafn_logits.shape)}, weights per step: {tuple(weights[0].shape)}")
    print(f"DAFN-T loss: {dafn_loss.item():.4f}")

    if device.type == "cuda":
        torch.cuda.synchronize()
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
