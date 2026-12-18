#!/usr/bin/env python3
"""Measure parameters, FLOPs, latency, and memory for the final DAFN-T model."""

from __future__ import annotations

import argparse
import io
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import torchvision.models as models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.checkpoint_loader import DAFN_T_Checkpoint  # noqa: E402


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latency_ms(callable_fn, device: torch.device, warmup: int, repeats: int) -> dict:
    for _ in range(warmup):
        callable_fn()
        synchronize(device)
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        callable_fn()
        synchronize(device)
        values.append((time.perf_counter() - start) * 1000.0)
    values.sort()
    return {
        "median_ms": float(statistics.median(values)),
        "p95_ms": float(values[min(len(values) - 1, int(len(values) * 0.95))]),
        "mean_ms": float(statistics.mean(values)),
        "repeats": repeats,
    }


def count_flops(model, inputs) -> int | None:
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with FlopCounterMode(display=False) as counter:
            model(*inputs)
        return int(counter.get_total_flops())
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/results/complexity.json")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=300)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    fusion = DAFN_T_Checkpoint(
        window_size=5,
        fam_dim=128,
        gru_hidden=80,
        agronomic_dim=6,
        sensor_dim=6,
        num_classes=7,
        use_sensor=False,
    ).to(device)
    fusion.eval()

    backbone = models.resnet50(weights=None)
    backbone.fc = torch.nn.Identity()
    backbone = backbone.to(device)
    backbone.eval()

    results = {
        "environment": {
            "device": device.type,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "cpu_threads": torch.get_num_threads(),
        },
        "parameters": {
            "dafn_t_fusion_head": sum(parameter.numel() for parameter in fusion.parameters()),
            "resnet50_backbone": sum(parameter.numel() for parameter in backbone.parameters()),
            "total": sum(parameter.numel() for parameter in fusion.parameters())
            + sum(parameter.numel() for parameter in backbone.parameters()),
        },
    }

    buffer = io.BytesIO()
    torch.save(fusion.state_dict(), buffer)
    results["fusion_state_dict_bytes"] = len(buffer.getvalue())

    for batch_size in (1, 32):
        visual = torch.randn(batch_size, 5, 2048, device=device)
        climate = torch.randn(batch_size, 5, 6, device=device)
        with torch.inference_mode():
            fusion_latency = latency_ms(
                lambda: fusion(visual, climate),
                device,
                args.warmup,
                args.repeats,
            )
        results[f"fusion_batch_{batch_size}"] = fusion_latency
        if batch_size == 1:
            results["fusion_flops_batch_1"] = count_flops(fusion, (visual, climate))

        cpu_device = torch.device("cpu")
        cpu_fusion = DAFN_T_Checkpoint(
            window_size=5,
            fam_dim=128,
            gru_hidden=80,
            agronomic_dim=6,
            sensor_dim=6,
            num_classes=7,
            use_sensor=False,
        ).eval()
        cpu_visual = visual.detach().cpu()
        cpu_climate = climate.detach().cpu()
        with torch.inference_mode():
            results[f"fusion_cpu_batch_{batch_size}"] = latency_ms(
                lambda: cpu_fusion(cpu_visual, cpu_climate),
                cpu_device,
                args.warmup,
                args.repeats,
            )

        images = torch.randn(batch_size, 3, 224, 224, device=device)
        window_images = torch.randn(batch_size * 5, 3, 224, 224, device=device)
        with torch.inference_mode():
            backbone_latency = latency_ms(
                lambda: backbone(images),
                device,
                max(10, args.warmup // 2),
                max(50, args.repeats // 2),
            )

            def full_pipeline():
                visual_features = backbone(window_images).reshape(batch_size, 5, 2048)
                return fusion(visual_features, climate)

            full_latency = latency_ms(
                full_pipeline,
                device,
                max(10, args.warmup // 2),
                max(50, args.repeats // 2),
            )
        results[f"resnet50_batch_{batch_size}"] = backbone_latency
        results[f"full_pipeline_batch_{batch_size}"] = full_latency
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode():
                full_pipeline()
            results[f"full_pipeline_peak_cuda_mb_batch_{batch_size}"] = float(
                torch.cuda.max_memory_allocated(device) / 1024**2
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
