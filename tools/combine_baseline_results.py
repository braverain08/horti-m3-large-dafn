#!/usr/bin/env python3
"""Combine logistic-regression and fixed SVM/random-forest baseline results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "experiments/results/treatment_baselines_logistic.json",
            "experiments/results/treatment_fixed_baselines.json",
        ],
    )
    parser.add_argument(
        "--output",
        default="experiments/results/treatment_baselines.json",
    )
    args = parser.parse_args()

    combined = []
    for value in args.inputs:
        payload = json.loads(Path(value).read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise TypeError(f"{value} must contain a JSON list")
        combined.extend(payload)

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {destination} with {len(combined)} model/feature combinations")


if __name__ == "__main__":
    main()
