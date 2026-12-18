#!/usr/bin/env python3
"""Convert reviewed ROI boxes to slot-based canonical plant assignments."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


def normalize_label(value: str) -> str:
    return re.sub(r"\s+", "", value or "").upper()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roi-config", default="tooling/roi_configs.json")
    parser.add_argument("--dataset-csv", default="data/dataset_ready.csv")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config_path = Path(args.roi_config)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    with open(args.dataset_csv, newline="", encoding="utf-8-sig") as handle:
        valid_ids = {normalize_label(row["Number"]) for row in csv.DictReader(handle)}

    assigned: Counter[str] = Counter()
    unresolved = []
    for session in data["sessions"]:
        observed = {
            plant_id: normalize_label(session.get("observed_labels", {}).get(plant_id, ""))
            for plant_id in session["plant_ids"]
        }
        counts = Counter(value for value in observed.values() if value in valid_ids)
        canonical = {}
        for plant_id, value in observed.items():
            if value in valid_ids and counts[value] == 1 and assigned[value] == 0:
                canonical[plant_id] = value
                assigned[value] += 1
            else:
                canonical[plant_id] = ""
                unresolved.append(
                    {
                        "view_id": session["view_id"],
                        "slot_id": plant_id,
                        "state": session["plant_states"][plant_id],
                        "paper_label": session.get("observed_labels", {}).get(plant_id, ""),
                        "reason": (
                            "duplicate_in_view"
                            if counts.get(value, 0) > 1
                            else "already_assigned_elsewhere"
                            if assigned.get(value, 0)
                            else "invalid_or_blank"
                        ),
                    }
                )
        session["canonical_ids"] = canonical

    remaining = sorted(valid_ids - set(assigned))
    output_path = Path(args.output) if args.output else config_path
    backup_path = config_path.with_suffix(config_path.suffix + ".pre_canonical.bak")
    if not backup_path.exists():
        backup_path.write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Assigned canonical IDs: {len(assigned)}")
    print(f"Unresolved slots: {len(unresolved)}")
    print(f"Unassigned dataset IDs: {len(remaining)}")
    print("Unassigned IDs:", " ".join(remaining))
    print(f"Backup: {backup_path}")


if __name__ == "__main__":
    main()
