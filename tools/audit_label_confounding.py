#!/usr/bin/env python3
"""Quantify label confounding with season, date, and treatment."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def majority(values: list[str]) -> tuple[str, float]:
    counts = Counter(values)
    label, count = counts.most_common(1)[0]
    return label, count / len(values)


def score_rule(rows, key_fields: tuple[str, ...], label_field: str) -> dict:
    grouped_labels = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        grouped_labels[key].append(row[label_field])
    rules = {key: majority(values)[0] for key, values in grouped_labels.items()}
    correct = sum(row[label_field] == rules[tuple(row[field] for field in key_fields)] for row in rows)
    return {
        "key_fields": list(key_fields),
        "groups": len(rules),
        "accuracy": correct / len(rows),
        "correct": correct,
        "rows": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/crop_rows.csv")
    parser.add_argument("--output", default="data/label_confounding_audit.json")
    args = parser.parse_args()

    with Path(args.input).open(newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("crop_ok") == "1"]

    overview = {
        "rows": len(rows),
        "by_year": {},
        "binary_strict_rows": len([row for row in rows if row["label_3class"] != "Other"]),
        "rules": {},
    }
    for year in sorted({row["Source"] for row in rows}):
        year_rows = [row for row in rows if row["Source"] == year]
        overview["by_year"][year] = {
            "rows": len(year_rows),
            "labels_3class": dict(Counter(row["label_3class"] for row in year_rows)),
            "treatments": {
                treatment: dict(Counter(row["label_3class"] for row in year_rows if row["label_treatment"] == treatment))
                for treatment in sorted({row["label_treatment"] for row in year_rows})
            },
            "dates": len({row["Date"] for row in year_rows}),
        }

    overview["rules"]["three_class"] = {
        "year": score_rule(rows, ("Source",), "label_3class"),
        "date": score_rule(rows, ("Date",), "label_3class"),
        "year_treatment": score_rule(rows, ("Source", "label_treatment"), "label_3class"),
        "year_treatment_date": score_rule(
            rows, ("Source", "label_treatment", "Date"), "label_3class"
        ),
    }
    strict = [row for row in rows if row["label_3class"] != "Other"]
    overview["rules"]["binary_strict"] = {
        "year": score_rule(strict, ("Source",), "label_3class"),
        "date": score_rule(strict, ("Date",), "label_3class"),
        "year_treatment": score_rule(
            strict, ("Source", "label_treatment"), "label_3class"
        ),
        "year_treatment_date": score_rule(
            strict, ("Source", "label_treatment", "Date"), "label_3class"
        ),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(overview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(overview, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
