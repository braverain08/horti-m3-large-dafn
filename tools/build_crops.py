#!/usr/bin/env python3
"""Create per-plant crops from whole-camera images and an ROI configuration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image


def normalized_photo_path(path: str) -> str:
    parts = Path(path.replace("\\", "/")).parts
    if "images" in parts:
        parts = parts[parts.index("images") :]
    return "/".join(parts)


def build_image_index(data_dir: Path) -> dict[tuple[str, str], Path]:
    index: dict[tuple[str, str], Path] = {}
    for year in ("2023", "2024", "2025"):
        year_dir = data_dir / year
        if not year_dir.is_dir():
            continue
        for root, _, files in os.walk(year_dir):
            for filename in files:
                if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    path = Path(root) / filename
                    key = (year, normalized_photo_path(str(path)))
                    if key in index:
                        raise RuntimeError(f"Duplicate image path {key}: {index[key]} / {path}")
                    index[key] = path
    return index


def view_from_photo_path(photo_path: str) -> str | None:
    paths = [part.strip() for part in photo_path.split(";") if part.strip()]
    if not paths:
        return None
    return Path(paths[0]).parent.name


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def sample_uid(row: dict[str, str]) -> str:
    raw = "|".join(
        [
            row.get("Source", ""),
            row.get("Date", ""),
            row.get("Number", ""),
        ]
    )
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    return f"{row.get('Source', 'unknown')}-{row.get('Date', 'unknown')}-{safe_name(row.get('Number', 'unknown'))}-{digest}"


def crop_one(
    source_path: Path,
    output_path: Path,
    box: list[float],
    size: int,
) -> tuple[bool, str]:
    if output_path.exists():
        return True, ""
    try:
        with Image.open(source_path) as image:
            image = image.convert("RGB")
            width, height = image.size
            x, y, box_width, box_height = box
            left = max(0, min(width - 1, round(x * width)))
            top = max(0, min(height - 1, round(y * height)))
            right = max(left + 2, min(width, round((x + box_width) * width)))
            bottom = max(top + 2, min(height, round((y + box_height) * height)))
            crop = image.crop((left, top, right, bottom))
            crop.thumbnail((size, size), Image.Resampling.LANCZOS)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            crop.save(output_path, quality=92, subsampling=1)
        return True, ""
    except Exception as exc:
        return False, str(exc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/dataset_ready.csv")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--roi-config", default="tooling/roi_configs.json")
    parser.add_argument("--output-csv", default="data/crop_rows.csv")
    parser.add_argument("--crop-dir", default="data/crops")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--skip-write",
        action="store_true",
        help="Build and audit the crop manifest without writing crop images.",
    )
    args = parser.parse_args()

    with open(args.csv, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit:
        rows = rows[: args.limit]

    with open(args.roi_config, encoding="utf-8") as handle:
        roi_data = json.load(handle)
    roi_by_view: dict[str, dict[str, tuple[list[float], str, str]]] = {}
    canonical_owners: dict[str, str] = {}
    for session in roi_data["sessions"]:
        view_map = {}
        for slot_id, box in session["boxes"].items():
            canonical_id = session.get("canonical_ids", {}).get(slot_id, "")
            if not canonical_id:
                raise RuntimeError(f"Missing canonical ID for {session['view_id']}/{slot_id}")
            if canonical_id in canonical_owners:
                raise RuntimeError(
                    f"Canonical ID {canonical_id} appears in both "
                    f"{canonical_owners[canonical_id]} and {session['view_id']}/{slot_id}"
                )
            canonical_owners[canonical_id] = f"{session['view_id']}/{slot_id}"
            view_map[canonical_id] = (
                [float(value) for value in box],
                session.get("plant_states", {}).get(slot_id, "unreviewed"),
                slot_id,
            )
        roi_by_view[session["view_id"]] = view_map
    if any(not session.get("plant_states") for session in roi_data["sessions"]):
        raise RuntimeError("ROI file has unreviewed plant states; save it from the ROI annotator first")
    unreviewed = [
        f"{session['view_id']}/{plant_id}"
        for session in roi_data["sessions"]
        for plant_id, state in session["plant_states"].items()
        if state == "unreviewed"
    ]
    if unreviewed:
        preview = ", ".join(unreviewed[:8])
        raise RuntimeError(f"{len(unreviewed)} plant states are still unreviewed: {preview}")

    image_index = build_image_index(Path(args.data_dir))
    crop_root = Path(args.crop_dir)
    output_rows: list[dict[str, str]] = []
    jobs: list[tuple[Path, Path, list[float], str, str]] = []
    seen_uids: set[str] = set()
    skipped: list[dict[str, str]] = []

    for row in rows:
        uid = sample_uid(row)
        if uid in seen_uids:
            raise ValueError(f"Duplicate sample UID: {uid}")
        seen_uids.add(uid)

        view = view_from_photo_path(row.get("Photo Path", ""))
        plant_id = row.get("Number", "")
        roi_entry = roi_by_view.get(view or "", {}).get(plant_id)
        box = roi_entry[0] if roi_entry else None
        roi_state = roi_entry[1] if roi_entry else "missing"
        slot_id = roi_entry[2] if roi_entry else ""
        crop_paths: list[str] = []
        source_ids: list[str] = []

        if view is None or box is None:
            skipped.append({"sample_uid": uid, "reason": "missing_view_or_roi"})
        elif roi_state != "present":
            skipped.append({"sample_uid": uid, "reason": f"plant_state:{roi_state}"})
        else:
            for frame_index, photo_path in enumerate(
                [part.strip() for part in row.get("Photo Path", "").split(";") if part.strip()]
            ):
                key = (row.get("Source", ""), normalized_photo_path(photo_path))
                source_path = image_index.get(key)
                if source_path is None:
                    skipped.append({"sample_uid": uid, "reason": f"missing_source:{photo_path}"})
                    continue
                output_path = (
                    crop_root
                    / safe_name(row.get("Source", "unknown"))
                    / safe_name(view)
                    / safe_name(plant_id)
                    / uid
                    / f"frame_{frame_index:02d}.jpg"
                )
                jobs.append((source_path, output_path, box, uid, plant_id))
                crop_paths.append(str(output_path))
                source_ids.append(str(source_path.relative_to(args.data_dir)))

        enriched = dict(row)
        enriched.update(
            {
                "sample_uid": uid,
                "camera_view": view or "",
                "source_image_ids": ";".join(source_ids),
                "crop_paths": ";".join(crop_paths),
                "n_source_images": str(len(source_ids)),
                "crop_ok": "1" if crop_paths else "0",
                "plant_roi_state": roi_state,
                "roi_slot_id": slot_id,
            }
        )
        output_rows.append(enriched)

    failures: list[dict[str, str]] = []
    if not args.skip_write:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(crop_one, source, output, box, args.size): (uid, plant_id, source, output)
                for source, output, box, uid, plant_id in jobs
            }
            for index, future in enumerate(as_completed(futures), start=1):
                ok, error = future.result()
                if not ok:
                    uid, plant_id, source, output = futures[future]
                    failures.append(
                        {
                            "sample_uid": uid,
                            "plant_id": plant_id,
                            "source": str(source),
                            "output": str(output),
                            "reason": error,
                        }
                    )
                if index % 1000 == 0:
                    print(f"Processed {index}/{len(futures)} crops")

    for row in output_rows:
        crop_paths = [
            crop_path
            for crop_path in row.get("crop_paths", "").split(";")
            if crop_path and Path(crop_path).is_file()
        ]
        row["crop_paths"] = ";".join(crop_paths)
        row["n_source_images"] = str(len(crop_paths))
        row["crop_ok"] = "1" if crop_paths else "0"

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(output_rows[0].keys()) if output_rows else []
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    audit = {
        "rows": len(output_rows),
        "rows_with_crops": sum(row["crop_ok"] == "1" for row in output_rows),
        "crops_expected": len(jobs),
        "crop_failures": failures,
        "skipped": skipped,
        "crop_dir": str(crop_root),
        "crop_size": args.size,
        "write_skipped": args.skip_write,
    }
    audit_path = output_path.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")
    print(json.dumps({key: audit[key] for key in ["rows", "rows_with_crops", "crops_expected"]}, indent=2))
    if failures or skipped:
        print(f"See failures in {audit_path}")


if __name__ == "__main__":
    main()
