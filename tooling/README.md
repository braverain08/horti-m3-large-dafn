# Data preparation workflow

## 1. Review plant ROIs

The fixed camera images contain multiple plants. Before training, review one
representative image for each of the nine camera views:

```bash
python3 tools/roi_annotator.py \
  --sessions tooling/roi_sessions.json \
  --output tooling/roi_configs.json
```

Open `http://127.0.0.1:8765`, adjust all 12 boxes in each camera view, and save.
The saved file uses normalized `[x, y, width, height]` coordinates.

## 2. Audit crop generation without writing images

```bash
python3 tools/build_crops.py \
  --skip-write \
  --output-csv data/crop_rows.provisional.csv
```

This confirms that every plant observation can be attached to a camera view and
a set of source images.

## 3. Build camera-disjoint folds

```bash
python3 tools/build_manifest.py \
  --input data/crop_rows.provisional.csv \
  --output data/experiment_manifest.provisional.csv \
  --audit data/experiment_manifest.provisional.audit.json \
  --require-crops
```

Camera views are assigned to five folds. Each fold holds out entire camera
views, so source images and camera backgrounds do not overlap between training
and validation.

## 4. Generate plant crops

After the ROI file has been reviewed:

```bash
python3 tools/build_crops.py \
  --roi-config tooling/roi_configs.json \
  --output-csv data/crop_rows.csv \
  --crop-dir data/crops \
  --size 512 \
  --workers 8
```

## 5. Build the final manifest

```bash
python3 tools/build_manifest.py \
  --input data/crop_rows.csv \
  --output data/experiment_manifest.csv \
  --audit data/experiment_manifest.audit.json \
  --require-crops
```

Training must not start until the audit reports no source-image overlap across
camera folds and all unusable image records are explicitly excluded.
