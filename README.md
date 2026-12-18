# DAFN-T: A Leakage-Controlled Evaluation of Temporal Multimodal Fusion for Greenhouse Tomato Fertilization-Treatment Classification

This repository contains an independent revision study using the publicly available **Horti-M3-Tomato** dataset collected and released by Gong et al. The repository authors did not collect or annotate the dataset and do not claim ownership of it.

The revised manuscript evaluates **seven-class fertilization-treatment classification** (treatments 1-6 and CK) with camera-disjoint folds. The original stress labels are retained only for the data audit because they are assigned at treatment/date level and are strongly confounded with season.

## Dataset

- Paper: Y. Gong et al., *A Three-Year Multimodal Holistic Dataset for Horticultural Tomato Cultivation*, Scientific Data 13, 726 (2026), https://doi.org/10.1038/s41597-026-07074-w
- Data: "2023-2025 Tomato dataset" (Horti-M3-Tomato), Zenodo, 2025, https://doi.org/10.5281/zenodo.17217565
- Dataset use and redistribution are governed by the CC BY 4.0 license published on Zenodo.

The code in this repository is independently developed and licensed under the MIT License. The code license does not apply to the dataset.
For raw crop reconstruction, extract the public archive to `dataset/` and follow
`tooling/README.md`; the released manifest can also be used directly for the
feature-extraction commands below.

## Evaluation Design

- **Unit of analysis:** one plant crop on one date, aggregated into five-observation temporal windows.
- **Inputs:** ResNet50 crop features and six automatic greenhouse climate variables.
- **Target:** treatment label in `{1, 2, 3, 4, 5, 6, CK}`.
- **Split:** five camera-disjoint folds with no shared source images between training and validation.
- **Paper tags:** reviewed per-plant rectangles are unioned and applied across that plant's observations. The mask configuration is in `tooling/tag_masks.json`.
- **Final DAFN-T head:** FAM dimension 128, MRDS modality scoring, single-layer GRU with hidden size 80, and a seven-class classifier (314,650 parameters excluding ResNet50).

The final cropped manifest is `data/experiment_manifest.csv`. It contains 7,884 plant-date records and references 35,065 plant crops.

Files under `experiments/results/` are compact, publication-supporting result
summaries. They retain fold/seed metrics, confusion matrices, per-class
precision/recall/F1, MRDS audit values, shortcut diagnostics, and complexity
measurements, while omitting row-level `predictions`, `targets`, `probabilities`,
and repeated group arrays. Running the documented scripts regenerates the full
intermediate outputs.

## Reproducing the Main Experiments

Install dependencies:

```bash
pip install -r requirements.txt
```

Extract clean ImageNet ResNet50 features with the per-plant mask union:

```bash
python data/extract_visual_features_v2.py \
  --manifest data/experiment_manifest.csv \
  --output data/features_clean_masked.npz \
  --tag-masks tooling/tag_masks.json \
  --mask-scope plant_union \
  --degradation clean \
  --batch-size 128 \
  --workers 8
```

Train the five camera-disjoint folds with matched seeds:

```bash
python experiments/train_features_cv.py \
  --features data/features_clean_masked.npz \
  --output experiments/results/dafn_treatment_full_cv.json \
  --tasks treatment \
  --folds 0,1,2,3,4 \
  --seeds 0,1,2 \
  --epochs 25 \
  --batch-size 64 \
  --variant full \
  --input-mode full \
  --checkpoint-dir experiments/checkpoints/final
```

Supported ablations are `--variant no_mrds`, `--variant no_gru`, `--input-mode rgb_only`, and `--input-mode climate_only`.

Run the camera-disjoint classical baselines (requires scikit-learn):

```bash
python experiments/evaluate_baselines.py \
  --features data/features_clean_masked.npz \
  --output experiments/results/treatment_baselines_logistic.json \
  --models logistic \
  --feature-sets rgb,climate,rgb_climate
```

```bash
python experiments/evaluate_fixed_baselines.py \
  --features data/features_clean_masked.npz \
  --output experiments/results/treatment_fixed_baselines.json \
  --models linear_svm,random_forest \
  --feature-sets rgb,climate,rgb_climate
```

```bash
python tools/combine_baseline_results.py \
  --inputs experiments/results/treatment_baselines_logistic.json \
           experiments/results/treatment_fixed_baselines.json \
  --output experiments/results/treatment_baselines.json
```

Extract features for a fixed degradation condition:

```bash
python data/extract_visual_features_v2.py \
  --manifest data/experiment_manifest.csv \
  --output data/features_combined_masked.npz \
  --tag-masks tooling/tag_masks.json \
  --mask-scope plant_union \
  --degradation combined \
  --degradation-seed 42
```

Available degradation conditions are `clean`, `noise`, `brightness`, `occlusion`, and `combined`. Degradation is applied after paper-label masking and before resizing.

Evaluate saved DAFN-T checkpoints on a degraded feature file:

```bash
python experiments/evaluate_dafn_features.py \
  --features data/features_combined_masked.npz \
  --checkpoint-dir experiments/checkpoints/final \
  --output experiments/results/eval_combined_masked.json \
  --folds 0,1,2,3,4 \
  --seeds 0,1,2
```

Aggregate out-of-fold metrics and grouped-bootstrap intervals:

```bash
python experiments/summarize_results.py \
  --main experiments/results/dafn_treatment_full_cv.json \
  --baselines experiments/results/treatment_baselines.json \
  --output experiments/results/treatment_summary.json
```

Create the compact result set without row-level prediction arrays:

```bash
python tools/compact_results.py \
  --source experiments/results \
  --output experiments/results
```

Measure parameters, FLOPs, latency, and memory:

```bash
python tools/benchmark_dafn_final.py \
  --output experiments/results/complexity.json
```

## Provenance

See `DATA_PROVENANCE.md` for the distinction between the public dataset, the independently developed code, and the revised evaluation unit. Older scripts retained in `experiments/` and `data/` document the original submission but are not used for the revised main results.
