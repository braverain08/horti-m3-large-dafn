# Data and code provenance

## Dataset

This project uses the publicly available **Horti-M3-Tomato** dataset described
by Gong et al. (Scientific Data 13, 726, 2026; dataset DOI
`10.5281/zenodo.17217565`).

- The authors of this project did not collect, annotate, or validate the
  dataset.
- The dataset is not a contribution of the associated manuscript.
- Dataset use and redistribution are governed by the CC BY 4.0 license
  published with Horti-M3-Tomato on Zenodo.
- The manuscript must cite the data descriptor and dataset DOI.

## Code

The DAFN-T implementation and evaluation pipeline in this repository were
independently developed by Xiaoyu Xu, Huazhen Cui, and Chaoyu Wang.

- The code is licensed under the MIT License in `LICENSE`.
- The MIT code license does not apply to the dataset.
- The Data Availability and Code Availability statements must distinguish the
  public dataset from the independently developed code.

## Evaluation unit

The released camera images contain multiple plants. The revised evaluation must
not treat one whole-camera image as an independent single-plant sample.

- A source image is a fixed-camera image containing multiple plants.
- A plant observation is one plant identifier on one date.
- A plant crop is created from a reviewed plant-specific ROI.
- A temporal window is constructed only within one season and one plant.

The primary evaluation uses camera-disjoint folds so that the same source image
and camera background cannot appear in both training and validation.
