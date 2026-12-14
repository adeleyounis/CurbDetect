# CurbDetect

CurbDetect investigates metric curb-height estimation from KITTI-360 imagery. It combines automatic LiDAR-based height annotation with supervised prediction using handcrafted HOG features, pretrained ResNet-18 features, and geometric metadata. Potential applications include urban infrastructure mapping and pedestrian accessibility assessment.

The project assumes that the curb location is known. Image-only models use localized image crops; metadata-assisted models additionally require camera depth, curb side and image coordinates. The latter are not strictly RGB-only predictors.

## Overview

The methodology consists of two stages:

1. **Height label generation:** extract road–sidewalk cross-sections from semantic point clouds, fit geometric surfaces, and validate or refine the estimated height using calibrated RGB imagery.
2. **Supervised prediction:** project fitted curb anchors into images, extract local crops, construct spatially separated datasets, and compare statistical baselines, HOG and ResNet-18 Ridge regression models.

Manual reference annotations provide a separate assessment of the automatic height labels. Published experiment tables and figures are available in [`docs/`](docs/).

## Installation

Use Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install viser
```

## Dataset setup

Download the following from the [KITTI-360 dataset website](https://www.cvlibs.net/datasets/kitti-360/download.php):

- Calibration files
- Rectified perspective RGB images (2D raw)
- Accumulated semantic 3D point clouds (Train & Val)
- Vehicle poses

The experiments use the sequences `2013_05_28_drive_0000_sync` and `2013_05_28_drive_0010_sync`.

Extract the data into the repository root:

```text
CurbDetect/
├── KITTI-360/
│   ├── calibration/
│   ├── data_2d_raw/
│   ├── data_3d_semantics/
│   └── data_poses/
├── docs/
├── outputs/
├── src/
├── requirements.txt
└── README.md
```

**All subsequent commands assume the working directory is `CurbDetect/src/`.**

```bash
cd src
```

## 1. Generate curb-height labels

### Quick smoke test

Process two frames into a new output folder:

```bash
python compute_slices.py \
  --seq 2013_05_28_drive_0000_sync \
  --frames 250 380 \
  --spacing 0.5 \
  --slice-half-width 0.2 \
  --min-depth 4 --max-depth 16 \
  --refine-curb \
  --out ../outputs/refactor_test
```

These are example settings; they do not establish that the exact original experiment used identical parameters for both drives. Use the original run metadata for exact reproduction. The frames must exist in the local dataset, and successful fits must be produced before opening the viewer.

### Fitting procedure

- Load calibrated RGB images, camera poses and semantically labelled road/sidewalk points. Project the point cloud and apply an approximate visibility filter.
- Sample candidate stations along the curb in world space. Estimate the local tangent using PCA and extract perpendicular cross-sections.
- Aggregate elevations in spatial bins and fit a piecewise model with a quadratic road surface, linear sidewalk surface and vertical discontinuity. Select the breakpoint using point-count-weighted least squares.
- Robustly refit the interior road and sidewalk surfaces using independent lines and iterative outlier rejection. Evaluate the signed vertical difference at the fitted breakpoint.
- Project the curb edges onto the RGB image and check perpendicular gradient strength, coherence, local contrast and competing edges. A bounded height correction may adjust the sidewalk intercept while preserving the road surface and breakpoint.
- Revalidate geometric support and camera depth, and save accepted slices and candidate diagnostics.

Height is measured in centimetres: `100 * (sidewalk_elevation - road_elevation)` at the same across-curb station. `raised_curb` indicates resolved raised-curb evidence; `boundary_height` is a supported boundary without sufficient evidence of a resolved raised step. Rejected candidates are not zero-height labels.

### Main options

| Option | Meaning |
|---|---|
| `--frames 250 380` | Process explicit frame IDs |
| `--range 0 3000 5` | Process every fifth frame; stop excluded |
| `--seq` | KITTI-360 sequence |
| `--spacing 0.5` | Nominal spacing between candidate stations in metres |
| `--spacing-offset` | Offset of the station grid |
| `--slice-half-width 0.2` | Along-curb half thickness (0.4 m total) |
| `--min-depth 4 --max-depth 16` | Forward camera depth limits (m) |
| `--refine-curb` | Enable robust geometric refinement and RGB validation/correction |
| `--rgb-rival-frac` | Competing-edge rejection threshold; changes acceptance policy |
| `--root` | KITTI-360 directory; defaults to `../KITTI-360` |
| `--out` | Destination for NPZ and diagnostic files |

Use `python compute_slices.py --help` for the full option list. Frame stride and world-space curb station spacing are different quantities. Older random-band options such as `--n` and `--seed` are no longer part of the compute CLI.

### Inspect saved geometry

```bash
python -m viewer ../outputs/refactor_test
```

The viewer accepts a run directory containing `*_slices.npz` files or an individual NPZ file. Open the URL printed in the terminal. The interactive display includes the camera image, fitted curb geometry, cross-section and supporting points. Use the frame selector and click a curb to inspect it. `--port`, `--key-port` and `--panel-width` control the interface.

To inspect saved values programmatically:

```python
import results_io

meta, slices = results_io.load_frame_results("path/to/frame_slices.npz")
if slices:
    s = slices[0]
    print(s["step_cm"], s["depth"], s["camera_side"])
    print(s["fit"]["beta"])
```

## 2. Build the training dataset

The dataset CLI manages individual runs, manifests and geographically separated splits.

### Generate runs

Example for each sequence (use new run names to avoid overwriting existing experiments):

```bash
python -m dataset build example_0000 \
  --seq 2013_05_28_drive_0000_sync \
  --range 0 3000 5 --spacing 0.5 \
  --slice-half-width 0.2 --min-depth 4 --max-depth 16

python -m dataset build example_0010 \
  --seq 2013_05_28_drive_0010_sync \
  --range 0 3000 5 --spacing 0.5 \
  --slice-half-width 0.2 --min-depth 4 --max-depth 16
```

`dataset build` enables refinement by default. Without an explicit frame range/list it can select frames based on camera travel distance (`--every-m`). `--geometry-only` disables refinement. Outputs are saved under `../outputs/runs/<RUN_ID>/`.

### Combine runs and create spatial splits

```bash
python -m dataset make example_dataset \
  --runs example_0000 example_0010 \
  --tiers raised_curb \
  --block-m 100 --gap-m 30 \
  --dup-radius 2 --seed 0
```

The dataset contains a manifest with sample IDs, image anchors, reference heights, camera metadata and source NPZ paths/hashes. Whole map blocks are assigned to splits, and a 30 m separation is enforced using photo footprints. Gap samples are excluded. The intended train/validation/test proportions are 70/15/15 before gap exclusions; actual proportions may differ.

Repeated views are down-weighted using `w_i = 1 / (1 + n_i)`, where `n_i` counts nearby slices from different frames within 2 m. The weight reduces redundancy but is not a guarantee of statistical independence.

```text
outputs/datasets/example_dataset/
├── manifest.csv
├── dataset.json
├── report/
└── splits/raised_curb_b100_g30_s0/
    ├── splits.csv
    ├── splits.meta.json
    ├── split_map.png
    └── split_summary.txt
```

### Browse the dataset

```bash
python -m dataset browse 12_05_expanded \
  --split raised_curb_b100_g30_s0
```

The dataset browser provides map-based inspection of samples and spatial partitions. The 3D viewer instead opens individual saved slice runs.


## 3. Train predictive models

Set the dataset and split once per terminal session:

```bash
DATA=../outputs/datasets/12_05_expanded
SPLIT=raised_curb_b100_g30_s0
```

### Image crops and features

Crops are centred on the fitted 3D curb anchor projected into the calibrated image. The crop is padded with edge pixels when necessary, and left-side curbs are mirrored. The known anchor is an input assumption, not an independently evaluated detection result.

| Model | Representation |
|---|---|
| Baseline | Constant weighted mean/median, conditional medians, metadata Ridge |
| HOG | Grayscale crop resized to 128 × 128; 16 × 16 pixel cells, 1 × 1 blocks, 9 orientation bins, 576 features in the current implementation |
| ResNet-18 | RGB crop resized to 224 × 224; ImageNet normalization; frozen pretrained backbone; 2 × 2 adaptive average pooling, 2,048 features |
| Residual models | Metadata Ridge prediction plus an image-feature Ridge correction |

Original crop size controls the field of view, while resizing determines the descriptor input size. HOG and ResNet features are standardized for Ridge regression, with deduplication weights used during fitting and evaluation. The standalone baseline and the CV comparison have different evaluation protocols (and the standalone metadata baseline also includes focal length).

### Standalone validation experiments

```bash
python -m models.baseline "$DATA" --split "$SPLIT" \
  --out ../outputs/baseline/expanded

python -m models.hog "$DATA" --split "$SPLIT" \
  --crop-px 96 --alphas 100 500 1000 3000 10000 \
  --out ../outputs/hog/validation

python -m models.resnet "$DATA" --split "$SPLIT" \
  --crop-px 32 --device cpu --alphas 100 500 1000 3000 10000 \
  --out ../outputs/resnet/validation
```

These examples fit on the training partition and select Ridge alpha using validation WMAE. They are not the final block-wise cross-validation protocol. Omit `--evaluate-test` during development. CPU is a conservative option for ResNet's adaptive pooling on Macs.

## 4. Final model comparison

Use the comparison module to evaluate all baselines, crop sizes and metadata combinations under a common spatial CV framework:

```bash
python -m models.compare_models "$DATA" \
  --split "$SPLIT" \
  --models hog resnet \
  --crop-px 32 64 96 128 192 \
  --extra concat residual \
  --folds 5 --cv-gap-m 30 --seed 0 \
  --cluster block --boot 2000 \
  --device cpu \
  --out ../outputs/compare
```

The development pool combines train and validation samples. CV holds out whole spatial blocks, applies a 30 m gap, and selects configurations and regularization by pooled weighted MAE. Cluster bootstrap intervals account for repeated observations within blocks. Metadata configurations include depth, depth + side, and depth + side + image coordinates. Residual learning fits a metadata model and then models its residuals using image features.

After model configurations are fixed, run the same comparison command with `--evaluate-test --final-fit dev` to reproduce the held-out evaluation protocol. Do not select architectures or tune parameters based on the test scores. Report both model families.

Feature extraction is cached. When changing crop or descriptor code during a refactor, supply a fresh `--cache` directory so old cached features cannot hide changes. See saved `settings.json` for the exact experiment configuration and hashes.

### Robustness checks

```bash
python -m models.sanity_checks "$DATA" \
  --split "$SPLIT" --compare-dir ../outputs/compare \
  --configs hog:32:residual:depth+side+uv resnet:32:residual:depth+side+uv \
  --device cpu --out ../outputs/sanity
```

These checks compare real image features with random features, shuffled labels, and perturbed anchors on the development data. They test visual contribution and localization sensitivity, not absolute anchor accuracy or systematic label bias.

### Inspect crops

```bash
python view_crops.py "$DATA" --split "$SPLIT" \
  --which val --crop-px 32 64 96 128 --n 10
````