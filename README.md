# CurbDetect

CurbDetect prepares metric curb-height labels from KITTI-360 LiDAR and RGB imagery. The eventual learning task is **RGB image + known curb location → signed curb height (cm)**. LiDAR, poses and calibration are used for label generation, not as intended model inputs. Model training is a subsequent stage.

## Requirements and installation

Use Python 3.12+ (as required by the pinned NumPy and SciPy versions in the supplied project requirements). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset setup (KITTI-360)

Register on the [KITTI-360 download page](https://www.cvlibs.net/datasets/kitti-360/download.php). Extract calibration, perspective images (2D raw), 2D semantic labels, 3D bounding boxes, 3D semantics (Accumulated Point Clouds for Train & Val), and vehicle poses into `KITTI-360/`. The slice pipeline primarily uses calibration, images, accumulated labelled point clouds and poses.

```text
CurbDetect/
├── KITTI-360/
│   ├── calibration/
│   ├── data_2d_raw/
│   ├── data_2d_semantics/
│   ├── data_3d_bboxes/
│   ├── data_3d_semantics/
│   └── data_poses/
├── src/
├── outputs/
├── README.md
└── requirements.txt
```

Add `outputs/` and local dataset files to `.gitignore`. Keep a separate backup of annotation JSON files.

## Quick start

Run commands from `CurbDetect/src/`. The following example uses balanced refinement, a 0.5 m total along-curb slice and a 5–25 m camera-depth range. These are example experiment settings, not accuracy guarantees.

```bash
python compute_slices.py --range 200 400 25 --n 15 --seed 0 --slice-half-width 0.25 --min-depth 5 --max-depth 25 --refine-curb --out ../outputs/pre_spacing_restored
python curb_viewer.py ../outputs/pre_spacing_restored
```

`--range START STOP STEP` excludes STOP; alternatively use `--frames 250 325`. Open the URL printed by the viewer. For a single frame, pass its NPZ file instead of the directory.

Optional diagnostic run:

```bash
python check_pipeline.py --frames 250 --n 15 --seed 0 --slice-half-width 0.25 --min-depth 5 --max-depth 25 --refine-curb --out ../outputs/checks
```

Inspect the diagnostic PNGs and `*_candidates.json` reports to understand failed candidates. Use new output folders for different configurations. Omit `--refine-curb` for a geometry-only vertical baseline.

## Important options

| Option | Default / example | Purpose |
|---|---|---|
| `--frames` / `--range` | required, mutually exclusive | Frames to process |
| `--n` | 15 in the local compute script shown; pass explicitly | Maximum accepted slices per frame (one per target band) |
| `--candidates` | 12 refined; 5 geometry-only | Maximum proposals per band, not guaranteed accepted count |
| `--seed` | 0 | Reproducible sampling; -1 selects random runs via CLI |
| `--slice-half-width` | 0.5 m | Along-curb half thickness; 0.25 gives 0.5 m total |
| `--min-depth`, `--max-depth` | unrestricted | Inclusive forward camera-Z limits for candidate seeds and final fitted centres |
| `--refine-curb` | off | Interior surface fit + balanced geometry/RGB acceptance, optional height correction |
| `--band-halfwidth` | 2 m | Half-width of camera-depth support band |
| `--window-width` | 6 m | Full XY context window for local orientation/fitting |
| `--root` | ../KITTI-360 | Dataset root |
| `--seq`, `--split`, `--cam` | 2013_05_28_drive_0000_sync, train, 0 | Dataset selection |
| `--road-id`, `--sidewalk-id` | 7, 8 | Semantic labels |
| `--context-max` | 40000 | Saved viewer context point limit |
| `--out` | ../outputs/slices for compute | Output directory |

The compute/check CLI fixes the transition width to zero (vertical) and across-curb half-width to 3 m. Do not pass the removed `--max-ramp-width`, `--across-half-width`, `--no-vertical-step` or `--validation-mode` options. Balanced is the only refinement policy. Low-level Python width parameters remain for compatibility/experiments; the CLI configuration is authoritative for the normal workflow. Use `--help` to verify local entry-point defaults.

## Per-frame pipeline

1. Load accumulated semantic LiDAR, camera pose/calibration and RGB path. Project and apply an approximate visibility filter.
2. Select `n` evenly spaced target depths between the 10th and 90th percentiles of eligible visible road/sidewalk points. Search independent overlapping depth bands (default ±2 m).
3. Propose road points near sidewalk points (0.3 m horizontal radius). Balanced refinement alternates proposals by camera side with within-side spacing `max(0.25, 2 × slice_half_width)` metres. Geometry-only uses legacy random proposals with 5 m spacing.
4. Around each seed, estimate curb orientation by PCA, extract a curb-aligned strip, bin across-curb observations and fit a vertical offset between quadratic road and linear sidewalk surfaces.
5. With refinement, robustly refit interior road/sidewalk lines, check support and step evidence, project the top edge into RGB, validate gradient evidence and optionally adjust the top elevation. Recheck geometry after correction.
6. Check actual fitted camera depth. Keep the first passing candidate in each band. There is **no frame-wide spacing, exclusive depth interval, or accepted-side quota** after the rollback. Clustering and repeated physical locations are possible.
7. Save successful slices, supporting points, geometry and metadata to NPZ; candidate reports record attempted proposals and rejection reasons.

Height is the signed difference of sidewalk and road elevations at the same fitted boundary station: `height_cm = 100 * (z_sidewalk(c) - z_road(c))`. The road reference is local, not the lowest elevation in the scene. RGB is a supporting check, not an independent metric measurement. Balanced accepts supported low/flat boundaries as well as resolved raised curbs; an unverified candidate is not a zero-height label.

## Python interface

```python
import slice_pipeline as sp
fr = sp.load_frame(root, seq=sp.DEFAULT_SEQ, split='train', cam_id=0, frame=325)
results = sp.run_slices(fr, n=15, candidate_num=None, seed=0,
                        slice_half_width_m=0.25, max_ramp_width_m=0.0,
                        min_depth_m=5, max_depth_m=25, refine_curb=True)
path = sp.save_frame(fr, results, '../outputs/slices')
sp.save_candidate_report(fr, results, '../outputs/slices')
```

`load_frame` returns the cloud, visible projected `u,v,z,idx`, pose, projection, image dimensions/path and frame identity. Here `z` is camera depth and `idx` indexes the original cloud. `run_slices` returns per-band records including `depth`/`target_depth`, `camera_depth_m`, `camera_side`, `height_cm`, `fit`, `result`, `anchor`, `side`, `cloud_idx`, `band`, `fit_config`, `candidate_attempts` and `candidate_sampling`. Failed bands have `result=None` and NaN height; no eligible ground returns an empty list. `seed=None` means random sampling; integer seeds are offset by the one-based band index.

## Saved results and viewer

```python
import results_io
meta, slices = results_io.load_frame_results('../outputs/slices/<file>.npz')
if slices:
    s = slices[0]
    print(s['step_cm'], s['depth'], s['target_depth'], s['camera_side'])
    print(s['fit']['beta'])  # [b, road slope, h, sidewalk slope, road curvature]
    xyz, across, elevation, labels = s['xyz'], s['s'], s['z'], s['lab']
```

`*_slices.npz` stores accepted slices; `all_depths` / `all_heights_cm` preserve band results. `*_candidates.json` reports attempts, stages, decisions, effective configuration and reasons, including unsuccessful candidates. `depth` is actual fitted depth when saved or reconstructable; `depth_source` indicates fallback to target depth in older files. `side` is the historical projected road-to-sidewalk direction; `camera_side` is the actual camera-side classification. World XYZ and cross-section coordinates are in metres; keys ending `_cm` use centimetres. `refinement` stores support and RGB diagnostics where available.

Viewer: use Frame dropdown, left/right arrows (focus the viewer), click a ribbon/orb, or shift-click a LiDAR point. Photo, cross-section, height/depth and RGB evidence panels show the selected fit. The fitted ribbon uses the saved along-curb extent; raw road points and retained fit-support points are distinct. Enable LiDAR context for surrounding points. Resize the side panel or use `--panel-width`. Ports: `--port` for Viser, `--key-port` for keyboard controls; the updated viewer automatically allocates the latter if unspecified. If using a remote machine, forward the actual ports. Use the printed URL.

## Manual height references

Install `annotate_heights.py`, `manual_reference.py` and `manual_reference_ui.html` together in `src/`.

```bash
python annotate_heights.py ../outputs/pre_spacing_restored --annotations ../outputs/manual_pre_spacing.json --shuffle-seed 0
```

The browser shows raw cross-sections without fitted curves or predicted heights. Click the road reference at the chosen curb station, then the sidewalk reference on the same vertical guide. Keep, Uncertain or Reject saves the decision and advances. Run the same command to resume. Use separate annotation files for changed candidate sets or repeat reviewers.

```bash
python manual_reference.py evaluate ../outputs/pre_spacing_restored --annotations ../outputs/manual_pre_spacing.json --out ../outputs/manual_eval
```

Exports: `summary.txt`, `metrics.json`, `comparisons.csv`, `kept_labels.csv`. Manual references are not independently surveyed ground truth. Keep clear samples even when their automatic estimates disagree; reject wrong boundaries or unusable evidence rather than pruning by error. Reserve physical curb/street groups for test evaluation before tuning thresholds. Keep all views of each physical group in the same split.

## Further documentation

See the accompanying CurbDetect Pipeline Guide for algorithm details, inputs/outputs and label-quality interpretation. The exploratory notebook `heights_per_slice.ipynb` is not the authoritative implementation of the updated scripts.

Documentation baseline: candidate-spacing rollback source plus the preceding balanced helper archive and manual-reference instructions. Local edits and actual KITTI runs were not independently verified for this documentation update.
