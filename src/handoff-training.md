# CurbDetect: dataset pipeline hand-off (as of 2026-12-01)

Repo: adeleyounis/CurbDetect, local checkout /Users/mariasilva/Documents/CurbDetect (run everything from `src/`, env `curbdet`, no GPU).
Goal of this stage: turn the pipeline's generated curb heights into a rebuildable training dataset, then train something small on a Mac.

## What exists now (all in src/)
- `slice_computation/` + `slice_pipeline.py`: the slicing code, split into stages (config, points, positions, measure, slices_io). Verified byte-identical to the pre-refactor outputs on 8 real frames (compare_runs.py 16/16, annotation contract OK). Old names still re-exported.
- `compute_slices.py`: now also writes `run.json` next to results (command, args, fit settings, git commit + dirty flag, frames and per-frame outcome; re-running into the same folder appends). `--quiet` gives one progress line with ETA and a short summary. Result files are unchanged.
- `select_frames.py`: optional frame chooser from camera poses. Drops turns/swerves (heading spread within a window), keeps about one frame per 3 m driven. Defaults (10 deg, 10 m window, 3 m spacing) are guesses and have NOT been checked on real data.
- `build_manifest.py`: one row per accepted slice from one or more run folders -> `manifest.csv` + `manifest.meta.json`. Columns: run_id, sample_id, seq, cam_id, frame, band_index, slice_index, side, camera_side, camera_depth_m, target_depth_m, height_cm, fit_mse, evidence_tier, acceptance_policy, u, v, focal_px, x, y, z (curb point, world m), cam_x, cam_y, cam_z, block_id (100 m world cell), image_path, image_exists, npz_path, npz_sha256. Rebuildable from the run folders at any time. Key is (run_id, sample_id).
- `make_dataset.py RUN_ID`: one command: choose frames (or `--frames` / `--range S E STEP` to skip selection) -> compute_slices -> build_manifest, into `../outputs/runs/<RUN_ID>/`. `--refine-curb` is ON by default (`--geometry-only` turns it off). `--verbose` restores per-frame messages.
- `assign_splits.py MANIFEST`: location-based train/val/test split -> `splits.csv` (+ meta). A photo (frame) is the unit; each photo goes by the 100 m block its camera was in; train/val photos whose footprint (curb points + camera) is within `--gap-m` (30) of a higher-priority split are marked `gap` and unused. Also adds `n_near_other_frames` and `dedup_weight` (1/(1+n)) to flag repeated views of the same curb spot (radius 2 m).
- `compare_runs.py`, `test_annotation_contract.py`: regression checks after any slicing change.

## Findings so far
- First big run (big_run_1, 204 photos, 2735 slices) was run WITHOUT `--refine-curb`: every row had evidence_tier `geometry_only`, heights ran from -40 to +49 cm with median about 5 cm. That is the unchecked baseline (accepts any fitted step). Not suitable for training.
- `--refine-curb` = interior surface refit + geometry check + RGB top-edge check (+ 12 candidates per band instead of 5). Rejects unsupported candidates; accepted slices get tier `raised_curb` or `boundary_height`.
- On the baseline run, repeated views were common: median 2 other-frame slices within 2 m, p90 11; 2735 slices is roughly 1293 independent spots.
- Baseline-run split: 19 blocks only; train got 42% of slices (target 70%) because 23% of photos fell in the gap. Closest train/test footprint distance was 30.3 m (gap held). Camera depth of slices only reaches about 17 m.
- User started `python make_dataset.py big_run_2 --range 0 3000 10` (refined, no frame selection, so turns are included). Results not yet seen.

## Decisions
- Training labels are the pipeline's own generated heights. Adele's 755 manual labels are only for accuracy checking and can wait (they were made on her machine, so the contract check shows them as orphaned; ignore for now).
- Even spacing is not implemented. If added later it must be opt-in and write to a new folder.
- Adele's analyze_boundary / refinement code is correct and untouched.

## Not built yet / next
1. Look at big_run_2: tier counts, height range and distribution, slice count, `python assign_splits.py ../outputs/runs/big_run_2/manifest.csv`. Re-tune `--block-m` / `--gap-m` once the slice count is known (slices only see about 13 m of curb, so a gap near 20 m may be enough; untested).
2. Check a few extreme slices in `curb_viewer.py <npz>` (open `npz_path` from the manifest).
3. Crop extraction: about 3 m x 3 m window around (u, v), size scaled by focal_px / camera_depth_m, resized to a fixed size, left-side crops mirrored, camera depth as an extra scalar input, cached by recipe. A 10 cm curb at 20 m is about 3 px tall at about 550 px focal length, so far slices will be hard.
4. Optional accept/reject review mode in the viewer, saved in its own file keyed by sample_id (about 10 s per slice if she only accepts/rejects without measuring; blind-measure a small held-out sample for accuracy).
5. Baselines: median height, then frozen pretrained features + ridge, then a small CNN with Huber loss. Metrics: MAE cm, share within 2 cm and 3 cm, error vs depth; weight test scoring by dedup_weight.
6. Open question: are other KITTI-360 sequences downloaded, or only drive_0000? It affects the split.
7. Later, separate small PR: remove the slice_pipeline.py shim and update Adele's scripts. The refactor branch still needs committing on its own branch and merging with origin/main (include compare_runs.py, exclude __pycache__).