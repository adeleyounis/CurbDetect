"""
Per-frame curb slice pipeline, usable outside the notebook.

Load, project, filter visibility, then fit one boundary per camera-depth band.
Also record what the viewer and interpolation need for each slice:
the curb side and the indices of the LiDAR points used by the fit.

    fr = load_frame(root, seq, split, cam_id, frame)
    results = run_slices(fr)                 # list, one dict per depth band
    save_frame(fr, results, out_dir)         # -> <seq>_cam<id>_frame<NNNNNN>_slices.npz

The compute/check commands fit a vertical step, with fixed across-curb support.
The along-curb slice half-width controls how much neighbouring curb is pooled.
Low-level Python width options remain available for existing experiments.
"""
from pathlib import Path
from collections import Counter
import json
import time

import numpy as np

import analyze_boundary
import curb_rgb_edges
import results_io
# moved to slice_computation/points.py; re-exported so existing callers (sp.load_frame, sp.ROAD_ID, ...) still work
from slice_computation.points import (DEFAULT_SEQ, DEFAULT_SPLIT, ROAD_ID, SIDEWALK_ID, load_frame,  # noqa: F401
                                      visible_mask)  # noqa: F401
from slice_computation.points import camera_side as _camera_side  # noqa: F401
from slice_computation import measure, positions
from slice_computation.measure import supported_rgb_evidence as _supported_rgb_evidence  # noqa: F401
from slice_computation.positions import depth_in_range as _depth_in_range  # noqa: F401

# defaults live in slice_computation/points.py (DEFAULT_SEQ, ROAD_ID, ...) and slice_computation/config.py
from slice_computation.config import (BALANCED_ACCEPTANCE_POLICY, DEFAULT_ACROSS_HALF_WIDTH_M,  # noqa: F401
                                      _PIPELINE_ONLY_OPTIONS, _require_balanced, _validate_fitting_kwargs,  # noqa: F401
                                      acceptance_policy, add_fitting_arguments, candidate_budget,  # noqa: F401
                                      fitting_kwargs)  # noqa: F401


def run_slices(fr, road_id=ROAD_ID, sidewalk_id=SIDEWALK_ID, n=10, candidate_num=None, seed=0,
               band_halfwidth=2.0, *, window_width=6.0, slice_half_width_m=0.5,
               across_half_width_m=DEFAULT_ACROSS_HALF_WIDTH_M, max_ramp_width_m=0.0, include_vertical_step=True,
               min_depth_m=None, max_depth_m=None, refine_curb=False, validation_mode="balanced"):
    """At most one successful boundary fit per independently sampled depth band.

    seed=None selects random candidates on every run;
    an int makes the run reproducible (band i uses seed + i).

    band_halfwidth selects the camera-depth context. window_width bounds the XY
    context. The support half-widths define a local curb-aligned strip. The
    normal workflow uses a vertical step and +/-3 m across-curb support.
    Explicit Python width overrides remain available for legacy experiments:
    max_ramp_width_m caps the transition search, and include_vertical_step=False
    with a positive cap enables ramp-only fitting. Refinement always uses a
    vertical facade, overriding any legacy positive transition cap.

    Optional min_depth_m/max_depth_m limit road seeds and fitted curb centres
    in forward camera Z (metres, inclusive). Targets are drawn from eligible
    ground points. Overlapping depth bands are sampled independently; the first
    candidate passing the existing fit and validation checks is retained. There
    is no cross-band spacing, ownership, or accepted-side quota. The fitted
    position must still respect the global camera-depth limits.

    refine_curb=True forces a vertical facade, refits the road and sidewalk from
    separate interior support, then requires image support at the known boundary.
    Balanced validation retains reliable boundary heights even when a positive step or
    separate top/base edges are unresolved. Only candidates with both positive
    step evidence and a resolved RGB top are called raised curbs; the remaining
    supported estimates are labelled boundary heights. Weak/ambiguous or unobserved image edges do not
    produce automatic output. Image gradients are prepared once per frame.
    Rejected/unverified estimates retain their signed heights in candidate_attempts;
    they are never relabelled as zero-height ground truth. A calibrated image is required.
    validation_mode is retained only for existing Python callers; 'balanced' is
    its sole supported value and is recorded in saved metadata.

    Each entry: depth/target_depth (band target), camera_depth_m (actual fit or None),
    height_cm, sidewalk_slope, fit, result (estimator output or None),
    anchor, side ("left"/"right"/None), cloud_idx (indices into fr["cloud"] of the slice's points),
    band (boolean mask over the visible points), fit_config (effective dimensions/mode).
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer number of depth targets")
    fit_config = dict(band_halfwidth=float(band_halfwidth), window_width=float(window_width),
                      slice_half_width_m=float(slice_half_width_m),
                      across_half_width_m=float(across_half_width_m),
                      max_ramp_width_m=float(max_ramp_width_m),
                      include_vertical_step=bool(include_vertical_step),
                      min_depth_m=None if min_depth_m is None else float(min_depth_m),
                      max_depth_m=None if max_depth_m is None else float(max_depth_m),
                      refine_curb=bool(refine_curb), validation_mode=validation_mode)
    _validate_fitting_kwargs(fit_config)
    candidate_num = candidate_budget(candidate_num, fit_config["refine_curb"], validation_mode)
    if fit_config["refine_curb"]:
        fit_config["max_ramp_width_m"] = 0.0
    estimator_kwargs = {k: v for k, v in fit_config.items() if k not in _PIPELINE_ONLY_OPTIONS}
    minimum, maximum = fit_config["min_depth_m"], fit_config["max_depth_m"]
    z, idx = fr["z"], fr["idx"]
    ground_visible, in_range, eligible_ground = positions.classify_ground(fr, road_id, sidewalk_id, minimum, maximum)
    if not eligible_ground.any():
        return []
    target_depths = positions.depth_targets(z, eligible_ground, n)

    rgb_context = None
    if fit_config["refine_curb"]:
        rgb_context = curb_rgb_edges.prepare_rgb_context(
            fr["img_path"], lidar_uvz=(fr["u"], fr["v"], fr["z"]))
        if tuple(rgb_context["shape"]) != (fr["H"], fr["W"]):
            raise ValueError("RGB image dimensions do not match camera calibration; "
                             "use the original calibrated image for --refine-curb")

    world_to_camera = np.linalg.inv(np.asarray(fr["cam_to_world"], float))
    out = []
    for i, target in enumerate(target_depths, start=1):
        site = positions.band_site(fr, i, target, ground_visible, in_range, fit_config, road_id, sidewalk_id,
                                   candidate_num, seed, requested_bands=n, effective_bands=len(target_depths))
        band, sampling = site["band"], site["sampling"]
        attempts, result, anchor_used, actual_depth, accepted_camera_side = measure.measure_site(
            fr, site, road_id, sidewalk_id, fit_config, estimator_kwargs, rgb_context, world_to_camera,
            validation_mode)
        sampling.update(accepted_camera_side=accepted_camera_side)

        cloud_idx = side = None
        if result is not None:
            cloud_idx = idx[np.flatnonzero(band)[result["point_idx"]]]
            side = analyze_boundary.get_curb_side(result, fr["cam_to_world"], fr["proj_matrix"])

        out.append(dict(
            depth=target, target_depth=target, camera_depth_m=actual_depth, camera_side=accepted_camera_side,
            height_cm=result["step_cm"] if result else np.nan,
            sidewalk_slope=result["sidewalk_slope"] if result else np.nan,
            fit=result["fit"] if result else None,
            result=result, anchor=anchor_used, side=side, cloud_idx=cloud_idx, band=band,
            fit_config=fit_config.copy(),
            acceptance_policy=acceptance_policy(fit_config),
            candidate_attempts=attempts, candidate_sampling=sampling,
        ))
    return out


def slices_filename(seq, cam_id, frame):
    return f"{seq}_cam{cam_id}_frame{frame:06d}_slices.npz"


def save_candidate_report(fr, results, out_dir, error=None, fit_config=None):
    """Write accepted and unresolved/rejected evidence, including frames with no fits.

    This report preserves signed height estimates for review. An unverified
    candidate is not a negative training label and does not prove physical absence.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = results[0].get("fit_config", fit_config or {}) if results else (fit_config or {})
    bands = []
    for index, row in enumerate(results, start=1):
        bands.append(dict(band_index=index, depth_m=float(row["depth"]),
                          target_depth_m=float(row.get("target_depth", row["depth"])),
                          fitted_camera_depth_m=row.get("camera_depth_m"),
                          camera_side=row.get("camera_side"),
                          accepted=row["result"] is not None,
                          height_cm=float(row["height_cm"]) if np.isfinite(row["height_cm"]) else None,
                          sampling=row.get("candidate_sampling", {}),
                          attempts=row.get("candidate_attempts", [])))
    attempts = [attempt for band in bands for attempt in band["attempts"]]
    report = dict(
        format_version=1, frame=int(fr["frame"]), seq=str(fr["seq"]), cam_id=int(fr["cam_id"]),
        image_path=str(fr.get("img_path", "")), fit_config=config,
        acceptance_policy=acceptance_policy(config),
        accepted_bands=sum(band["accepted"] for band in bands), n_bands=len(bands),
        attempted_candidates=len(attempts),
        decisions=dict(Counter(attempt["decision"] for attempt in attempts)),
        accepted_tiers=dict(Counter(attempt.get("evidence_tier", "geometry_only") for attempt in attempts
                                    if attempt["decision"] == "accepted")),
        rejection_reasons=dict(Counter(attempt["reason"] for attempt in attempts
                                       if attempt["decision"] in ("rejected", "unverified"))),
        selection_exclusion_reasons=dict(Counter(attempt["reason"] for attempt in attempts
                                                 if attempt["decision"] == "not_selected")),
        error=None if error is None else str(error), bands=bands,
    )
    path = out_dir / slices_filename(fr["seq"], fr["cam_id"], fr["frame"]).replace("_slices.npz", "_candidates.json")
    path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def retire_stale_frame_output(out_dir, seq, cam_id, frame):
    """Preserve an old result without letting a folder viewer treat it as a new fit."""
    return retire_stale_output(Path(out_dir) / slices_filename(seq, cam_id, frame))


def retire_stale_output(path):
    """Move a superseded artifact aside without overwriting a previous backup."""
    path = Path(path)
    if not path.is_file():
        return None
    retired = path.with_name(f"{path.name}.stale.{time.time_ns()}")
    path.rename(retired)
    return retired


def save_frame(fr, results, out_dir, road_id=ROAD_ID, sidewalk_id=SIDEWALK_ID, **kwargs):
    """Write the frame's slices to <out_dir>/<seq>_cam<id>_frame<NNNNNN>_slices.npz."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / slices_filename(fr["seq"], fr["cam_id"], fr["frame"])
    return results_io.save_frame_results(
        path, results, fr["cloud"], fr["idx"], fr["cam_to_world"], fr["proj_matrix"], fr["img_path"],
        frame=fr["frame"], seq=fr["seq"], cam_id=fr["cam_id"],
        road_id=road_id, sidewalk_id=sidewalk_id, **kwargs)