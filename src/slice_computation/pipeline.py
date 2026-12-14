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

run_slices (below) is the orchestration: settings -> bands -> measure each -> one record per band. The stages
it calls live in slice_computation/, one module per stage (see slice_computation/__init__.py); the names that
used to be defined here are re-exported at the bottom so compute_slices.py, check_pipeline.py and notebooks
keep working.
"""
import numpy as np

from slice_computation import boundary_fit
from slice_computation import rgb_refinement
from slice_computation import measure, positions
from slice_computation.config import (DEFAULT_ACROSS_HALF_WIDTH_M, _PIPELINE_ONLY_OPTIONS, _validate_fitting_kwargs,
                                      acceptance_policy, candidate_budget)
from slice_computation.points import ROAD_ID, SIDEWALK_ID


def run_slices(fr, road_id=ROAD_ID, sidewalk_id=SIDEWALK_ID, n=10, candidate_num=None, seed=0,
               band_halfwidth=2.0, *, window_width=6.0, slice_half_width_m=0.5,
               across_half_width_m=DEFAULT_ACROSS_HALF_WIDTH_M, max_ramp_width_m=0.0, include_vertical_step=True,
               min_depth_m=None, max_depth_m=None, refine_curb=False, validation_mode="balanced",
               spacing_m=None, spacing_offset_m=0.0, path=None):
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

    spacing_m (with path=positions.drive_path(poses)) replaces the depth bands by sites every spacing_m
    along each curb, left and right, at stations that are the same in every photo of the drive
    (spacing_offset_m shifts them); the depth limits (3 and 20 m if not given) only decide which stations a
    photo measures. Each site has the one anchor on the curb line and no fallback; n, candidate_num and the
    seed are not used. Without spacing_m nothing changes.

    Each entry: depth/target_depth (band target), camera_depth_m (actual fit or None),
    height_cm, sidewalk_slope, fit, result (estimator output or None),
    anchor, side ("left"/"right"/None), cloud_idx (indices into fr["cloud"] of the slice's points),
    band (boolean mask over the visible points), fit_config (effective dimensions/mode).
    """
    if spacing_m is None and (isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1):
        raise ValueError("n must be a positive integer number of depth targets")
    fit_config = dict(band_halfwidth=float(band_halfwidth), window_width=float(window_width),
                      slice_half_width_m=float(slice_half_width_m),
                      across_half_width_m=float(across_half_width_m),
                      max_ramp_width_m=float(max_ramp_width_m),
                      include_vertical_step=bool(include_vertical_step),
                      min_depth_m=None if min_depth_m is None else float(min_depth_m),
                      max_depth_m=None if max_depth_m is None else float(max_depth_m),
                      refine_curb=bool(refine_curb), validation_mode=validation_mode)
    if spacing_m is not None:                       # even spacing: the depth limits are the only range control
        fit_config["min_depth_m"] = 3.0 if fit_config["min_depth_m"] is None else fit_config["min_depth_m"]
        fit_config["max_depth_m"] = 20.0 if fit_config["max_depth_m"] is None else fit_config["max_depth_m"]
    _validate_fitting_kwargs(fit_config)
    even = spacing_m is not None
    if even and (path is None or not spacing_m > 0):
        raise ValueError("spacing_m needs a positive spacing and path=positions.drive_path(poses)")
    candidate_num = candidate_budget(candidate_num, fit_config["refine_curb"], validation_mode)
    if fit_config["refine_curb"]:
        fit_config["max_ramp_width_m"] = 0.0
    estimator_kwargs = {k: v for k, v in fit_config.items() if k not in _PIPELINE_ONLY_OPTIONS}
    minimum, maximum = fit_config["min_depth_m"], fit_config["max_depth_m"]
    z, idx = fr["z"], fr["idx"]
    ground_visible, in_range, eligible_ground = positions.classify_ground(fr, road_id, sidewalk_id, minimum, maximum)
    if not eligible_ground.any():
        return []
    if even:
        sites = positions.even_spacing_sites(
            fr, path, spacing=spacing_m, offset=spacing_offset_m, min_depth=minimum, max_depth=maximum,
            band_halfwidth=fit_config["band_halfwidth"], road_id=road_id, sidewalk_id=sidewalk_id)
        target_depths = [site["depth"] for site in sites]
    else:
        target_depths = positions.depth_targets(z, eligible_ground, n)

    rgb_context = None
    if fit_config["refine_curb"]:
        rgb_context = rgb_refinement.prepare_rgb_context(
            fr["img_path"], lidar_uvz=(fr["u"], fr["v"], fr["z"]))
        if tuple(rgb_context["shape"]) != (fr["H"], fr["W"]):
            raise ValueError("RGB image dimensions do not match camera calibration; "
                             "use the original calibrated image for --refine-curb")

    world_to_camera = np.linalg.inv(np.asarray(fr["cam_to_world"], float))
    out = []
    for i, target in enumerate(target_depths, start=1):
        if even:
            site = sites[i - 1]
            site["sampling"].update(requested_depth_bands=None, effective_depth_bands=len(target_depths))
        else:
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
            side = boundary_fit.get_curb_side(result, fr["cam_to_world"], fr["proj_matrix"])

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


# ----------------------------------------------------------------------------- re-exports (old names)
# flake8: noqa: F401
from slice_computation.config import (BALANCED_ACCEPTANCE_POLICY, _require_balanced,
                                      add_fitting_arguments, fitting_kwargs)
from slice_computation.measure import supported_rgb_evidence as _supported_rgb_evidence
from slice_computation.points import DEFAULT_SEQ, DEFAULT_SPLIT, load_frame, visible_mask
from slice_computation.points import camera_side as _camera_side
from slice_computation.positions import depth_in_range as _depth_in_range
from slice_computation.slices_io import (retire_stale_frame_output, retire_stale_output, save_candidate_report,
                                         save_frame, slices_filename)