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
from scipy.ndimage import minimum_filter

import analyze_boundary
import curb_candidate_quality
import curb_rgb_edges
import curb_surface_fit
import data_loader
import results_io

# defaults (same values as the notebook)
DEFAULT_SEQ = "2013_05_28_drive_0000_sync"
DEFAULT_SPLIT = "train"
ROAD_ID = 7
SIDEWALK_ID = 8
BALANCED_ACCEPTANCE_POLICY = "geometry_and_rgb_balanced_v3"
DEFAULT_ACROSS_HALF_WIDTH_M = 3.0
_PIPELINE_ONLY_OPTIONS = {"band_halfwidth", "min_depth_m", "max_depth_m", "refine_curb", "validation_mode"}


def _require_balanced(mode):
    """Retain old keyword calls without accepting a second validation policy."""
    if mode != "balanced":
        raise ValueError("Only balanced validation is supported; omit validation_mode "
                         "or use validation_mode='balanced'")


def add_fitting_arguments(parser):
    """Share the vertical-height workflow between the compute/check tools."""
    parser.add_argument("--min-depth", type=float, default=None,
                        help="minimum curb-candidate camera depth in metres (inclusive; default: no limit)")
    parser.add_argument("--max-depth", type=float, default=None,
                        help="maximum curb-candidate camera depth in metres (inclusive; default: no limit)")
    parser.add_argument("--band-halfwidth", type=float, default=2.0,
                        help="camera-depth band half-width in metres (default: 2)")
    parser.add_argument("--window-width", type=float, default=6.0,
                        help="XY context window full width in metres (default: 6)")
    parser.add_argument("--slice-half-width", type=float, default=0.5,
                        help="along-curb slice half-width in metres (default: 0.5; total 1 m)")
    parser.add_argument("--refine-curb", action="store_true",
                        help="refit interior road/sidewalk surfaces, validate the RGB boundary, and reject "
                             "unsupported candidates using balanced validation; may make a small height "
                             "correction (default: off)")
    # Existing compute/check entry points read this field; it is fixed metadata,
    # not a command-line selector. This preserves their local settings/defaults.
    parser.set_defaults(validation_mode="balanced")
    note = ("Fits use a vertical step. Across-curb support is fixed internally at +/-3 m; "
            "the visible curb ribbon is not the full support area. Use --slice-half-width "
            "to change the amount of curb pooled along its length. --refine-curb always "
            "uses balanced validation. Omit it for a geometry-only baseline.")
    parser.epilog = (parser.epilog + "\n\n" if parser.epilog else "") + note


def _validate_fitting_kwargs(config):
    _require_balanced(config.get("validation_mode", "balanced"))
    band = config["band_halfwidth"]
    if not np.isfinite(band) or band <= 0:
        raise ValueError("band_halfwidth must be finite and greater than zero")
    minimum, maximum = config.get("min_depth_m"), config.get("max_depth_m")
    if minimum is not None and (not np.isfinite(minimum) or minimum < 0):
        raise ValueError("min_depth_m must be finite and nonnegative")
    if maximum is not None and (not np.isfinite(maximum) or maximum <= 0):
        raise ValueError("max_depth_m must be finite and greater than zero")
    if minimum is not None and maximum is not None and minimum >= maximum:
        raise ValueError("min_depth_m must be smaller than max_depth_m")
    if config.get("refine_curb") and not config["include_vertical_step"]:
        raise ValueError("refine_curb=True requires include_vertical_step=True for a vertical facade")
    analyze_boundary.validate_fit_parameters(
        **{k: v for k, v in config.items() if k not in _PIPELINE_ONLY_OPTIONS})


def fitting_kwargs(args):
    """Translate shared CLI controls into the fixed vertical fitting configuration."""
    _require_balanced(getattr(args, "validation_mode", "balanced"))
    config = dict(band_halfwidth=args.band_halfwidth, window_width=args.window_width,
                  slice_half_width_m=args.slice_half_width,
                  across_half_width_m=DEFAULT_ACROSS_HALF_WIDTH_M,
                  max_ramp_width_m=0.0, include_vertical_step=True,
                  min_depth_m=args.min_depth, max_depth_m=args.max_depth,
                  refine_curb=args.refine_curb, validation_mode="balanced")
    _validate_fitting_kwargs(config)
    return config


def acceptance_policy(config):
    _require_balanced(config.get("validation_mode", "balanced"))
    if not config.get("refine_curb"):
        return "geometry_only"
    return BALANCED_ACCEPTANCE_POLICY


def candidate_budget(candidate_num, refine_curb=False, validation_mode="balanced"):
    """Use 12 proposals for refinement, or 5 for the geometry-only baseline."""
    _require_balanced(validation_mode)
    if candidate_num is None:
        return 12 if refine_curb else 5
    if isinstance(candidate_num, bool) or not isinstance(candidate_num, (int, np.integer)) or candidate_num <= 0:
        raise ValueError("candidate_num must be a positive integer")
    return int(candidate_num)


def _supported_rgb_evidence(edge, mode="balanced"):
    if mode != "balanced" or edge.get("validation_method") != "normal_gradient_profile_balanced_v1":
        return False
    if (edge.get("validated") is True and edge.get("decision") == "accepted"
            and edge.get("status") == "accepted"):
        return True
    return (edge.get("image_boundary_supported") is True
            and edge.get("evidence_tier") == "boundary_only"
            and edge.get("decision") == "boundary_supported"
            and edge.get("status") == "boundary_supported")


def _depth_in_range(z, min_depth_m=None, max_depth_m=None):
    """Inclusive limits on forward camera depth, not world height or radial range."""
    z = np.asarray(z, dtype=float)
    inside = np.isfinite(z)
    if min_depth_m is not None:
        inside &= z >= min_depth_m
    if max_depth_m is not None:
        inside &= z <= max_depth_m
    return inside


def _camera_side(point_xyz, world_to_camera):
    camera_x = np.asarray(point_xyz) @ world_to_camera[0, :3] + world_to_camera[0, 3]
    return "left" if camera_x < 0 else "right"


def visible_mask(u, v, z, W, H, k=5, tol=0.7):
    """Keep points that are not hidden behind a closer point (z-buffer with a k x k min filter)."""
    depth = np.full((H, W), np.inf)
    u_i, v_i = u.astype(int), v.astype(int)
    order = np.argsort(-z)
    depth[v_i[order], u_i[order]] = z[order]
    local_min = minimum_filter(depth, size=k)
    return z <= local_min[v_i, u_i] + tol


def load_frame(root, seq=DEFAULT_SEQ, split=DEFAULT_SPLIT, cam_id=0, frame=250):
    """Load the static cloud, pose, calibration and image path for one frame, and project.

    Returns a dict with the cloud, the visible points (u, v, z, idx), the camera and the image path.
    """
    root = Path(root)
    proj_matrix, W, H = data_loader.load_perspective_calibration(root, cam_id)
    poses = data_loader.load_cam0_to_world(root, seq)
    if frame not in poses:
        raise KeyError(f"frame {frame} has no pose in cam0_to_world.txt")
    cam_to_world = poses[frame]
    chunks = data_loader.list_static_chunks(root, split, seq)
    cloud = data_loader.load_cloud_for_frame(chunks, frame)
    u, v, z, idx = data_loader.project(cloud["xyz"], cam_to_world, proj_matrix, W, H)
    vis = visible_mask(u, v, z, W, H)
    return dict(cloud=cloud, u=u[vis], v=v[vis], z=z[vis], idx=idx[vis],
                cam_to_world=cam_to_world, proj_matrix=proj_matrix.astype(float), W=W, H=H,
                img_path=data_loader.get_img_path(root, seq, cam_id, frame),
                frame=frame, seq=seq, cam_id=cam_id)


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
    cloud, z, idx = fr["cloud"], fr["z"], fr["idx"]
    ground_visible = np.isin(cloud["semantic"][idx], [road_id, sidewalk_id])
    in_range = _depth_in_range(z, minimum, maximum)
    eligible_ground = ground_visible & in_range
    if not eligible_ground.any():
        return []
    target_depths = np.linspace(*np.percentile(z[eligible_ground], [10, 90]), int(n))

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
        band = ground_visible & (np.abs(z - target) <= fit_config["band_halfwidth"])
        depth_cloud = {k: val[idx[band]] for k, val in cloud.items()}
        candidate_band = band & in_range
        candidate_cloud = {k: val[idx[candidate_band]] for k, val in cloud.items()}
        band_seed = None if seed is None else seed + i
        if fit_config["refine_curb"]:
            anchors, sampling = analyze_boundary.balanced_boundary_candidates(
                candidate_cloud, road_id, sidewalk_id, fr["cam_to_world"], n=candidate_num,
                seed=band_seed, slice_half_width_m=fit_config["slice_half_width_m"])
        else:
            anchors = analyze_boundary.boundary_candidates(
                candidate_cloud, road_id, sidewalk_id, n=candidate_num, seed=band_seed)
            sampling = dict(method="legacy_random_spacing", min_spacing_m=5.0,
                            budget=candidate_num, proposed=len(anchors))
        sampling.update(selection_policy="independent_depth_bands_first_valid",
                        requested_depth_bands=int(n), effective_depth_bands=len(target_depths))
        result, anchor_used = None, None
        actual_depth = accepted_camera_side = None
        attempts = []
        for candidate_index, anchor in enumerate(anchors, start=1):
            # Preserve the evidence behind rejected proposals as well as the final choice.
            attempt = dict(candidate_index=candidate_index,
                           anchor_xy=np.asarray(anchor, float).tolist(),
                           decision="unverified", stage="initial_fit", reason="no_initial_fit")
            attempts.append(attempt)
            if sampling.get("camera_sides"):
                attempt["camera_side"] = sampling["camera_sides"][candidate_index - 1]
            cand = analyze_boundary.boundary_estimator(
                depth_cloud, anchor, road_id, sidewalk_id, **estimator_kwargs)
            if cand is not None:
                attempt["initial_height_cm"] = float(cand["step_cm"])
                attempt["height_cm"] = float(cand["step_cm"])
                if fit_config["refine_curb"]:
                    cand = curb_surface_fit.refine_vertical_surfaces(cand, road_id, sidewalk_id)
                    if cand is None:
                        attempt.update(stage="interior_fit", reason="insufficient_reliable_surface_support")
                        continue
                    attempt["height_cm"] = float(cand["step_cm"])
                    attempt["fitted_anchor_xyz"] = results_io.fitted_anchor_xyz(cand).tolist()
                    quality = curb_candidate_quality.assess_curb_candidate(cand, mode=validation_mode)
                    cand["refinement"]["initial_candidate_quality"] = quality
                    cand["refinement"]["candidate_quality"] = quality
                    attempt["initial_candidate_quality"] = quality
                    attempt["candidate_quality"] = quality
                    if quality.get("accepted") is not True:
                        attempt.update(stage="geometry_validation",
                                       reason=quality.get("reason", "unsupported_step"))
                        continue
                    cand["refinement"]["slice_half_width_m"] = fit_config["slice_half_width_m"]
                    cand = curb_rgb_edges.refine_top_edge(
                        cand, rgb_context, fr["cam_to_world"], fr["proj_matrix"],
                        validation_mode=validation_mode)
                    edge = cand.get("refinement", {}).get("rgb_edge", {})
                    attempt["rgb_edge"] = edge
                    attempt["height_cm"] = float(cand["step_cm"])
                    attempt["fitted_anchor_xyz"] = results_io.fitted_anchor_xyz(cand).tolist()
                    if not _supported_rgb_evidence(edge, validation_mode):
                        decision = edge.get("decision", "unverified")
                        attempt.update(stage="rgb_validation",
                                       decision=decision if decision in ("rejected", "unverified") else "unverified",
                                       reason=edge.get("reason", "rgb_validation_missing"))
                        continue
                    # A validated image correction still has to agree with the
                    # observed surfaces. Save quality for the actual exported height.
                    final_quality = curb_candidate_quality.assess_curb_candidate(cand, mode=validation_mode)
                    cand["refinement"]["candidate_quality"] = final_quality
                    attempt["candidate_quality"] = final_quality
                    if final_quality.get("accepted") is not True:
                        attempt.update(stage="final_geometry_validation", decision="unverified",
                                       reason=final_quality.get("reason", "unsupported_corrected_height"))
                        continue
                    raised = (bool(final_quality.get("step_evidence", final_quality.get("accepted")))
                              and edge.get("validated") is True)
                    tier = "raised_curb" if raised else "boundary_height"
                    cand["refinement"]["selection"] = dict(
                        mode=validation_mode, evidence_tier=tier,
                        image_boundary_supported=True,
                        height_discontinuity_resolved=bool(raised),
                        negative_height_unresolved=bool(final_quality.get("negative_height_unresolved", False)),
                    )
                    attempt["evidence_tier"] = tier
                fitted_xyz = results_io.fitted_anchor_xyz(cand)
                if not np.isfinite(fitted_xyz).all():
                    attempt.pop("fitted_anchor_xyz", None)
                    attempt.update(stage="depth_limit", decision="rejected",
                                   fitted_camera_depth_m=None,
                                   reason="invalid_fitted_position")
                    continue
                fitted_depth = float(results_io.camera_depths(
                    np.asarray(fitted_xyz)[None, :], fr["cam_to_world"], fr["proj_matrix"])[0])
                attempt["fitted_anchor_xyz"] = fitted_xyz.tolist()
                attempt["fitted_camera_depth_m"] = fitted_depth if np.isfinite(fitted_depth) else None
                if not _depth_in_range(fitted_depth, minimum, maximum) or fitted_depth <= 0:
                    attempt.update(stage="depth_limit", decision="rejected",
                                   reason="final_curb_outside_depth_limits")
                    continue
                fitted_side = _camera_side(fitted_xyz, world_to_camera)
                attempt["fitted_camera_side"] = fitted_side
                attempt.update(stage="rgb_validation" if fit_config["refine_curb"] else "initial_fit",
                               decision="accepted", reason=attempt.get("evidence_tier", "validated_top_edge")
                               if fit_config["refine_curb"] else "geometry_fit_only")
                result, anchor_used = cand, anchor
                actual_depth, accepted_camera_side = fitted_depth, fitted_side
                break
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
