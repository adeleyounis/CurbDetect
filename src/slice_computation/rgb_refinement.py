"""RGB evidence for a LiDAR-anchored curb or known road/sidewalk boundary.

The curb station and road surface stay fixed. Only the sidewalk intercept may
move, within a small interval supported by the sidewalk's LiDAR residuals.
The balanced policy distinguishes a resolved raised top from a visible
boundary whose facade is unresolved, without claiming a height jump.
Image gradients never supply metres or erase the signed LiDAR measurement.
An isolated shadow can still resemble a physical edge: this conservative image
test supplies supporting evidence, not independent ground-truth measurements.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter, sobel
from slice_computation.surface_fit import with_vertical_surfaces

VALIDATION_METHOD = "normal_gradient_profile_balanced_v1"
BALANCED_VALIDATION_METHOD = VALIDATION_METHOD  # Compatibility name for saved-policy consumers.


# Thresholds of the profile check. The defaults are the values used for every earlier run; configure_rules() can relax them
# (command-line --rgb-* options). When they differ from the defaults each attempt also records what the default rules say.
DEFAULT_RGB_RULES = dict(
    contrast=0.012,            # peak - flank must be at least this ...
    ratio=2.0, ratio_add=0.003,  # ... and peak >= ratio * flank + ratio_add   (both together = "no_local_edge_contrast")
    rival_frac=0.65,           # a rival edge >= max(rival_floor, rival_frac * peak) makes the top ambiguous
    rival_floor=0.015,
    rival_min_offset=2.5,      # rivals closer than this many px to the peak are the same edge, not a rival
    rival_corridor_px=1.5,     # px around the predicted curb base that are ignored when looking for rivals
)
RGB_RULES = dict(DEFAULT_RGB_RULES)


def configure_rules(**changes):
    """Override thresholds for this process (None = keep the current value). Returns the rules now in force."""
    unknown = set(changes) - set(DEFAULT_RGB_RULES)
    if unknown:
        raise ValueError(f"unknown RGB rule(s): {sorted(unknown)}")
    for key, value in changes.items():
        if value is not None:
            RGB_RULES[key] = float(value)
    return dict(RGB_RULES)


def rules_are_default():
    return RGB_RULES == DEFAULT_RGB_RULES


def _require_balanced(validation_mode):
    if validation_mode != "balanced":
        raise ValueError("Only balanced RGB validation is supported; validation_mode must be 'balanced'")


def prepare_rgb_context(image_or_path, *, lidar_uvz=None):
    """Cache smoothed grayscale/Sobel arrays once per frame, in [0, 1] units.

    ``lidar_uvz`` is optionally a tuple of projected (u, v, camera_depth)
    arrays. Its depth buffer can reject edges hidden by closer LiDAR returns.
    Missing image files raise normally so callers can report a frame error.
    """
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as image:
            gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    elif isinstance(image_or_path, Image.Image):
        gray = np.asarray(image_or_path.convert("L"), dtype=np.float32) / 255.0
    else:
        raise TypeError("image_or_path must be a PIL image or image path")
    gray = gaussian_filter(gray, sigma=1.0, mode="reflect")
    gx = sobel(gray, axis=1, mode="reflect") / 8.0
    gy = sobel(gray, axis=0, mode="reflect") / 8.0
    height, width = gray.shape
    depth_buffer = None
    if lidar_uvz is not None:
        u, v, depth = (np.asarray(a, dtype=float).reshape(-1) for a in lidar_uvz)
        if not (u.shape == v.shape == depth.shape):
            raise ValueError("lidar_uvz arrays must have matching lengths")
        valid = (np.isfinite(u) & np.isfinite(v) & np.isfinite(depth) & (depth > 0)
                 & (u >= 0) & (u < width - 0.5) & (v >= 0) & (v < height - 0.5))
        depth_buffer = np.full(gray.shape, np.inf, dtype=np.float32)
        np.minimum.at(depth_buffer,
                      (np.rint(v[valid]).astype(int), np.rint(u[valid]).astype(int)),
                      depth[valid])
        depth_buffer = minimum_filter(depth_buffer, size=3, mode="constant", cval=np.inf)
    for array in (gray, gx, gy, depth_buffer):
        if array is not None:
            array.setflags(write=False)
    return dict(shape=(height, width), gray=gray, gx=gx, gy=gy,
                depth_buffer=depth_buffer)


def project_world_points(xyz, cam_to_world, proj_matrix):
    """Project with the same world-to-camera convention as data_loader.project.

    Return (uv, depth, valid). Behind-camera/nonfinite points have NaN UVs.
    A 3x4 matrix is required, including its stereo translation when present.
    """
    xyz = np.asarray(xyz, dtype=float)
    pose, projection = np.asarray(cam_to_world, float), np.asarray(proj_matrix, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape (N, 3)")
    if pose.shape != (4, 4) or projection.shape != (3, 4):
        raise ValueError("expected a 4x4 camera pose and 3x4 projection matrix")
    if not (np.isfinite(pose).all() and np.isfinite(projection).all()):
        raise ValueError("camera matrices must be finite")
    world_to_cam = np.linalg.inv(pose)
    camera_xyz = xyz @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]
    uvw = camera_xyz @ projection[:, :3].T + projection[:, 3]
    depth = uvw[:, 2]
    valid = np.isfinite(uvw).all(axis=1) & (depth > 1e-6)
    uv = np.full((len(xyz), 2), np.nan)
    uv[valid] = uvw[valid, :2] / depth[valid, None]
    return uv, depth, valid


def _edge_samples(context, uv, depth, valid, *, validation_mode="balanced", stats=None):
    """Sample distinct image locations, with explicit visibility/support scope.

    A physical strip shorter than 4px supplies only a local
    tangent and station. Its 12px image neighbourhood can support a boundary,
    never a resolved raised top or a metric height correction. Depth checks
    remain attached to the actual projected strip; extended pixels have no
    invented constant-depth observations.
    """
    _require_balanced(validation_mode)
    height, width = context["shape"]
    valid = (valid & (uv[:, 0] >= 2) & (uv[:, 0] < width - 2)
             & (uv[:, 1] >= 2) & (uv[:, 1] < height - 2))
    known_count = occluded_count = 0
    buffer = context["depth_buffer"]
    if buffer is not None and valid.any():
        indices = np.flatnonzero(valid)
        pixels = np.rint(uv[indices]).astype(int)
        observed = buffer[pixels[:, 1], pixels[:, 0]]
        known = np.isfinite(observed)
        hidden = known & (depth[indices] > observed + np.maximum(0.15, 0.01 * depth[indices]))
        known_count, occluded_count = int(known.sum()), int(hidden.sum())
        if stats is not None:     # measurement only: how much nearer the depth map is than the curb, per hidden point
            stats["hidden_excess_m"] = (depth[indices][hidden] - observed[hidden]).tolist()
            stats["hidden_tolerance_m"] = np.maximum(0.15, 0.01 * depth[indices][hidden]).tolist()
        valid[indices[hidden]] = False
    center_index = len(uv) // 2
    if not valid[center_index]:
        return None, known_count, occluded_count
    if valid.sum() < 4:
        return None, known_count, occluded_count
    indices = np.flatnonzero(valid)
    visible_uv = uv[valid]
    tangent = visible_uv[-1] - visible_uv[0]
    length = np.linalg.norm(tangent)
    if length < 1e-4:
        return None, known_count, occluded_count
    normal = np.array([-tangent[1], tangent[0]]) / length
    extended = length < 4.0
    if extended:
        visible_uv = uv[center_index] + np.linspace(-6.0, 6.0, 17)[:, None] * tangent / length
        inside = ((visible_uv[:, 0] >= 2) & (visible_uv[:, 0] < width - 2)
                  & (visible_uv[:, 1] >= 2) & (visible_uv[:, 1] < height - 2))
        visible_uv = visible_uv[inside]
        indices = np.full(len(visible_uv), center_index, dtype=int)
    # Repeated subpixel samples cannot count as independent edge coverage.
    _, distinct = np.unique(np.rint(visible_uv).astype(int), axis=0, return_index=True)
    distinct = np.sort(distinct)
    visible_uv, indices = visible_uv[distinct], indices[distinct]
    if len(visible_uv) < 4:
        return None, known_count, occluded_count
    gradients = np.column_stack([
        map_coordinates(context[key], [visible_uv[:, 1], visible_uv[:, 0]],
                        order=1, mode="nearest")
        for key in ("gx", "gy")
    ])
    perpendicular = gradients @ normal
    magnitude = np.linalg.norm(gradients, axis=1)
    score = float(np.median(np.abs(perpendicular)))
    coherence = float(max(np.mean(perpendicular > 0), np.mean(perpendicular < 0)))
    alignment = float(np.median(np.abs(perpendicular) / np.maximum(magnitude, 1e-8)))
    return dict(score=score, coherence=coherence, alignment=alignment, normal=normal,
                sample_count=int(len(visible_uv)), uv=visible_uv, indices=indices,
                physical_uv=uv[valid], source_center_uv=uv[center_index],
                center_index=center_index, physical_projected_length_px=float(length),
                rgb_support_extended=extended,
                extended_support_depth_verified=False if extended else None,
                visibility_scope="station_and_projected_lidar_support" if extended else "projected_lidar_support",
                distinct_pixel_count=int(len(np.unique(np.rint(visible_uv).astype(int), axis=0)))), known_count, occluded_count


def _validate_edge_profile(context, sample, bottom_uv, *, validation_mode="balanced", rules=None):
    """Require a coherent local gradient peak at the projected top, not a slope.

    Image-normal offsets are only an evidence profile, never converted directly
    into a metric height. The predicted bottom is excluded from competing-top
    checks; other nearby parallel edges make the evidence ambiguous.
    """
    _require_balanced(validation_mode)
    R = RGB_RULES if rules is None else rules
    minimum_samples = 4
    coherence_threshold = 2 / 3
    offsets = np.arange(-7.0, 7.01, 0.5)
    normal = sample["normal"]
    uv = sample["uv"]
    coordinates = uv[:, None, :] + offsets[None, :, None] * normal
    height, width = context["shape"]
    complete = ((coordinates[:, :, 0] >= 1) & (coordinates[:, :, 0] < width - 1)
                & (coordinates[:, :, 1] >= 1) & (coordinates[:, :, 1] < height - 1)).all(axis=1)
    if complete.sum() < minimum_samples:
        return dict(decision="unverified", reason="edge_profile_out_of_view",
                    projected_top_uv=sample["physical_uv"].tolist(), image_support_uv=uv.tolist())
    uv, coordinates = uv[complete], coordinates[complete]
    if sample["rgb_support_extended"]:
        # This is only an image offset used to identify the predicted bottom.
        # It does not assign a depth or a height to the extended pixels.
        bottom_delta = bottom_uv[sample["center_index"]] - sample["source_center_uv"]
        base_uv = uv + bottom_delta
    else:
        base_uv = bottom_uv[sample["indices"]][complete]
    gradients = np.stack([
        map_coordinates(context[key], [coordinates[:, :, 1], coordinates[:, :, 0]],
                        order=1, mode="nearest")
        for key in ("gx", "gy")
    ], axis=-1)
    perpendicular = gradients @ normal
    absolute = np.abs(perpendicular)
    strengths = np.median(absolute, axis=0)
    mean_strengths = np.mean(absolute, axis=0)
    evidence = dict(
        projected_top_uv=sample["physical_uv"].tolist(), image_support_uv=uv.tolist(),
        profile_offsets_px=offsets.tolist(),
        profile_mean_gradients=mean_strengths.tolist(),
        profile_median_gradients=strengths.tolist(), sample_count=int(len(uv)),
        distinct_pixel_count=int(len(np.unique(np.rint(uv).astype(int), axis=0))),
        rgb_support_extended=bool(sample["rgb_support_extended"]),
        extended_support_depth_verified=sample["extended_support_depth_verified"],
        visibility_scope=sample["visibility_scope"],
        physical_projected_length_px=sample["physical_projected_length_px"],
    )

    def verdict(decision, reason, **details):
        return dict(decision=decision, reason=reason, **evidence, **details)

    # A coherent gradient with no local maximum may just be broad illumination.
    local_maximum = np.r_[False, (strengths[1:-1] >= strengths[:-2])
                         & (strengths[1:-1] >= strengths[2:]), False]
    near = np.abs(offsets) <= 2.0
    peaks = np.flatnonzero(local_maximum & near)
    if np.max(strengths[near]) < 0.015:
        return verdict("rejected", "weak_or_incoherent_edge")
    if len(peaks) == 0:
        return verdict("rejected", "edge_not_at_projected_top")
    peak_index = int(peaks[np.argmax(strengths[peaks])])
    peak = float(strengths[peak_index])
    peak_offset = float(offsets[peak_index])
    peak_values = perpendicular[:, peak_index]
    magnitude = np.linalg.norm(gradients[:, peak_index], axis=1)
    direction = 1.0 if np.median(peak_values) >= 0 else -1.0
    aligned = np.abs(peak_values) / np.maximum(magnitude, 1e-8)
    coherent = (peak_values * direction >= 0.015) & (aligned >= 0.65)
    coverage = float(np.mean(coherent))
    alignment = float(np.median(aligned))
    evidence.update(peak_gradient=peak, peak_offset_px=peak_offset,
                    coherent_fraction=coverage, gradient_alignment=alignment)
    if coverage < coherence_threshold or alignment < 0.7:
        return verdict("rejected", "weak_or_incoherent_edge")

    bottom_offset = float(np.median((base_uv - uv) @ normal))
    bottom_corridor = np.abs(offsets - bottom_offset) <= 1.5
    flank = ((np.abs(offsets - peak_offset) >= 3.0)
             & (np.abs(offsets - peak_offset) <= 5.0) & ~bottom_corridor)
    if flank.sum() < 3:
        return verdict("unverified", "edge_contrast_underresolved")
    flank_level = float(np.median(strengths[flank]))
    peak_contrast = peak - flank_level
    evidence.update(peak_contrast=peak_contrast, flank_gradient=flank_level)
    if peak_contrast < R["contrast"] or peak < R["ratio"] * flank_level + R["ratio_add"]:
        return verdict("rejected", "no_local_edge_contrast")

    # Rival parallel edges are checked even when no metric correction is allowed.
    competing = (np.abs(offsets - peak_offset) >= R["rival_min_offset"]) & (np.abs(offsets - bottom_offset) > R["rival_corridor_px"])
    rival = float(np.max(strengths[competing])) if competing.any() else 0.0
    evidence["competing_gradient"] = rival
    if rival >= max(R["rival_floor"], R["rival_frac"] * peak):
        return verdict("rejected", "ambiguous_parallel_edges")

    # The contrast must repeat along the edge, rather than occur at a few pixels.
    before = uv + (peak_offset - 2.0) * normal
    after = uv + (peak_offset + 2.0) * normal
    intensities = [map_coordinates(context["gray"], [points[:, 1], points[:, 0]],
                                  order=1, mode="nearest") for points in (before, after)]
    contrast = (intensities[1] - intensities[0]) * direction
    evidence["intensity_contrast"] = float(np.median(contrast))
    if np.mean(contrast >= 0.05) < coherence_threshold:
        return verdict("rejected", "weak_or_incoherent_edge")
    return verdict("accepted", "top_edge_validated")


def refine_top_edge(res, rgb_context, cam_to_world, proj_matrix, *, validation_mode="balanced"):
    """Validate the top in RGB, optionally apply a bounded height correction.

    ``validated`` means a resolved raised top. ``image_boundary_supported``
    and ``boundary_only`` additionally report visible low/flat boundaries or
    image support extending beyond an underresolved physical strip. These
    outputs never assert a raised facade. The balanced policy does not accept
    blank images or convert image alignment offsets into unconstrained metric
    corrections. The retained validation_mode keyword accepts only "balanced".
    """
    _require_balanced(validation_mode)
    out = deepcopy(res)
    refinement = out.setdefault("refinement", {})
    try:
        raw_height = float(np.asarray(res["fit"]["beta"])[2])
        raw_height = raw_height if np.isfinite(raw_height) else None
    except (KeyError, TypeError, ValueError, IndexError):
        raw_height = None
    diagnostics = dict(status="unverified", decision="unverified", validated=False,
                       image_boundary_supported=False, evidence_tier="none",
                       height_discontinuity_resolved=False, validation_mode=validation_mode,
                       validation_method=VALIDATION_METHOD,
                       reason="not_evaluated",
                       raw_signed_height_m=raw_height, delta_height_m=0.0,
                       correction_reason="not_evaluated",
                       occlusion_checked=rgb_context.get("depth_buffer") is not None)
    refinement["rgb_edge"] = diagnostics

    def finish(decision, reason, **details):
        diagnostics.update(status=decision, decision=decision, validated=decision == "accepted",
                           image_boundary_supported=decision in ("accepted", "boundary_supported"),
                           evidence_tier="raised_top" if decision == "accepted" else
                           "boundary_only" if decision == "boundary_supported" else "none",
                           height_discontinuity_resolved=decision == "accepted",
                           reason=reason, **details)
        return out

    if refinement.get("status") != "accepted":
        return finish("unverified", "geometry_not_accepted")
    try:
        fit = res["fit"]
        c, beta = float(fit["c"]), np.asarray(fit["beta"], float)
        road = np.asarray(refinement["road_line"], float)
        sidewalk = np.asarray(refinement["sidewalk_line"], float)
        support = np.asarray(refinement["sidewalk_support_indices"], dtype=int)
        positions, elevations = np.asarray(res["pts"], float), np.asarray(res["z"], float)
        mean, across = np.asarray(res["mean"], float), np.asarray(res["normal"], float)
    except (KeyError, TypeError, ValueError):
        return finish("unverified", "missing_geometry_support")
    if (beta.shape != (5,) or road.shape != (2,) or sidewalk.shape != (2,)
            or mean.shape != (2,) or across.shape != (2,)
            or not np.isfinite(np.r_[c, beta, road, sidewalk, mean, across]).all()
            or float(fit["width"]) != 0):
        return finish("unverified", "invalid_vertical_geometry")
    if len(support) < 8 or np.any(support < 0) or np.any(support >= len(elevations)):
        return finish("unverified", "insufficient_sidewalk_support")
    residuals = elevations[support] - (sidewalk[0] * positions[support] + sidewalk[1])
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < 8:
        return finish("unverified", "insufficient_sidewalk_support")
    sigma = float(1.4826 * np.median(np.abs(residuals - np.median(residuals))))
    limit = min(0.025, 0.2 * max(0.0, beta[2]), 1.5 * sigma)
    diagnostics.update(search_half_height_m=float(limit), sidewalk_sigma_m=sigma)
    normal_length = np.linalg.norm(across)
    if normal_length < 1e-6:
        return finish("unverified", "invalid_vertical_geometry")
    across = across / normal_length
    tangent = np.array([-across[1], across[0]])
    half_length = min(0.4, 0.8 * float(refinement.get("slice_half_width_m", 0.25)))
    if not np.isfinite(half_length) or half_length <= 0:
        return finish("unverified", "invalid_slice_support")
    along = np.linspace(-half_length, half_length, 17)
    xy = mean + c * across + along[:, None] * tangent
    top_z, bottom_z = float(sidewalk @ [c, 1.0]), float(road @ [c, 1.0])

    def project_height(height):
        return project_world_points(np.column_stack([xy, np.full(len(xy), height)]),
                                    cam_to_world, proj_matrix)

    try:
        original_uv, original_depth, original_valid = project_height(top_z)
        base_uv, _, base_valid = project_height(bottom_z)
        occlusion_stats = {}
        original, known, hidden = _edge_samples(rgb_context, original_uv,
                                               original_depth, original_valid,
                                               validation_mode=validation_mode, stats=occlusion_stats)
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return finish("unverified", "invalid_projection")
    diagnostics.update(depth_sample_count=known, occluded_sample_count=hidden)
    if occlusion_stats.get("hidden_excess_m"):
        excess = np.asarray(occlusion_stats["hidden_excess_m"], float)
        diagnostics.update(occluded_excess_median_m=float(np.median(excess)), occluded_excess_max_m=float(excess.max()),
                           occluded_tolerance_m=float(np.median(occlusion_stats["hidden_tolerance_m"])))
    if original_valid.all():
        diagnostics["projected_top_uv"] = original_uv.tolist()
    if original is None:
        if hidden >= 1:
            return finish("unverified", "occluded_edge")
        if original_valid.all() and np.linalg.norm(original_uv[-1] - original_uv[0]) < 8:
            return finish("unverified", "edge_length_underresolved")
        return finish("unverified", "unprojectable_edge")
    if not (original_valid & base_valid).all():
        return finish("unverified", "unprojectable_edge")
    image_normal = original["normal"]
    base_separation = float(np.median(np.abs((original_uv - base_uv) @ image_normal)))
    diagnostics["top_base_separation_px"] = base_separation
    diagnostics.update({key: original[key] for key in (
        "rgb_support_extended", "extended_support_depth_verified", "visibility_scope",
        "physical_projected_length_px", "distinct_pixel_count")})
    facade_resolved = beta[2] > 0 and base_separation >= 4.0 and not original["rgb_support_extended"]
    diagnostics["projected_facade_resolution_sufficient"] = bool(facade_resolved)

    validation = _validate_edge_profile(rgb_context, original, base_uv, validation_mode=validation_mode)
    diagnostics.update({k: v for k, v in validation.items() if k not in ("decision", "reason")})
    if not rules_are_default():       # provenance: the rules used, and what the default rules would have said
        strict = _validate_edge_profile(rgb_context, original, base_uv, validation_mode=validation_mode,
                                        rules=DEFAULT_RGB_RULES)
        diagnostics.update(rgb_rules=dict(RGB_RULES), strict_decision=strict["decision"], strict_reason=strict["reason"])
    diagnostics["original_gradient"] = float(original["score"])
    diagnostics["assessed_height_delta_m"] = 0.0
    if validation["decision"] == "accepted":
        if not facade_resolved:
            return finish("boundary_supported", "image_boundary_supported",
                          correction_reason="boundary_evidence_only_no_metric_adjustment")
        # Image acceptance is independent of whether the metric height can move.
        correction = "lidar_already_precise" if limit < 0.002 else "already_aligned"
        return finish("accepted", "top_edge_validated", correction_reason=correction)
    if validation["decision"] == "unverified":
        return finish("unverified", validation["reason"])
    if validation["reason"] == "ambiguous_parallel_edges":
        return finish("rejected", validation["reason"], correction_reason="ambiguous_image_evidence")
    if not facade_resolved:
        return finish(validation["decision"], validation["reason"],
                      correction_reason="boundary_evidence_only_no_metric_adjustment")
    if limit < 0.002:
        return finish("rejected", validation["reason"], correction_reason="lidar_already_precise")

    deltas = np.linspace(-limit, limit, 41)
    scores = np.full(len(deltas), np.nan)
    offsets = np.zeros(len(deltas))
    samples = []
    base_cost = float(np.median(np.abs(residuals)))
    for i, delta in enumerate(deltas):
        uv, depth, valid = project_height(top_z + delta)
        candidate, _, _ = _edge_samples(rgb_context, uv, depth, valid, validation_mode=validation_mode)
        samples.append(candidate)
        if valid.all():
            offsets[i] = float(np.median((uv - original_uv) @ image_normal))
        if candidate is None or not (valid & base_valid).all():
            continue
        separation = float(np.median(np.abs((uv - base_uv) @ image_normal)))
        if candidate["rgb_support_extended"] or separation < 4.0:
            continue  # A proposed correction cannot promote boundary-only evidence.
        if separation < max(3.0, 0.7 * base_separation):
            continue  # Never use a candidate close to the curb bottom.
        scores[i] = candidate["score"]
    if not np.isfinite(scores).any():
        return finish(validation["decision"], validation["reason"], correction_reason="unprojectable_search")
    if np.ptp(offsets) < 2.0:
        return finish(validation["decision"], validation["reason"], correction_reason="height_search_underresolved")
    best = int(np.nanargmax(scores))
    peak = samples[best]
    diagnostics["search_peak_gradient"] = float(scores[best])
    if scores[best] < 0.015 or peak["coherence"] < 0.8 or peak["alignment"] < 0.8:
        return finish("rejected", validation["reason"], correction_reason="weak_search_evidence")
    candidate_validation = _validate_edge_profile(rgb_context, peak, base_uv, validation_mode=validation_mode)
    diagnostics.update({k: v for k, v in candidate_validation.items() if k not in ("decision", "reason")})
    diagnostics["assessed_height_delta_m"] = float(deltas[best])
    if candidate_validation["decision"] != "accepted":
        return finish(candidate_validation["decision"], candidate_validation["reason"],
                      correction_reason="candidate_not_validated")
    if (best in (0, 1, len(deltas) - 2, len(deltas) - 1)
            or min(abs(offsets[best] - offsets[0]), abs(offsets[best] - offsets[-1])) < 0.6):
        return finish("unverified", "edge_at_search_boundary")
    delta = float(deltas[best])
    if abs(delta) < 0.002 or scores[best] < 1.15 * original["score"] + 0.001:
        return finish("rejected", validation["reason"], correction_reason="insufficient_correction_gain")
    if np.median(np.abs(residuals - delta)) > base_cost + 0.3 * sigma:
        return finish("unverified", "correction_not_supported_by_lidar")


    shifted_sidewalk = sidewalk.copy()
    shifted_sidewalk[1] += delta
    out = surface_fit.with_vertical_surfaces(out, c, road, shifted_sidewalk)
    diagnostics.update(status="accepted", decision="accepted", validated=True,
                       image_boundary_supported=True, evidence_tier="raised_top",
                       height_discontinuity_resolved=True,
                       reason="top_edge_validated", delta_height_m=delta,
                       correction_reason="bounded_height_correction", sample_count=int(peak["sample_count"]))
    out["refinement"]["rgb_edge"] = diagnostics
    return out