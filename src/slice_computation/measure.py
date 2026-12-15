"""
Stage 3 - measure: try the candidate anchors of one band until one gives an accepted fit.

    attempts, result, anchor, depth_m, side = measure_site(fr, site, ...)

Each anchor is one "attempt" that goes through these checks in order, and stops at the first that fails
(the attempt records the stage and the reason, so a rejection is never silent):

    initial_fit              the boundary estimator finds a road/sidewalk step            (all modes)
    interior_fit             refit the interior road and sidewalk surfaces                (--refine-curb)
    geometry_validation      does the signed height have support in the points?           (--refine-curb)
    rgb_validation           is there an image edge where the curb top should be?         (--refine-curb)
    final_geometry_validation  does the image-corrected height still agree with the points? (--refine-curb)
    depth_limit              is the fitted curb inside the --min-depth / --max-depth range? (all modes)

An accepted attempt returns the fit ("result"), the anchor that produced it, its camera depth and side.
"""
import numpy as np

from slice_computation import validation
from slice_computation import boundary_fit
from slice_computation import rgb_refinement
from slice_computation import surface_fit
import results_io
from slice_computation.points import camera_side
from slice_computation.positions import depth_in_range


def supported_rgb_evidence(edge, mode="balanced"):
    if mode != "balanced" or edge.get("validation_method") != "normal_gradient_profile_balanced_v1":
        return False
    if (edge.get("validated") is True and edge.get("decision") == "accepted"
            and edge.get("status") == "accepted"):
        return True
    return (edge.get("image_boundary_supported") is True
            and edge.get("evidence_tier") == "boundary_only"
            and edge.get("decision") == "boundary_supported"
            and edge.get("status") == "boundary_supported")


# ----------------------------------------------------------------------------- the checks
# Each returns the (possibly updated) candidate, or None when it is rejected; `attempt` is updated either way.
def _interior_fit(cand, attempt, road_id, sidewalk_id):
    cand = surface_fit.refine_vertical_surfaces(cand, road_id, sidewalk_id)
    if cand is None:
        attempt.update(stage="interior_fit", reason="insufficient_reliable_surface_support")
        return None
    attempt["height_cm"] = float(cand["step_cm"])
    attempt["fitted_anchor_xyz"] = results_io.fitted_anchor_xyz(cand).tolist()
    return cand


def _geometry_check(cand, attempt, validation_mode):
    quality = validation.assess_curb_candidate(cand, mode=validation_mode)
    cand["refinement"]["initial_candidate_quality"] = quality
    cand["refinement"]["candidate_quality"] = quality
    attempt["initial_candidate_quality"] = quality
    attempt["candidate_quality"] = quality
    if quality.get("accepted") is not True:
        attempt.update(stage="geometry_validation",
                       reason=quality.get("reason", "unsupported_step"))
        return None
    return cand


def _rgb_check(cand, attempt, fr, fit_config, rgb_context, validation_mode):
    cand["refinement"]["slice_half_width_m"] = fit_config["slice_half_width_m"]
    cand = rgb_refinement.refine_top_edge(
        cand, rgb_context, fr["cam_to_world"], fr["proj_matrix"],
        validation_mode=validation_mode)
    edge = cand.get("refinement", {}).get("rgb_edge", {})
    attempt["rgb_edge"] = edge
    attempt["height_cm"] = float(cand["step_cm"])
    attempt["fitted_anchor_xyz"] = results_io.fitted_anchor_xyz(cand).tolist()
    if not supported_rgb_evidence(edge, validation_mode):
        decision = edge.get("decision", "unverified")
        attempt.update(stage="rgb_validation",
                       decision=decision if decision in ("rejected", "unverified") else "unverified",
                       reason=edge.get("reason", "rgb_validation_missing"))
        return None
    return cand


def _final_geometry_check(cand, attempt, validation_mode):
    # A validated image correction still has to agree with the
    # observed surfaces. Save quality for the actual exported height.
    edge = cand.get("refinement", {}).get("rgb_edge", {})
    final_quality = validation.assess_curb_candidate(cand, mode=validation_mode)
    cand["refinement"]["candidate_quality"] = final_quality
    attempt["candidate_quality"] = final_quality
    if final_quality.get("accepted") is not True:
        attempt.update(stage="final_geometry_validation", decision="unverified",
                       reason=final_quality.get("reason", "unsupported_corrected_height"))
        return None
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
    return cand


def _depth_limit_check(cand, attempt, fr, fit_config, world_to_camera):
    """-> (fitted camera depth, camera side), or None when the fitted curb is outside the depth limits."""
    minimum, maximum = fit_config["min_depth_m"], fit_config["max_depth_m"]
    fitted_xyz = results_io.fitted_anchor_xyz(cand)
    if not np.isfinite(fitted_xyz).all():
        attempt.pop("fitted_anchor_xyz", None)
        attempt.update(stage="depth_limit", decision="rejected",
                       fitted_camera_depth_m=None,
                       reason="invalid_fitted_position")
        return None
    fitted_depth = float(results_io.camera_depths(
        np.asarray(fitted_xyz)[None, :], fr["cam_to_world"], fr["proj_matrix"])[0])
    attempt["fitted_anchor_xyz"] = fitted_xyz.tolist()
    attempt["fitted_camera_depth_m"] = fitted_depth if np.isfinite(fitted_depth) else None
    if not depth_in_range(fitted_depth, minimum, maximum) or fitted_depth <= 0:
        attempt.update(stage="depth_limit", decision="rejected",
                       reason="final_curb_outside_depth_limits")
        return None
    fitted_side = camera_side(fitted_xyz, world_to_camera)
    attempt["fitted_camera_side"] = fitted_side
    return fitted_depth, fitted_side


# ----------------------------------------------------------------------------- one anchor, one band
def evaluate_candidate(fr, anchor, candidate_index, site, road_id, sidewalk_id, fit_config, estimator_kwargs,
                       rgb_context, world_to_camera, validation_mode):
    """Run one anchor through the checks. Returns (attempt, accepted); accepted is None, or
    dict(cand=fit, depth=fitted camera depth, side=camera side)."""
    sampling = site["sampling"]
    # Preserve the evidence behind rejected proposals as well as the final choice.
    attempt = dict(candidate_index=candidate_index,
                   anchor_xy=np.asarray(anchor, float).tolist(),
                   decision="unverified", stage="initial_fit", reason="no_initial_fit")
    if sampling.get("camera_sides"):
        attempt["camera_side"] = sampling["camera_sides"][candidate_index - 1]
    cand = boundary_fit.boundary_estimator(
        site["depth_cloud"], anchor, road_id, sidewalk_id, **estimator_kwargs)
    if cand is None:
        return attempt, None
    attempt["initial_height_cm"] = float(cand["step_cm"])
    attempt["height_cm"] = float(cand["step_cm"])
    if fit_config["refine_curb"]:
        cand = _interior_fit(cand, attempt, road_id, sidewalk_id)
        if cand is None:
            return attempt, None
        cand = _geometry_check(cand, attempt, validation_mode)
        if cand is None:
            return attempt, None
        cand = _rgb_check(cand, attempt, fr, fit_config, rgb_context, validation_mode)
        if cand is None:
            return attempt, None
        cand = _final_geometry_check(cand, attempt, validation_mode)
        if cand is None:
            return attempt, None
    depth_and_side = _depth_limit_check(cand, attempt, fr, fit_config, world_to_camera)
    if depth_and_side is None:
        return attempt, None
    fitted_depth, fitted_side = depth_and_side
    attempt.update(stage="rgb_validation" if fit_config["refine_curb"] else "initial_fit",
                   decision="accepted", reason=attempt.get("evidence_tier", "validated_top_edge")
                   if fit_config["refine_curb"] else "geometry_fit_only")
    return attempt, dict(cand=cand, depth=fitted_depth, side=fitted_side)


def measure_site(fr, site, road_id, sidewalk_id, fit_config, estimator_kwargs, rgb_context, world_to_camera,
                 validation_mode):
    """Try the band's anchors in order until one is accepted.
    Returns (attempts, result, anchor_used, camera_depth, camera_side); the last four are None if none was."""
    attempts = []
    for candidate_index, anchor in enumerate(site["anchors"], start=1):
        attempt, accepted = evaluate_candidate(fr, anchor, candidate_index, site, road_id, sidewalk_id, fit_config,
                                               estimator_kwargs, rgb_context, world_to_camera, validation_mode)
        attempts.append(attempt)
        if accepted is not None:
            return attempts, accepted["cand"], anchor, accepted["depth"], accepted["side"]
    return attempts, None, None, None, None
