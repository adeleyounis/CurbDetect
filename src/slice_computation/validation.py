"""Assess signed height support at a known boundary with the balanced policy.

This is an internal consistency screen, not calibrated confidence or proof of
a physical curb. Three-fold prediction on the refiner's retained median bins
compares independent surface intercepts with a continuous, two-slope surface.
The latter permits a change of slope without inventing a vertical jump.

Held-out interior bins cannot establish what occupies the unobserved boundary
gap. The model comparison is a quality signal: a known boundary can have a
low or zero height without a vertical discontinuity. RGB validation is still
required. Rejected slices are unresolved labels, not zero-height or "no curb"
observations; signed estimates are retained.
"""
import numpy as np

from slice_computation.surface_fit import (BIN_WIDTH_M, MAX_EXTRAPOLATION_M, MAX_POINT_RMSE_M,
                              MIN_POINTS_PER_BIN, MIN_SUPPORT_BINS,
                              MIN_SUPPORT_SPAN_M)


CV_FOLDS = 3
MIN_ERROR_IMPROVEMENT_M = 0.001
MIN_RELATIVE_IMPROVEMENT = 0.15


def _median_bins(s, z, indices, c):
    ids = np.floor((s[indices] - c) / BIN_WIDTH_M).astype(np.int64)
    groups = [indices[ids == value] for value in np.unique(ids)]
    groups = [group for group in groups if len(group) >= MIN_POINTS_PER_BIN]
    x = np.array([np.median(s[group]) for group in groups], float)
    y = np.array([np.median(z[group]) for group in groups], float)
    if len(x) < MIN_SUPPORT_BINS or np.ptp(x) < MIN_SUPPORT_SPAN_M - 1e-12:
        return None
    return x, y


def _balanced_rmse(error, side):
    return float(np.sqrt(0.5 * (np.mean(error[~side] ** 2) + np.mean(error[side] ** 2))))


def _heldout_predictions(matrix, y, side, folds):
    prediction = np.empty_like(y)
    for fold in range(CV_FOLDS):
        test = folds == fold
        train = ~test
        # Each surface gets equal total influence, irrespective of bin density.
        weights = np.where(side[train], 1 / np.count_nonzero(train & side),
                           1 / np.count_nonzero(train & ~side))
        root_weight = np.sqrt(weights)
        beta, _, rank, _ = np.linalg.lstsq(
            matrix[train] * root_weight[:, None], y[train] * root_weight, rcond=None)
        if rank != matrix.shape[1]:
            return None
        prediction[test] = matrix[test] @ beta
    return prediction


def assess_curb_candidate(res, *, mode="balanced"):
    """Return JSON-friendly evidence without changing the result or its height.

    A well-supported height at a known boundary can remain usable even when a
    continuous surface predicts as well; this check does not independently
    establish boundary existence. RGB checks are still required. The retained
    mode keyword accepts only "balanced" for explicit compatibility checks.
    The 1 mm floor applies to prediction improvement and an engineering error
    tolerance, not a minimum curb height.
    No calibrated confidence or independence of neighbouring bins is assumed.

    Balanced fit consistency allows small noise-supported RGB corrections:
    centered residual dispersion cannot be inflated by the correction's own
    constant bias. The same tolerance admits small signed errors around zero,
    but never classifies those negative estimates as confirmed raised steps.
    """
    if mode != "balanced":
        raise ValueError("Only balanced candidate validation is supported; mode must be 'balanced'")
    quality = dict(
        accepted=False, status="unresolved", reason="invalid_geometry",
        method="continuous_vs_step_bin_cv", version=2, mode=mode,
        signed_height_m=None, residual_scale_m=None,
        step_evidence=False, negative_tolerance_m=None,
        negative_height_unresolved=False, requires_rgb_validation=True,
        continuous_cv_rmse_m=None, step_cv_rmse_m=None,
        cv_absolute_improvement_m=None, cv_relative_improvement=None,
        step_fit_rmse_m=None, evidence_scope="retained_interior_support_only",
    )

    def reject(reason):
        quality["reason"] = reason
        return quality

    try:
        s, z = np.asarray(res["pts"], float), np.asarray(res["z"], float)
        label = np.asarray(res["lab"])
        c = float(res["fit"]["c"])
        beta = np.asarray(res["fit"]["beta"], float)
        width = float(res["fit"]["width"])
        refinement = res["refinement"]
    except (KeyError, TypeError, ValueError):
        return quality
    if (s.ndim != 1 or z.shape != s.shape or label.shape != s.shape
            or beta.shape != (5,) or not np.isfinite(c)
            or not np.all(np.isfinite(beta)) or width != 0 or beta[4] != 0):
        return quality
    quality["signed_height_m"] = float(beta[2])
    if not isinstance(refinement, dict) or refinement.get("status") != "accepted":
        return reject("missing_refined_support")

    support, bins, scales, point_errors, centered_errors = {}, {}, [], [], []
    for name, is_sidewalk in (("road", False), ("sidewalk", True)):
        try:
            indices = np.asarray(refinement[f"{name}_support_indices"], dtype=np.int64)
        except (KeyError, TypeError, ValueError, OverflowError):
            return reject("missing_refined_support")
        if (indices.ndim != 1 or len(indices) == 0 or np.any(indices < 0)
                or np.any(indices >= len(s)) or len(np.unique(indices)) != len(indices)):
            return reject("invalid_support_indices")
        if not np.all(np.isfinite(s[indices]) & np.isfinite(z[indices])):
            return reject("nonfinite_support")
        distance = s[indices] - c if is_sidewalk else c - s[indices]
        if np.any(distance <= 0) or len(np.unique(label[indices])) != 1:
            return reject("support_on_wrong_side")
        if float(distance.min()) > MAX_EXTRAPOLATION_M:
            return reject("excessive_extrapolation")
        binned = _median_bins(s, z, indices, c)
        if binned is None:
            return reject("insufficient_binned_support")
        support[name], bins[name] = indices, binned
        slope = beta[3] if is_sidewalk else beta[1]
        at_c = beta[0] + (beta[2] if is_sidewalk else 0.0)
        residual = z[indices] - (at_c + slope * (s[indices] - c))
        centered_residual = residual - np.median(residual)
        mad = float(np.median(np.abs(centered_residual)))
        point_rmse = float(np.sqrt(np.mean(residual ** 2)))
        centered_rms = float(np.sqrt(np.mean(centered_residual ** 2)))
        if not np.all(np.isfinite([mad, point_rmse, centered_rms])):
            return reject("nonfinite_support")
        scales.append(1.4826 * mad)
        point_errors.append(point_rmse)
        centered_errors.append(centered_rms)
        quality[f"{name}_support_rmse_m"] = point_rmse
        quality[f"{name}_support_centered_rms_m"] = centered_rms
        quality[f"{name}_support_count"] = int(len(indices))
        quality[f"{name}_bin_count"] = int(len(binned[0]))
        quality[f"{name}_extrapolation_m"] = float(distance.min())
    if (np.intersect1d(support["road"], support["sidewalk"]).size
            or label[support["road"][0]] == label[support["sidewalk"][0]]):
        return reject("overlapping_surface_support")
    residual_scale = float(np.hypot(*scales))
    combined_point_error = float(np.hypot(*point_errors))
    combined_centered_error = float(np.hypot(*centered_errors))
    if not np.all(np.isfinite([residual_scale, combined_point_error, combined_centered_error])):
        return reject("nonfinite_support")
    quality["residual_scale_m"] = residual_scale
    quality["combined_support_rmse_m"] = combined_point_error
    quality["combined_support_centered_rms_m"] = combined_centered_error
    # A conservative engineering allowance, not a height confidence interval.
    # Both MAD and the RMS cap remove each surface's residual median, so an
    # intercept bias cannot expand its own acceptance tolerance. Uncentered
    # RMSE is retained separately for the absolute support-quality gate.
    negative_tolerance = max(MIN_ERROR_IMPROVEMENT_M,
                             min(residual_scale, combined_centered_error))
    quality["negative_tolerance_m"] = negative_tolerance

    x = np.concatenate([bins["road"][0], bins["sidewalk"][0]]) - c
    y = np.concatenate([bins["road"][1], bins["sidewalk"][1]])
    side = np.r_[np.zeros(len(bins["road"][0]), bool), np.ones(len(bins["sidewalk"][0]), bool)]
    folds = np.r_[np.arange((~side).sum()) % CV_FOLDS, np.arange(side.sum()) % CV_FOLDS]
    continuous = np.column_stack((np.ones(len(x)), np.where(side, 0, x), np.where(side, x, 0)))
    step = np.column_stack((~side, np.where(side, 0, x), side, np.where(side, x, 0)))
    continuous_prediction = _heldout_predictions(continuous, y, side, folds)
    step_prediction = _heldout_predictions(step, y, side, folds)
    if continuous_prediction is None or step_prediction is None:
        return reject("ill_conditioned_model_comparison")
    null_rmse = _balanced_rmse(y - continuous_prediction, side)
    step_rmse = _balanced_rmse(y - step_prediction, side)
    reported_prediction = beta[0] + np.where(side, beta[2] + beta[3] * x, beta[1] * x)
    reported_rmse = _balanced_rmse(y - reported_prediction, side)
    if not np.all(np.isfinite([null_rmse, step_rmse, reported_rmse])):
        return reject("nonfinite_model_comparison")
    improvement = null_rmse - step_rmse
    relative = improvement / max(null_rmse, MIN_ERROR_IMPROVEMENT_M)
    quality.update(continuous_cv_rmse_m=null_rmse, step_cv_rmse_m=step_rmse,
                   cv_absolute_improvement_m=improvement, cv_relative_improvement=relative,
                   step_fit_rmse_m=reported_rmse)
    step_evidence = bool(beta[2] > 0 and improvement >= MIN_ERROR_IMPROVEMENT_M
                         and relative >= MIN_RELATIVE_IMPROVEMENT)
    quality["step_evidence"] = step_evidence
    fit_allowance = max(step_rmse, MIN_ERROR_IMPROVEMENT_M, negative_tolerance)
    quality["fit_consistency_limit_m"] = step_rmse + fit_allowance
    if reported_rmse > step_rmse + fit_allowance:
        return reject("reported_step_disagrees_with_support")
    if max(point_errors) > MAX_POINT_RMSE_M:
        return reject("excessive_support_residual")
    if beta[2] < -negative_tolerance:
        return reject("negative_height_exceeds_support_error")
    if not step_evidence:
        negative = bool(beta[2] < 0)
        quality.update(
            accepted=True, status="supported_boundary",
            reason=("negative_height_within_support_error" if negative
                    else "known_boundary_height_compatible"),
            negative_height_unresolved=negative,
        )
        return quality
    quality.update(accepted=True, status="supported_positive_step", reason="positive_step_predicts_better")
    return quality
