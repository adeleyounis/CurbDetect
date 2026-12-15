"""Conservative, class-separated refinement of an existing curb cross-section.

The road reference comes from local interior support, not the gutter or the
ends of the observed window. Road and sidewalk are fitted independently as
sloped lines, then joined by a vertical step. Heights remain signed offsets at
the fitted breakpoint; a zero or negative step is never clamped away.

All distances and elevations are metres. These named support/quality limits
are initial engineering settings, not a claim of absolute LiDAR accuracy.
"""
from copy import deepcopy

import numpy as np

from slice_computation import boundary_fit


BIN_WIDTH_M = 0.05
MIN_POINTS_PER_BIN = 3
MIN_SUPPORT_BINS = 5
MIN_SUPPORT_SPAN_M = 0.30
SURFACE_CLEARANCE_M = {"road": 0.25, "sidewalk": 0.10}
MAX_REFERENCE_DISTANCE_M = 1.50
WINDOW_END_TRIM_M = 0.10
SEMANTIC_CORRIDOR_PAD_M = 0.15
MAX_EXTRAPOLATION_M = 0.60
OUTLIER_FLOOR_M = 0.01
MIN_INLIER_FRACTION = 0.60
MAX_BINNED_RMSE_M = 0.025
MAX_POINT_RMSE_M = 0.04
MAX_CURVATURE_EXTRAPOLATION_DELTA_M = 0.025


def _line_values(line, s):
    return line[0] * np.asarray(s) + line[1]


def _mad(values):
    values = np.asarray(values, float)
    return float(np.median(np.abs(values - np.median(values))))


def _span_ok(x):
    return len(x) >= MIN_SUPPORT_BINS and np.ptp(x) >= MIN_SUPPORT_SPAN_M - 1e-12


def _least_squares_line(x, z):
    # Centering protects the slope fit from the absolute world elevation.
    x0 = float(np.mean(x))
    slope, at_x0 = np.linalg.lstsq(
        np.column_stack((x - x0, np.ones(len(x)))), z, rcond=None
    )[0]
    return np.array([slope, at_x0 - slope * x0], float)


def _fit_surface(s, z, indices, c):
    """Fit median bins with a robust initialization and repeated outlier rejection."""
    if len(indices) < MIN_POINTS_PER_BIN * MIN_SUPPORT_BINS:
        return None
    bin_ids = np.floor((s[indices] - c) / BIN_WIDTH_M).astype(np.int64)
    groups = [indices[bin_ids == b] for b in np.unique(bin_ids)]
    groups = [g for g in groups if len(g) >= MIN_POINTS_PER_BIN]
    x = np.array([np.median(s[g]) for g in groups], float)
    y = np.array([np.median(z[g]) for g in groups], float)
    if not _span_ok(x):
        return None

    # A median pairwise slope does not let a few depressed bins initialize an
    # ordinary least-squares fit far away from the clean road surface.
    i, j = np.triu_indices(len(x), 1)
    slope = np.median((y[j] - y[i]) / (x[j] - x[i]))
    line = np.array([slope, np.median(y - slope * x)], float)
    previous = None
    for _ in range(8):
        residual = y - _line_values(line, x)
        threshold = max(OUTLIER_FLOOR_M, 3 * 1.4826 * _mad(residual))
        keep = np.abs(residual - np.median(residual)) <= threshold
        if keep.mean() < MIN_INLIER_FRACTION or not _span_ok(x[keep]):
            return None
        line = _least_squares_line(x[keep], y[keep])
        if previous is not None and np.array_equal(keep, previous):
            break
        previous = keep

    residual = y[keep] - _line_values(line, x[keep])
    binned_rmse = float(np.sqrt(np.mean(residual ** 2)))
    if not np.all(np.isfinite(line)) or binned_rmse > MAX_BINNED_RMSE_M:
        return None

    # A line can have small local residuals yet extrapolate badly on a curved
    # road. A diagnostic quadratic is never used as the output surface: reject
    # when its boundary prediction disagrees materially with the line.
    dx = x[keep] - c
    quadratic, _, rank, _ = np.linalg.lstsq(
        np.column_stack((np.ones(len(dx)), dx, dx ** 2)), y[keep], rcond=None
    )
    curvature_delta = float(quadratic[0] - _line_values(line, c))
    if rank < 3 or abs(curvature_delta) > MAX_CURVATURE_EXTRAPOLATION_DELTA_M:
        return None

    support = np.concatenate([g for g, good in zip(groups, keep) if good])
    point_residual = z[support] - _line_values(line, s[support])
    point_threshold = max(OUTLIER_FLOOR_M, 3 * 1.4826 * _mad(point_residual))
    point_keep = np.abs(point_residual - np.median(point_residual)) <= point_threshold
    if point_keep.mean() < MIN_INLIER_FRACTION:
        return None
    support = np.sort(support[point_keep])
    if len(support) < MIN_POINTS_PER_BIN * MIN_SUPPORT_BINS:
        return None
    point_rmse = float(np.sqrt(np.mean((z[support] - _line_values(line, s[support])) ** 2)))
    lo, hi = float(np.min(s[support])), float(np.max(s[support]))
    extrapolation = max(lo - c, c - hi, 0.0)
    if (hi - lo < MIN_SUPPORT_SPAN_M - 1e-12
            or extrapolation > MAX_EXTRAPOLATION_M
            or point_rmse > MAX_POINT_RMSE_M):
        return None
    return line, dict(
        support_indices=support.tolist(),
        bin_count=int(len(groups)),
        inlier_bin_count=int(keep.sum()),
        binned_rmse_m=binned_rmse,
        curvature_extrapolation_delta_m=curvature_delta,
    )


def with_vertical_surfaces(res, c, road_line, sidewalk_line):
    """Return a new result with two ``z = slope * s + intercept`` surfaces.

    ``road_line`` and ``sidewalk_line`` are (slope, intercept) pairs in the
    existing ``res['pts']`` coordinate system. The original point arrays,
    indices, mean and normal are preserved. Existing refinement metadata is
    copied, and support residuals/extrapolation are recomputed if support
    indices are present. Callers proposing a different breakpoint must respect
    the stored semantic corridor and support limits; this helper rebuilds the
    geometry rather than selecting or validating a new support window.

    ``fit['mse']`` is explicitly the MSE over all finite input points, including
    excluded gutter observations. Reliable-support diagnostics are separate.
    """
    c = float(c)
    road_line = np.asarray(road_line, float)
    sidewalk_line = np.asarray(sidewalk_line, float)
    if (not np.isfinite(c) or road_line.shape != (2,) or sidewalk_line.shape != (2,)
            or not np.all(np.isfinite(road_line))
            or not np.all(np.isfinite(sidewalk_line))):
        raise ValueError("c and both (slope, intercept) surface lines must be finite")
    out = deepcopy(res)
    s, z = np.asarray(out["pts"], float), np.asarray(out["z"], float)
    finite = np.isfinite(s) & np.isfinite(z)
    if not finite.any():
        raise ValueError("A vertical profile needs finite observed points")
    b = float(_line_values(road_line, c))
    h = float(_line_values(sidewalk_line, c) - b)
    beta = np.array([b, road_line[0], h, sidewalk_line[0], 0.0])
    predicted = boundary_fit.design_matrix(s[finite], c, 0.0) @ beta
    mse = float(np.mean((z[finite] - predicted) ** 2))
    out["fit"] = dict(c=c, width=0.0, beta=beta, mse=mse)
    out.update(s_step=c, step_cm=h * 100, sidewalk_slope=float(sidewalk_line[0]),
               ramp_width_cm=0.0)

    # Keep both one-sided limits so the plotted zero-width step is vertical.
    lo, hi = float(s[finite].min()), float(s[finite].max())
    kinks = np.array([np.nextafter(c, -np.inf), c])
    curve_s = np.unique(np.r_[np.linspace(lo, hi, 400), kinks[(kinks >= lo) & (kinks <= hi)]])
    out["fit_curve"] = (curve_s, boundary_fit.design_matrix(curve_s, c, 0.0) @ beta)

    diagnostic = out.setdefault("refinement", {})
    diagnostic.update(road_line=road_line.tolist(), sidewalk_line=sidewalk_line.tolist(),
                      mse_basis="all_finite_input_points", all_points_rmse_m=float(np.sqrt(mse)),
                      final_height_cm=h * 100)
    for name, line in (("road", road_line), ("sidewalk", sidewalk_line)):
        indices = np.asarray(diagnostic.get(f"{name}_support_indices", []), dtype=int)
        if len(indices) == 0:
            continue
        values = s[indices]
        residual = z[indices] - _line_values(line, values)
        support_lo, support_hi = float(values.min()), float(values.max())
        mad = _mad(residual)
        diagnostic.update({
            f"{name}_support_count": int(len(indices)),
            f"{name}_support_range_m": [support_lo, support_hi],
            f"{name}_distance_to_c_m": [float(np.min(np.abs(values - c))),
                                        float(np.max(np.abs(values - c)))],
            f"{name}_extrapolation_m": max(support_lo - c, c - support_hi, 0.0),
            f"{name}_residual_mad_m": mad,
            f"{name}_residual_sigma_m": 1.4826 * mad,
            f"{name}_residual_rmse_m": float(np.sqrt(np.mean(residual ** 2))),
        })
    return out


def refine_vertical_surfaces(res, road_id, sidewalk_id):
    """Refine a fitted cross-section, or return None if reliable support is lacking.

    The initial breakpoint is retained only if it is near the observed semantic
    transition. Each surface needs independent, sufficiently wide local support.
    Input is never mutated, including when a support or shape check fails.
    """
    s = np.asarray(res["pts"], float)
    z = np.asarray(res["z"], float)
    label = np.asarray(res["lab"])
    c = float(res["fit"]["c"])
    if s.ndim != 1 or z.shape != s.shape or label.shape != s.shape or not np.isfinite(c):
        return None
    finite = np.isfinite(s) & np.isfinite(z)
    road = finite & (label == road_id)
    sidewalk = finite & (label == sidewalk_id)
    if not road.any() or not sidewalk.any():
        return None

    road_edge = float(np.quantile(s[road], 0.95))
    sidewalk_edge = float(np.quantile(s[sidewalk], 0.05))
    corridor = [min(road_edge, sidewalk_edge) - SEMANTIC_CORRIDOR_PAD_M,
                max(road_edge, sidewalk_edge) + SEMANTIC_CORRIDOR_PAD_M]
    if not corridor[0] <= c <= corridor[1]:
        return None

    road_window = [max(c - MAX_REFERENCE_DISTANCE_M, float(s[road].min()) + WINDOW_END_TRIM_M),
                   c - SURFACE_CLEARANCE_M["road"]]
    sidewalk_window = [c + SURFACE_CLEARANCE_M["sidewalk"],
                       min(c + MAX_REFERENCE_DISTANCE_M,
                           float(s[sidewalk].max()) - WINDOW_END_TRIM_M)]
    diagnostic = dict(
        status="accepted", method="interior_surface_lines", initial_c_m=c,
        initial_height_cm=float(res["step_cm"]),
        breakpoint_corridor_m=[float(v) for v in corridor],
        road_window_m=[float(v) for v in road_window],
        sidewalk_window_m=[float(v) for v in sidewalk_window],
        road_near_edge_rejected_count=int(np.count_nonzero(
            road & (s > road_window[1]) & (s <= c))),
    )
    lines = {}
    for name, mask, window in (("road", road, road_window),
                               ("sidewalk", sidewalk, sidewalk_window)):
        selected = np.flatnonzero(mask & (s >= window[0]) & (s <= window[1]))
        fitted = _fit_surface(s, z, selected, c)
        if fitted is None:
            return None
        lines[name], support = fitted
        diagnostic.update({f"{name}_{key}": value for key, value in support.items()})

    prepared = dict(res)
    prepared["refinement"] = {**deepcopy(res.get("refinement", {})), **diagnostic}
    refined = with_vertical_surfaces(prepared, c, lines["road"], lines["sidewalk"])
    refined["refinement"]["geometry_height_cm"] = refined["step_cm"]
    return refined
