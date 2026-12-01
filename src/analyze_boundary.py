# imports
import numpy as np
from scipy.spatial import cKDTree

def design_matrix(x, c, width):
    """
        Road: b + mr * dx + q * dx**2 (quadratic due to water management)
        Sidewalk: b + h + ms * dx (flat and linear)
        b: Road height at the curb center
        mr: road slope 
        h : vertical offset between road and sidewalk at the center
        ms: sidewalk slope
        q: road curvature
    """
    x = np.asarray(x, dtype=float)
    dx = x - c
    one, zero = np.ones_like(x), np.zeros_like(x)

    road_features = np.column_stack((one, dx, zero, zero, dx ** 2))
    side_features = np.column_stack((one, zero, one, dx, zero))

    if width == 0:  # quadratic road -> step -> linear sidewalk
        return np.where((x >= c)[:, None], side_features, road_features)

    # Nonzero widths model a linear transition between the two surfaces.
    lo, hi = c - width / 2, c + width / 2
    alpha = np.clip((x - lo) / width, 0.0, 1.0)

    # evaluate the road at the ramp's start and sidewalk at its end
    road_at_lo = np.array([1.0, -width / 2, 0.0, 0.0, width ** 2 / 4])
    side_at_hi = np.array([1.0, 0.0, 1.0, width / 2, 0.0])

    # linearly interpolate the exndpoints so the ramp stays linear
    ramp_features = ((1 - alpha[:, None]) * road_at_lo + alpha[:, None] * side_at_hi)

    A = np.where(
        (x < lo)[:, None], road_features, 
        np.where((x > hi)[:, None], side_features, 
        ramp_features) # between low to high - transition region
        )
    return A

def try_fit(width_values, centers, meds, cnt):
        best = None
        sqrt_w = np.sqrt(cnt / np.mean(cnt))

        for i in range(3, len(centers) - 3): # avoid transition regions tooo close to bin edges
            # midpoint of bins -> corresponds to the centre of the transtion area
            c = 0.5 * (centers[i - 1] + centers[i])

            for width in width_values:
                A = design_matrix(centers, c, width)
                beta, _, _, _ = np.linalg.lstsq(A * sqrt_w[:, None], meds * sqrt_w)

                predicted = A @ beta
                residual = meds - predicted
                weighted_mse = np.sum(cnt * residual ** 2) / np.sum(cnt)

                if best is None or weighted_mse < best["mse"]:
                    best = dict(c=c, width=width, beta=beta, mse=weighted_mse)

        return best

def pca(edge, road, side, points_xyz, *, anchor_xy=None,
        slice_half_width_m=0.5, across_half_width_m=3.0):
    """Orient the cross-section and select a curb-aligned strip (all distances in m).

    Use the wider edge context for orientation, but put the cross-section at the
    anchor's along-curb station. Returning this origin keeps reconstructed world
    profiles on the same cross-section as the selected points.
    """
    mu = edge.mean(0)
    w, v = np.linalg.eigh(np.cov((edge - mu).T))
    t = v[:, np.argmax(w)]
    n = np.array([-t[1], t[0]])
    if (side.mean(0) - road.mean(0)) @ n < 0: # want normal from road to sidewalk
        n = -n

    origin = mu if anchor_xy is None else mu + ((np.asarray(anchor_xy) - mu) @ t) * t
    along_distance = (points_xyz - origin) @ t
    across = (points_xyz - origin) @ n
    selected = ((np.abs(along_distance) < slice_half_width_m)
                & (np.abs(across) < across_half_width_m))
    return across, selected, origin, n

def assess_fit(fit, centers):
    curve_x = np.linspace(centers.min(), centers.max(), 400) # distance in metres
    curve_z = design_matrix(curve_x, fit['c'], fit['width']) @ fit['beta'] # world z in metres
    return (curve_x, curve_z)

def boundary_candidates(cloud, road_id, sidewalk_id, n=30, radius=0.3, min_spacing=5.0,
                        max_road_pts=200_000, seed=None):
    # seed=None keeps the old (random every run) behaviour; pass an int for reproducible runs
    random_gen = np.random.default_rng(seed)

    xyz = cloud["xyz"][:, :2]
    semantic = cloud["semantic"]
    road_xyz = np.asarray(cloud["xyz"])[semantic == road_id]
    road = road_xyz[:, :2]
    sidewalk = xyz[semantic == sidewalk_id] # n x m array

    if len(road) == 0 or len(sidewalk) == 0:
        return np.empty((0, 2))
    if len(road) > max_road_pts:
        selected = random_gen.choice(len(road), max_road_pts, replace=False)
        road, road_xyz = road[selected], road_xyz[selected]

    distance, _ = cKDTree(sidewalk).query(road, distance_upper_bound=radius) # spatial search mapping closest points of sidewalk to query - within a radius
    edge = road[np.isfinite(distance)]
    order = random_gen.permutation(len(edge))
    edge = edge[order]

    picked = []
    for p in edge: 
        if all(np.hypot(*(p - q)) > min_spacing for q in picked): # euclidian distance > min spacing threshold between pts
            picked.append(p)
            if len(picked) == n: # only want n closest points
                break
    return np.asarray(picked, dtype=float).reshape(-1, 2)


def balanced_boundary_candidates(cloud, road_id, sidewalk_id, cam_to_world, *,
                                 n=12, seed=0, slice_half_width_m=0.5):
    """Propose footprint-spaced seeds fairly on both sides of the camera.

    Only road seeds are split by camera X. All sidewalk neighbours remain in
    both searches, including neighbours across the optical centre. Spacing is
    enforced within each side; round-robin selection shares the total budget
    when both sides are available. Each depth band is independent.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer candidate budget")
    if not np.isfinite(slice_half_width_m) or slice_half_width_m <= 0:
        raise ValueError("slice_half_width_m must be finite and greater than zero")
    pose = np.asarray(cam_to_world, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("cam_to_world must be a finite 4x4 camera pose")
    try:
        world_to_camera = np.linalg.inv(pose)
    except np.linalg.LinAlgError as error:
        raise ValueError("cam_to_world must be invertible") from error

    xyz = np.asarray(cloud["xyz"], dtype=float)
    semantic = np.asarray(cloud["semantic"])
    if xyz.ndim != 2 or xyz.shape[1] != 3 or semantic.shape != (len(xyz),):
        raise ValueError("cloud needs Nx3 xyz and matching one-dimensional semantic labels")
    finite = np.isfinite(xyz).all(axis=1)
    camera_x = xyz @ world_to_camera[0, :3] + world_to_camera[0, 3]
    road = finite & (semantic == road_id)
    sidewalk = finite & (semantic == sidewalk_id)
    min_spacing = max(0.25, 2.0 * float(slice_half_width_m))
    random_gen = np.random.default_rng(seed)
    side_seeds = random_gen.integers(0, 2**32 - 1, size=2)
    by_side = {}
    for side, is_left, side_seed in zip(("left", "right"), (True, False), side_seeds):
        side_road = road & ((camera_x < 0) if is_left else (camera_x >= 0))
        keep = side_road | sidewalk
        side_cloud = dict(xyz=xyz[keep], semantic=semantic[keep])
        by_side[side] = np.asarray(boundary_candidates(
            side_cloud, road_id, sidewalk_id, n=int(n), min_spacing=min_spacing,
            seed=int(side_seed)), dtype=float).reshape(-1, 2)

    first_side = "left" if random_gen.integers(2) == 0 else "right"
    side_order = (first_side, "right" if first_side == "left" else "left")
    picked, camera_sides = [], []
    for index in range(max(len(values) for values in by_side.values())):
        for side in side_order:
            if index < len(by_side[side]) and len(picked) < n:
                picked.append(by_side[side][index])
                camera_sides.append(side)
        if len(picked) == n:
            break
    anchors = np.asarray(picked, dtype=float).reshape(-1, 2)
    metadata = dict(method="camera_balanced_footprint_spacing", min_spacing_m=min_spacing,
                    budget=int(n), proposed=len(anchors), camera_sides=camera_sides,
                    proposed_by_side={side: camera_sides.count(side) for side in by_side})
    return anchors, metadata


def validate_fit_parameters(*, window_width=6.0, edge_radius=0.5, bin_w=0.05,
                            slice_half_width_m=0.5, across_half_width_m=3.0,
                            max_ramp_width_m=1.0, include_vertical_step=True):
    """Reject invalid physical dimensions before loading or fitting any points."""
    for name, value in dict(window_width=window_width, edge_radius=edge_radius,
                            bin_w=bin_w, slice_half_width_m=slice_half_width_m,
                            across_half_width_m=across_half_width_m).items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and greater than zero")
    if not np.isfinite(max_ramp_width_m) or max_ramp_width_m < 0:
        raise ValueError("max_ramp_width_m must be finite and nonnegative")
    if not include_vertical_step and max_ramp_width_m < 2 * bin_w:
        raise ValueError("ramp-only fitting needs max_ramp_width_m >= 2 * bin_w "
                         "(0.10 m with the default bins)")


def boundary_estimator(cloud, center_xy, road_id, sidewalk_id, window_width=6.0,
                       edge_radius=0.5, bin_w=0.05, *, slice_half_width_m=0.5,
                       across_half_width_m=3.0, max_ramp_width_m=1.0,
                       include_vertical_step=True):
    """Fit one local road-to-sidewalk profile.
    
    By default a vertical step competes with positive-width ramps. Set
    max_ramp_width_m=0 for a vertical-only fit, or include_vertical_step=False
    for a ramp-only fit. The returned height is the signed surface offset at c.
    """
    validate_fit_parameters(window_width=window_width, edge_radius=edge_radius, bin_w=bin_w,
                            slice_half_width_m=slice_half_width_m,
                            across_half_width_m=across_half_width_m,
                            max_ramp_width_m=max_ramp_width_m,
                            include_vertical_step=include_vertical_step)
    xyz = cloud["xyz"]
    semantic = cloud["semantic"]
    center_xy = np.asarray(center_xy, float) # boundary should anchor around a candidate 

    # window around the centered point
    window = (np.abs(xyz[:, 0] - center_xy[0]) < window_width/2) & (np.abs(xyz[:, 1] - center_xy[1]) < window_width/2)
    window &= np.isin(semantic, [road_id, sidewalk_id])
    idx = np.where(window)[0]

    point_coords = xyz[idx, :2]
    z = xyz[idx, 2]

    road = point_coords[semantic[idx] == road_id]
    side = point_coords[semantic[idx] == sidewalk_id]
    if len(road) == 0 or len(side) == 0:  # guard: nothing to fit
        return None

    # label-edge points - road points that are within a radius of the sidewalk points
    dist, _ = cKDTree(side).query(road, distance_upper_bound=edge_radius)
    edge = road[np.isfinite(dist)]
    if len(edge) < 3:  # guard: PCA needs a few edge points
        return None

    # PCA - want the largest variance to be our boundary
    across, selected, mean, normal = pca(
        edge, road, side, point_coords, anchor_xy=center_xy,
        slice_half_width_m=slice_half_width_m, across_half_width_m=across_half_width_m)
    boundary_pt_pos, height, label = across[selected], z[selected], semantic[idx][selected]
    
    road_pos = boundary_pt_pos[label == road_id]
    sidewalk_pos = boundary_pt_pos[label == sidewalk_id]

    if len(road_pos) == 0 or len(sidewalk_pos) == 0: 
        return None

    # identify edges
    edges = np.arange(boundary_pt_pos.min(), boundary_pt_pos.max() + bin_w, bin_w)
    bins = np.digitize(boundary_pt_pos, edges)

    centers, meds, cnt = [], [], []
    for k in np.unique(bins):
        m = bins == k # boolean mask the bins
        if m.sum() >= 3:
            centers.append(boundary_pt_pos[m].mean())
            meds.append(np.median(height[m]))
            cnt.append(m.sum())
    centers, meds, cnt = map(np.array, (centers, meds, cnt))

    # Thin/sparse slices can leave no populated bins, even with both labels present.
    if len(centers) < 7:
        return None

    # A zero-width facade is a distinct candidate, not a narrow ramp.
    max_width = min(max_ramp_width_m, (centers.max() - centers.min()) / 2)
    widths = np.arange(2 * bin_w, max_width + 1e-9, 2 * bin_w)
    if include_vertical_step:
        widths = np.concatenate(([0.0], widths))
    if len(widths) == 0:
        return None

    fit = try_fit(widths, centers, meds, cnt)
    if fit is None:  # guard: fewer than 7 usable bins, try_fit never ran
        return None
    step_cm = fit['beta'][2] * 100  # signed offset at the transition midpoint

    return dict(center=center_xy, mean=mean, normal=normal, pts=boundary_pt_pos,
                z=height, lab=label, bins=(centers, meds),
                s_step=fit['c'], step_cm=step_cm, sidewalk_slope=fit['beta'][3],
                ramp_width_cm=fit['width'] * 100,
                fit_curve=assess_fit(fit, centers),
                fit=fit,                # NEW: c, width, beta, mse -> needed to rebuild the profile
                point_idx=idx[selected]) # indices into the input cloud, matching pts/z/lab

def get_curb_side(res, cam_to_world, proj_matrix):
    z = np.median(res["z"])

    points = np.array([
        [res["mean"][0], res["mean"][1], z],
        [res["mean"][0] + 0.25 * res["normal"][0],
         res["mean"][1] + 0.25 * res["normal"][1], z]
    ])

    world_to_cam = np.linalg.inv(np.asarray(cam_to_world, dtype=float))
    P = np.asarray(proj_matrix, dtype=float)

    pc = (points @ world_to_cam[:3, :3].T + world_to_cam[:3, 3])
    uvw = pc @ P[:, :3].T + P[:, 3]

    if np.any(uvw[:, 2] <= 0):
        return None

    u = uvw[:, 0] / uvw[:, 2]

    return "left" if u[1] < u[0] else "right"
