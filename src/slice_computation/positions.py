"""
Stage 2 - where slices go: which camera-depth bands to measure, and which anchors to try in each.

    ground_visible, in_range, eligible = classify_ground(fr, road_id, sidewalk_id, min_depth_m, max_depth_m)
    targets = depth_targets(fr["z"], eligible, n)           # n camera depths spread over the road/sidewalk points
    site = band_site(fr, i, target, ...)                    # one band: its points and the candidate anchors

Optional, instead of depth bands: sites at world-fixed stations along each curb (see "even spacing" below):
    sites = even_spacing_sites(fr, drive_path(poses), spacing=2.0)

A "site" is a place to measure one slice:
    dict(band, depth_cloud, anchors, sampling)
        band         boolean mask over the visible points (fr["idx"]): the band around this target depth
        depth_cloud  the cloud restricted to that band (what the fit may use)
        anchors      candidate anchor positions (world XY), tried in order until one gives an accepted fit
        sampling     how the anchors were proposed (saved in the candidates report)
"""
import numpy as np

import analyze_boundary
from slice_computation.points import ROAD_ID, SIDEWALK_ID


def depth_in_range(z, min_depth_m=None, max_depth_m=None):
    """Inclusive limits on forward camera depth, not world height or radial range."""
    z = np.asarray(z, dtype=float)
    inside = np.isfinite(z)
    if min_depth_m is not None:
        inside &= z >= min_depth_m
    if max_depth_m is not None:
        inside &= z <= max_depth_m
    return inside


def classify_ground(fr, road_id, sidewalk_id, min_depth_m, max_depth_m):
    """(road/sidewalk mask, inside the depth limits mask, both) over the visible points."""
    cloud, z, idx = fr["cloud"], fr["z"], fr["idx"]
    ground_visible = np.isin(cloud["semantic"][idx], [road_id, sidewalk_id])
    in_range = depth_in_range(z, min_depth_m, max_depth_m)
    return ground_visible, in_range, ground_visible & in_range


def depth_targets(z, eligible_ground, n):
    """n target depths, evenly spread between the 10th and 90th percentile of the eligible points' depth."""
    return np.linspace(*np.percentile(z[eligible_ground], [10, 90]), int(n))


def band_site(fr, i, target, ground_visible, in_range, fit_config, road_id, sidewalk_id,
              candidate_num, seed, *, requested_bands, effective_bands):
    """The band around one target depth, and the candidate anchors to try in it (band i uses seed + i)."""
    cloud, z, idx = fr["cloud"], fr["z"], fr["idx"]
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
                    requested_depth_bands=int(requested_bands), effective_depth_bands=int(effective_bands))
    return dict(band=band, depth_cloud=depth_cloud, anchors=anchors, sampling=sampling)



# ----------------------------------------------------------------------------- even spacing
# Sites every `spacing` m along each curb, at stations (distance driven along the drive) that are the same in
# every photo of the drive, so neighbouring photos measure the same curb places. Opt-in: run_slices(spacing_m=...).
def drive_path(poses):
    """The car's path for the whole drive, from data_loader.load_cam0_to_world(root, seq).

    Returns dict(frames, xy, station): camera XY per posed frame (in frame order) and the distance
    driven so far (m). `station` starts at 0 at the first posed frame of the drive, so it is the
    same world-fixed "distance along the street" for every photo of the drive.
    """
    frames = np.array(sorted(poses))
    xy = np.array([poses[f][:2, 3] for f in frames], float)
    station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return dict(frames=frames, xy=xy, station=station)


def _path_near(path, frame, window=80.0, step=0.1, tangent_span=1.0):
    """The part of the path within +-window m (along the path) of `frame`, resampled every `step` m,
    with a unit tangent per sample (from the positions +-tangent_span m away, to smooth jitter).
    Using only this part keeps points from matching a later pass of the car over the same street."""
    i = int(np.argmin(np.abs(path["frames"] - frame)))
    s0 = path["station"][i]
    keep = np.abs(path["station"] - s0) <= window
    st, xy = path["station"][keep], path["xy"][keep]
    st, first = np.unique(st, return_index=True)                     # drop repeats (car standing still)
    xy = xy[first]
    s = np.arange(st[0], st[-1] + 1e-9, step)
    pos = lambda q: np.column_stack((np.interp(q, st, xy[:, 0]), np.interp(q, st, xy[:, 1])))
    p = pos(s)
    t = pos(np.minimum(s + tangent_span, st[-1])) - pos(np.maximum(s - tangent_span, st[0]))
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return dict(s=s, xy=p, t=t)


def _station_offset(p, near, tree):
    """Distance along the path (station) and signed sideways offset (+ = left of the driving
    direction) of world XY points p."""
    _, j = tree.query(p)
    d = p - near["xy"][j]
    t = near["t"][j]
    return near["s"][j] + np.einsum("ij,ij->i", d, t), t[:, 0] * d[:, 1] - t[:, 1] * d[:, 0]


def even_spacing_sites(fr, path, spacing=2.0, offset=0.0, min_depth=3.0, max_depth=20.0, bin_len=0.5,
                       min_bin_pts=3, edge_radius=0.3, snap_radius=0.5, max_road_pts=200_000, seed=0,
                       band_halfwidth=2.0, road_id=ROAD_ID, sidewalk_id=SIDEWALK_ID):
    """Sites every `spacing` m along each curb, at world-fixed positions.

    1. Boundary points: visible road points within `edge_radius` m of a visible sidewalk point,
       between `min_depth` and `max_depth` m in front of the camera.
    2. Each boundary point gets a station (distance along the car's path, from drive_path) and a
       sideways offset; offset > 0 = left curb, < 0 = right curb (left / right of the driving
       direction, which is left / right in the photo).
    3. Curb line per side: the median offset in each `bin_len` m of station; bins that jump more
       than 0.5 m from their neighbours (a side street, an island) are dropped.
    4. Sites at stations offset, offset + spacing, offset + 2 * spacing, ... (the same stations in
       every photo of the drive): the anchor is the curb line's point at that station. Skipped if the
       curb line has no bin within bin_len m of it, or no boundary point lies within `snap_radius` m,
       or the anchor is not between `min_depth` and `max_depth` m in front of the camera.

    Returns sites in the pipeline's format, dict(band, depth_cloud, anchors, sampling), with the one
    anchor as the only candidate, plus dict(id, side, station, depth) for the record:
    id = "left_38.0" (side and station in m), depth = the anchor's distance in front of the camera,
    band = visible road / sidewalk points within +-band_halfwidth m of that depth (as in the depth bands).
    """
    from scipy.spatial import cKDTree

    cloud, idx, z = fr["cloud"], fr["idx"], fr["z"]
    sem = cloud["semantic"][idx]
    xy = cloud["xyz"][idx, :2]
    ground = np.isin(sem, [road_id, sidewalk_id])
    in_range = (z >= min_depth) & (z <= max_depth)

    road = np.flatnonzero((sem == road_id) & in_range)
    side = np.flatnonzero(sem == sidewalk_id)
    if not len(road) or not len(side):
        return []
    if len(road) > max_road_pts:
        road = np.random.default_rng(seed).choice(road, max_road_pts, replace=False)
    dist, _ = cKDTree(xy[side]).query(xy[road], distance_upper_bound=edge_radius)
    edge_xy = xy[road[np.isfinite(dist)]]
    if len(edge_xy) < min_bin_pts:
        return []

    near = _path_near(path, fr["frame"])
    tree = cKDTree(near["xy"])
    station, lateral = _station_offset(edge_xy, near, tree)

    cam_pos, cam_fwd = fr["cam_to_world"][:3, 3], fr["cam_to_world"][:3, 2]
    ground_z = np.median(cloud["xyz"][idx[road], 2])     # for the anchors' depth only
    sites = []
    for side_name, on_side in (("left", lateral > 0), ("right", lateral < 0)):
        st, lat, pxy = station[on_side], lateral[on_side], edge_xy[on_side]
        if len(st) < min_bin_pts:
            continue
        # curb line: median sideways offset per station bin
        b = np.floor(st / bin_len).astype(np.int64)
        bins, inv, counts = np.unique(b, return_inverse=True, return_counts=True)
        med = np.array([np.median(lat[inv == i]) for i in range(len(bins))])
        ok = counts >= min_bin_pts
        bins, med = bins[ok], med[ok]
        if len(bins) < 3:
            continue
        # drop bins far from the local median (5 bins), i.e. not on this curb
        smooth = np.array([np.median(med[max(i - 2, 0):i + 3]) for i in range(len(med))])
        keep = np.abs(med - smooth) <= 0.5
        centres, med = (bins[keep] + 0.5) * bin_len, med[keep]
        if len(centres) < 2:
            continue
        edge_tree = cKDTree(pxy)

        first = np.ceil((centres[0] - offset) / spacing)
        last = np.floor((centres[-1] - offset) / spacing)
        for k in np.arange(first, last + 1):
            s_k = offset + k * spacing
            if np.min(np.abs(centres - s_k)) > bin_len:        # no curb line here (gap)
                continue
            lat_k = np.interp(s_k, centres, med)
            q = np.array([np.interp(s_k, near["s"], near["xy"][:, 0]), np.interp(s_k, near["s"], near["xy"][:, 1])])
            j = int(np.clip(np.searchsorted(near["s"], s_k), 0, len(near["s"]) - 1))
            t = near["t"][j]
            anchor = q + lat_k * np.array([-t[1], t[0]])      # left normal of the driving direction
            if edge_tree.query(anchor)[0] > snap_radius:       # no boundary point near: skip
                continue
            depth = float((np.r_[anchor, ground_z] - cam_pos) @ cam_fwd)
            if not min_depth <= depth <= max_depth:          # the depth limits apply to the slice itself
                continue
            band = ground & (np.abs(z - depth) <= band_halfwidth)
            sampling = dict(method="even_spacing", spacing_m=float(spacing), offset_m=float(offset),
                            station_m=float(s_k), world_side=side_name, site_id=f"{side_name}_{s_k:.1f}",
                            selection_policy="world_fixed_stations")
            sites.append(dict(band=band, depth_cloud={k: val[idx[band]] for k, val in cloud.items()},
                              anchors=anchor[None, :], sampling=sampling,
                              id=sampling["site_id"], side=side_name, station=float(s_k), depth=depth))
    return sites