"""
Stage 2 - where slices go.

A "site" is a place to measure one slice:
    dict(id, depth, candidates, mask)
        candidates  (N, 2) anchor positions in world XY, tried in order until one gives a fit
        mask        boolean mask over pts["idx"]: which visible points the slice may use

depth_bands()   one site per camera-depth band (the notebook's method)
even_spacing()  a site every `spacing` m along each curb, at world-fixed positions
                (needs the car's path: drive_path(data_loader.load_cam0_to_world(root, seq)))
"""
import numpy as np

import analyze_boundary
from .points import ROAD_ID, SIDEWALK_ID


def depth_bands(pts, n=10, candidates=5, seed=0, band_halfwidth=2.0):
    """One site per camera-depth band.

    n target depths are spread evenly between the 10th and 90th percentile of the visible road /
    sidewalk points' depth; band i = those points within +-band_halfwidth m of target i.
    Candidates in a band: road points within 0.3 m of a sidewalk point, shuffled (seed + i),
    up to `candidates` of them at least 5 m apart (analyze_boundary.boundary_candidates).
    seed=None: random every run, like the notebook.
    """
    cloud = pts["cloud"]
    ground = np.isin(cloud["semantic"][pts["idx"]], [ROAD_ID, SIDEWALK_ID])
    if not ground.any():
        return []
    targets = np.linspace(*np.percentile(pts["depth"][ground], [10, 90]), n)
    sites = []
    for i, target in enumerate(targets):
        mask = ground & (np.abs(pts["depth"] - target) <= band_halfwidth)
        band_cloud = {k: v[pts["idx"][mask]] for k, v in cloud.items()}
        cands = analyze_boundary.boundary_candidates(
            band_cloud, ROAD_ID, SIDEWALK_ID, n=candidates, seed=None if seed is None else seed + i + 1)
        sites.append(dict(id=i, depth=float(target), candidates=np.asarray(cands).reshape(-1, 2), mask=mask))
    return sites


# ----------------------------------------------------------------------------- even spacing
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


def even_spacing(pts, path, spacing=2.0, offset=0.0, min_depth=3.0, max_depth=20.0, bin_len=0.5,
                 min_bin_pts=3, edge_radius=0.3, snap_radius=0.5, max_road_pts=200_000, seed=0, band_halfwidth=2.0):
    """Sites every `spacing` m along each curb, at world-fixed positions.

    1. Boundary points: visible road points within `edge_radius` m of a visible sidewalk point,
       between `min_depth` and `max_depth` m in front of the camera.
    2. Each boundary point gets a station (distance along the car's path, from drive_path) and a
       sideways offset; offset > 0 = left curb, < 0 = right curb (left / right of the driving
       direction, which is left / right in the photo).
    3. Curb line per side: the median offset in each `bin_len` m of station; bins that jump more
       than 0.5 m from their neighbours (a side street, an island) are dropped.
    4. Slices at stations offset, offset + spacing, offset + 2 * spacing, ... (the same stations in
       every photo of the drive): the anchor is the curb line's point at that station. Skipped if the
       curb line has no bin within bin_len m of it, or no boundary point lies within `snap_radius` m,
       or the anchor is not between `min_depth` and `max_depth` m in front of the camera.

    The anchor's along-curb position is exact, so with run_slicer's --along-length every slice uses
    its own stretch of curb (e.g. spacing 2, along-length 1: 1 m measured, 1 m gap).

    Returns sites like depth_bands: dict(id, depth, candidates, mask) plus side and station;
    id = "left_38.0" (side and station in m), depth = the anchor's distance in front of the camera,
    candidates = the single anchor, mask = visible road / sidewalk points within ±band_halfwidth m of the anchor's depth (as in the notebook)
    """
    from scipy.spatial import cKDTree

    cloud = pts["cloud"]
    sem = cloud["semantic"][pts["idx"]]
    xy = cloud["xyz"][pts["idx"], :2]
    ground = np.isin(sem, [ROAD_ID, SIDEWALK_ID])
    in_range = (pts["depth"] >= min_depth) & (pts["depth"] <= max_depth)

    road = np.flatnonzero((sem == ROAD_ID) & in_range)
    side = np.flatnonzero(sem == SIDEWALK_ID)
    if not len(road) or not len(side):
        return []
    if len(road) > max_road_pts:
        road = np.random.default_rng(seed).choice(road, max_road_pts, replace=False)
    dist, _ = cKDTree(xy[side]).query(xy[road], distance_upper_bound=edge_radius)
    edge_xy = xy[road[np.isfinite(dist)]]
    if len(edge_xy) < min_bin_pts:
        return []

    near = _path_near(path, pts["frame"])
    tree = cKDTree(near["xy"])
    station, lateral = _station_offset(edge_xy, near, tree)

    cam_pos, cam_fwd = pts["cam_to_world"][:3, 3], pts["cam_to_world"][:3, 2]
    ground_z = np.median(cloud["xyz"][pts["idx"][road], 2])     # for the anchors' depth only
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
            q = np.column_stack((np.interp(s_k, near["s"], near["xy"][:, 0]),
                                 np.interp(s_k, near["s"], near["xy"][:, 1])))[0]
            j = int(np.clip(np.searchsorted(near["s"], s_k), 0, len(near["s"]) - 1))
            t = near["t"][j]
            anchor = q + lat_k * np.array([-t[1], t[0]])      # left normal of the driving direction
            if edge_tree.query(anchor)[0] > snap_radius:       # no boundary point near: skip
                continue
            depth = float((np.r_[anchor, ground_z] - cam_pos) @ cam_fwd)
            if not min_depth <= depth <= max_depth:          # distance cap applies to the slice itself
                continue
            band = ground & (np.abs(pts["depth"] - depth) <= band_halfwidth)   # as in the notebook
            sites.append(dict(id=f"{side_name}_{s_k:.1f}", depth=depth, candidates=anchor[None, :],
                              mask=band, side=side_name, station=float(s_k)))
    return sites