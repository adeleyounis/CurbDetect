"""
Stage 2 - where slices go: which camera-depth bands to measure, and which anchors to try in each.

    ground_visible, in_range, eligible = classify_ground(fr, road_id, sidewalk_id, min_depth_m, max_depth_m)
    targets = depth_targets(fr["z"], eligible, n)           # n camera depths spread over the road/sidewalk points
    site = band_site(fr, i, target, ...)                    # one band: its points and the candidate anchors

A "site" is a place to measure one slice:
    dict(band, depth_cloud, anchors, sampling)
        band         boolean mask over the visible points (fr["idx"]): the band around this target depth
        depth_cloud  the cloud restricted to that band (what the fit may use)
        anchors      candidate anchor positions (world XY), tried in order until one gives an accepted fit
        sampling     how the anchors were proposed (saved in the candidates report)
"""
import numpy as np

import analyze_boundary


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
