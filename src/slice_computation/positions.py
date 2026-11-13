"""
Stage 2 - where slices go.

A "site" is a place to measure one slice:
    dict(id, depth, candidates, mask)
        candidates  (N, 2) anchor positions in world XY, tried in order until one gives a fit
        mask        boolean mask over pts["idx"]: which visible points the slice may use

Now: depth_bands() - the notebook's method. Later: even spacing along each curb goes here,
as another function returning the same kind of sites.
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
