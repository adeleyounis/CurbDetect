"""
Stage 3 - measure one slice with the boundary estimator (analyze_boundary.boundary_estimator).

    rec = measure_site(pts, site, along_length=1.0)     # None if no candidate gives a fit

A measured slice ("record") is a flat dict:
    site_id, site_depth     which site it came from
    anchor                  the anchor used (world XY)
    side                    "left" / "right" curb in the photo
    step_cm                 the estimator's step height h (road fit -> sidewalk fit at the curb centre)
    ramp_width_cm, road_slope, road_curvature, sidewalk_slope, fit_rmse_cm
    fit                     dict(c, width, beta, mse) - the full fit, beta = [b, m_r, h, m_s, q]
    mean, normal            the slice's frame: origin (world XY) and unit normal road -> sidewalk;
                            across-curb position s of a world point p = (p_xy - mean) . normal
    s, z, lab               the points used: across-curb position, height, label
    cloud_idx               their indices into pts["cloud"]
    bins                    (B, 2) bin centre s, median z
    curb_center             (3,) world XYZ of the fitted curb centre
    curve_s, curve_xyz      the fitted profile sampled across the curb (s, and world XYZ)
"""
import numpy as np

import analyze_boundary
from .points import ROAD_ID, SIDEWALK_ID


def measure_at(pts, mask, anchor, along_length=None):
    """Run the estimator at one anchor on the visible points selected by `mask`."""
    sel = np.flatnonzero(mask)                       # positions in pts["idx"]
    cloud = {k: v[pts["idx"][sel]] for k, v in pts["cloud"].items()}
    kw = {} if along_length is None else dict(along_half=along_length / 2)
    res = analyze_boundary.boundary_estimator(cloud, anchor, ROAD_ID, SIDEWALK_ID, **kw)
    if res is None:
        return None
    fit = res["fit"]
    c, w, beta = fit["c"], fit["width"], fit["beta"]
    mean, normal = np.asarray(res["mean"], float), np.asarray(res["normal"], float)
    centers, meds = res["bins"]
    curve_s = np.linspace(centers.min(), centers.max(), 200)
    curve_z = analyze_boundary.design_matrix(curve_s, c, w) @ beta
    z_c = (analyze_boundary.design_matrix(np.array([c]), c, w) @ beta)[0]
    return dict(
        anchor=np.asarray(anchor, float),
        side=analyze_boundary.get_curb_side(res, pts["cam_to_world"], pts["proj_matrix"]) or "unknown",
        step_cm=float(res["step_cm"]), ramp_width_cm=float(res["ramp_width_cm"]),
        road_slope=float(beta[1]), road_curvature=float(beta[4]), sidewalk_slope=float(beta[3]),
        fit_rmse_cm=float(np.sqrt(fit["mse"]) * 100),
        fit=dict(c=float(c), width=float(w), beta=np.asarray(beta, float), mse=float(fit["mse"])),
        mean=mean, normal=normal,
        s=np.asarray(res["pts"], float), z=np.asarray(res["z"], float), lab=np.asarray(res["lab"]),
        cloud_idx=pts["idx"][sel[res["point_idx"]]],
        bins=np.column_stack((centers, meds)),
        curb_center=np.r_[mean + c * normal, z_c],
        curve_s=curve_s, curve_xyz=np.column_stack((mean + curve_s[:, None] * normal, curve_z)),
    )


def measure_site(pts, site, along_length=None):
    """Try the site's candidates in order; the first that gives a fit is the slice (as in the notebook)."""
    for anchor in site["candidates"]:
        rec = measure_at(pts, site["mask"], anchor, along_length)
        if rec is not None:
            rec.update(site_id=site["id"], site_depth=site["depth"])
            return rec
    return None
