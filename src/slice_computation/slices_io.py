"""
Stage 4 - save / load one photo's measured slices as a single .npz (plain arrays, no pickle).

    save(path, pts, records, settings, n_sites)
    meta, slices = load(path)

Each slice comes back as a dict with the same keys as measure.py's records, plus "xyz" (the world
coordinates of its points). meta holds the photo (camera, image path, frame, seq), the run settings,
n_sites (how many sites were tried) and the LiDAR context for the viewer (context_xyz, context_lab).

To store a new per-slice number: add it to the record in measure.py and its name to PER_SLICE below.
"""
import json
from pathlib import Path

import numpy as np

from .points import ROAD_ID, SIDEWALK_ID

FORMAT = "curb_slices_v1"

# record fields stored as one array over all slices (scalars or fixed-size arrays)
PER_SLICE = ["site_id", "site_depth", "side", "step_cm", "ramp_width_cm", "road_slope", "road_curvature",
             "sidewalk_slope", "fit_rmse_cm", "anchor", "mean", "normal", "curb_center", "curve_s", "curve_xyz"]
FIT_KEYS = ["c", "width", "beta", "mse"]                       # stored as fit_c, fit_width, ...
# record fields with a different length per slice, stored as slice_<k>_<name>
RAGGED = ["s", "z", "lab", "cloud_idx", "bins"]


def file_name(seq, cam_id, frame):
    return f"{seq}_cam{cam_id}_frame{frame:06d}_slices.npz"


def save(path, pts, records, settings, n_sites, context_max=40_000, context_margin=3.0, seed=0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud = pts["cloud"]
    out = dict(format=np.array(FORMAT), seq=np.array(pts["seq"]), frame=np.int64(pts["frame"]),
               cam_id=np.int64(pts["cam_id"]), cam_to_world=pts["cam_to_world"], proj_matrix=pts["proj_matrix"],
               image_path=np.array(str(pts["img_path"])), W=np.int64(pts["W"]), H=np.int64(pts["H"]),
               road_id=np.int64(ROAD_ID), settings=np.array(json.dumps(settings)),
               n_sites=np.int64(n_sites), n_slices=np.int64(len(records)))
    if records:
        for key in PER_SLICE:
            out[key] = np.array([r[key] for r in records])
        for key in FIT_KEYS:
            out[f"fit_{key}"] = np.array([r["fit"][key] for r in records])
        for k, r in enumerate(records):
            for key in RAGGED:
                out[f"slice_{k}_{key}"] = np.asarray(r[key])

    # LiDAR context for the viewer: visible road / sidewalk points near the slices, subsampled
    ground = pts["idx"][np.isin(cloud["semantic"][pts["idx"]], [ROAD_ID, SIDEWALK_ID])]
    if records:
        used = np.vstack([cloud["xyz"][r["cloud_idx"], :2] for r in records])
        lo, hi = used.min(0) - context_margin, used.max(0) + context_margin
        xy = cloud["xyz"][ground, :2]
        ground = ground[np.all((xy >= lo) & (xy <= hi), axis=1)]
    if len(ground) > context_max:
        ground = np.random.default_rng(seed).choice(ground, context_max, replace=False)
    out["context_xyz"] = cloud["xyz"][ground]
    out["context_lab"] = cloud["semantic"][ground]
    # the points each slice used, in world XYZ (so the viewer doesn't need the full cloud)
    for k, r in enumerate(records):
        out[f"slice_{k}_xyz"] = cloud["xyz"][r["cloud_idx"]]

    np.savez_compressed(path, **out)
    return path


def load(path):
    d = np.load(path, allow_pickle=False)
    if "format" not in d.files or str(d["format"]) != FORMAT:
        raise ValueError(f"{Path(path).name} is not a {FORMAT} file: recompute it with run_slicer.py")
    K = int(d["n_slices"])
    meta = {k: d[k] for k in ("seq", "frame", "cam_id", "cam_to_world", "proj_matrix", "image_path", "W", "H",
                              "road_id", "n_sites", "n_slices", "context_xyz", "context_lab")}
    meta["seq"], meta["image_path"] = str(meta["seq"]), str(meta["image_path"])
    meta["frame"], meta["road_id"] = int(meta["frame"]), int(meta["road_id"])
    meta["settings"] = json.loads(str(d["settings"]))
    slices = []
    for k in range(K):
        s = {key: d[key][k] for key in PER_SLICE}
        s["side"] = str(s["side"])
        s["fit"] = {key: d[f"fit_{key}"][k] for key in FIT_KEYS}
        for key in RAGGED + ["xyz"]:
            s[key] = d[f"slice_{k}_{key}"]
        slices.append(s)
    return meta, slices
