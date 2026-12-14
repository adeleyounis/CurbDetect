"""
Save / load per-frame curb-fit results to a single .npz file.

Global keys hold one row per successful slice (distances, camera_depths, anchors_3d, betas, ...).
The historic distances/all_depths arrays are band targets; camera_depths are
actual fitted-anchor depths using the saved camera calibration and pose.
Per-slice point data has a variable length, so it is stored as slice_{k}_<name>.

Everything is stored as plain arrays, so the file loads with allow_pickle=False.
Units: metres everywhere, except keys ending in _cm.
"""
from pathlib import Path
import json
import numpy as np

from slice_computation import boundary_fit

FORMAT_VERSION = 1


def camera_depths(points_xyz, cam_to_world, proj_matrix):
    """Forward projected camera depth for each world XYZ point, in metres.

    Uses the homogeneous projection row ``P[2] @ inv(cam_to_world)``, matching
    ``data_loader.project`` for the calibrated homogeneous camera pose. This is
    neither world elevation nor radial camera distance. Nonfinite points yield
    nonfinite depths, which callers can explicitly reject or mark unavailable.
    """
    points = np.asarray(points_xyz, dtype=float)
    pose = np.asarray(cam_to_world, dtype=float)
    projection = np.asarray(proj_matrix, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")
    if pose.shape != (4, 4) or projection.shape != (3, 4):
        raise ValueError("camera depth requires a 4x4 pose and 3x4 projection matrix")
    if not np.isfinite(pose).all() or not np.isfinite(projection).all():
        raise ValueError("camera pose and projection must be finite")
    try:
        depth_projection = projection[2] @ np.linalg.inv(pose)
    except np.linalg.LinAlgError as error:
        raise ValueError("camera pose must be invertible") from error
    return points @ depth_projection[:3] + depth_projection[3]



def _fitted_camera_sides(meta, count):
    """Actual anchor position relative to the optical centre, not curb orientation."""
    sides = [None] * count
    try:
        anchors = np.asarray(meta["anchors_3d"], dtype=float)
        pose = np.asarray(meta["cam_to_world"], dtype=float)
        if anchors.shape != (count, 3) or pose.shape != (4, 4) or not np.isfinite(pose).all():
            return sides
        world_to_camera = np.linalg.inv(pose)
        camera_x = anchors @ world_to_camera[0, :3] + world_to_camera[0, 3]
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return sides
    for index, value in enumerate(camera_x):
        if np.isfinite(value):
            sides[index] = "left" if value < 0 else "right"
    return sides


def _to_image(points_xyz, cam_to_world, proj_matrix):
    """World XYZ -> pixel uv (NaN where behind the camera)."""
    world_to_cam = np.linalg.inv(np.asarray(cam_to_world, float))
    P = np.asarray(proj_matrix, float)
    pc = points_xyz @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]
    uvw = pc @ P[:, :3].T + P[:, 3]
    uv = np.full((len(points_xyz), 2), np.nan)
    ok = uvw[:, 2] > 0
    uv[ok] = uvw[ok, :2] / uvw[ok, 2:3]
    return uv


def sample_profile(res, n_samples=200):
    """Evaluate the fitted profile over the observed across-curb range.

    Returns s (n,), xyz (n, 3) in world coordinates.
    xy = mean + s * normal  (the line through the PCA origin, perpendicular to the curb).
    """
    fit = res["fit"]
    centers = res["bins"][0]
    s = np.linspace(centers.min(), centers.max(), n_samples)
    z = boundary_fit.design_matrix(s, fit["c"], fit["width"]) @ fit["beta"]
    xy = np.asarray(res["mean"]) + s[:, None] * np.asarray(res["normal"])
    return s, np.column_stack((xy, z))


def fitted_anchor_xyz(res):
    """World position of the fitted curb centre, shared by filtering and saving."""
    fit = res["fit"]
    c = fit["c"]
    z_c = boundary_fit.design_matrix(np.array([c]), c, fit["width"]) @ fit["beta"]
    return np.r_[np.asarray(res["mean"]) + c * np.asarray(res["normal"]), z_c[0]]


def save_frame_results(path, results, cloud, vis_idx, cam_to_world, proj_matrix,
                       image_path, *, frame, seq, cam_id, road_id, sidewalk_id,
                       n_curve=200, context_margin=3.0, context_max=40_000, seed=0):
    """
    results      : list returned by run_experiment (one entry per depth band; failed bands
                   have result=None). Each successful entry needs "result" with "fit" and
                   "point_idx", plus "cloud_idx" and "side" added in run_experiment.
    cloud        : the full frame cloud dict (xyz, semantic, ...)
    vis_idx      : `idx` from the notebook after the visibility filter (full-cloud indices)
    """
    path = Path(path)
    cam_to_world = np.asarray(cam_to_world, float)
    proj_matrix = np.asarray(proj_matrix, float)

    ok = [r for r in results if r["result"] is not None]
    K = len(ok)
    if K == 0:
        raise ValueError("No successful slices to save.")

    out = dict(
        format_version=np.int64(FORMAT_VERSION),
        image_path=np.array(str(image_path)),
        frame=np.int64(frame), seq=np.array(seq), cam_id=np.int64(cam_id),
        road_id=np.int64(road_id), sidewalk_id=np.int64(sidewalk_id),
        cam_to_world=cam_to_world, proj_matrix=proj_matrix,
        # Optional metadata; older notebook-created results may not carry these controls.
        fit_config_json=np.array(json.dumps(results[0].get("fit_config", {}), sort_keys=True)),
        acceptance_policy=np.array(results[0].get("acceptance_policy", "legacy_unvalidated")),
        candidate_attempts_json=np.array(json.dumps(
            [row.get("candidate_attempts", []) for row in results], sort_keys=True, allow_nan=False)),
        candidate_sampling_json=np.array(json.dumps(
            [row.get("candidate_sampling", {}) for row in results], sort_keys=True, allow_nan=False)),
        # record of every band, including failures (NaN)
        all_depths=np.array([r.get("target_depth", r["depth"]) for r in results], float),
        all_heights_cm=np.array([r["height_cm"] for r in results], float),
        n_slices=np.int64(K),
    )

    distances, anchors_3d, normals, means, curves = [], [], [], [], []
    s_steps, steps_cm, ramp_cm, side_slope = [], [], [], []
    betas, cs, widths, mses, sides, band_ids = [], [], [], [], [], []

    successful_band_ids = [i for i, row in enumerate(results) if row["result"] is not None]
    for k, (band_id, item) in enumerate(zip(successful_band_ids, ok)):
        res = item["result"]
        fit = res["fit"]

        s, xyz = sample_profile(res, n_curve)
        c = fit["c"]
        anchor = fitted_anchor_xyz(res)

        distances.append(item.get("target_depth", item["depth"])); anchors_3d.append(anchor)
        normals.append(res["normal"]); means.append(res["mean"]); curves.append(xyz)
        s_steps.append(res["s_step"]); steps_cm.append(res["step_cm"])
        ramp_cm.append(res["ramp_width_cm"]); side_slope.append(res["sidewalk_slope"])
        betas.append(fit["beta"]); cs.append(c); widths.append(fit["width"]); mses.append(fit["mse"])
        sides.append(item.get("side") or "unknown")
        band_ids.append(band_id)

        # per-slice ragged data
        cloud_idx = np.asarray(item["cloud_idx"])
        out[f"slice_{k}_xyz"] = cloud["xyz"][cloud_idx]
        out[f"slice_{k}_s"] = np.asarray(res["pts"], float)
        out[f"slice_{k}_z"] = np.asarray(res["z"], float)
        out[f"slice_{k}_lab"] = np.asarray(res["lab"])
        out[f"slice_{k}_bins"] = np.column_stack(res["bins"])
        out[f"slice_{k}_fit_sz"] = np.column_stack((s, xyz[:, 2]))
        out[f"slice_{k}_cloud_idx"] = cloud_idx  # indices into the full frame cloud
        out[f"slice_{k}_refinement_json"] = np.array(json.dumps(
            res.get("refinement", {}), sort_keys=True, allow_nan=False))

    anchors_3d = np.array(anchors_3d)
    out.update(
        distances=np.array(distances), anchors_3d=anchors_3d,
        camera_depths=camera_depths(anchors_3d, cam_to_world, proj_matrix),
        camera_sides=np.array([side or "unknown" for side in _fitted_camera_sides(
            dict(anchors_3d=anchors_3d, cam_to_world=cam_to_world), K)]),
        anchors_uv=_to_image(anchors_3d, cam_to_world, proj_matrix),
        normals_xy=np.array(normals), means_xy=np.array(means),
        curves_xyz=np.array(curves),                     # (K, n_curve, 3)
        s_steps=np.array(s_steps), steps_cm=np.array(steps_cm),
        ramp_widths_cm=np.array(ramp_cm), sidewalk_slopes=np.array(side_slope),
        betas=np.array(betas), fit_c=np.array(cs), fit_width=np.array(widths),
        fit_mse=np.array(mses), sides=np.array(sides), band_index=np.array(band_ids),
    )

    # context cloud: visible road/sidewalk points near the slices, subsampled
    vis_idx = np.asarray(vis_idx)
    sem = cloud["semantic"][vis_idx]
    ground = vis_idx[np.isin(sem, [road_id, sidewalk_id])]
    xyz_g = cloud["xyz"][ground]
    all_slice_xy = np.concatenate([out[f"slice_{k}_xyz"][:, :2] for k in range(K)])
    lo = all_slice_xy.min(0) - context_margin
    hi = all_slice_xy.max(0) + context_margin
    near = np.all((xyz_g[:, :2] >= lo) & (xyz_g[:, :2] <= hi), axis=1)
    ctx = ground[near]
    if len(ctx) > context_max:
        ctx = np.random.default_rng(seed).choice(ctx, context_max, replace=False)
    out["context_xyz"] = cloud["xyz"][ctx]
    out["context_lab"] = cloud["semantic"][ctx]
    out["context_cloud_idx"] = ctx

    np.savez_compressed(path, **out)
    print(f"saved {K} slices ({len(results) - K} failed bands) -> {path}")
    return path


def _loaded_depths(meta, count):
    """Resolve actual depths per slice, retaining an explicitly labelled target fallback."""
    targets = np.full(count, np.nan)
    actual = np.full(count, np.nan)
    sources = np.full(count, "unavailable", dtype=object)
    for key, destination in (("distances", targets), ("camera_depths", actual)):
        try:
            values = np.asarray(meta[key], dtype=float)
            if values.shape == (count,):
                destination[:] = values
        except (KeyError, TypeError, ValueError):
            pass
    sources[np.isfinite(actual)] = "saved_fitted_anchor"
    if not np.isfinite(actual).all():
        try:
            anchors = np.asarray(meta["anchors_3d"], dtype=float)
            if anchors.shape == (count, 3):
                reconstructed = camera_depths(anchors, meta["cam_to_world"], meta["proj_matrix"])
                available = ~np.isfinite(actual) & np.isfinite(reconstructed)
                actual[available] = reconstructed[available]
                sources[available] = "reconstructed_fitted_anchor"
        except (KeyError, TypeError, ValueError):
            pass
    fallback = ~np.isfinite(actual) & np.isfinite(targets)
    actual[fallback] = targets[fallback]
    sources[fallback] = "band_target_fallback"
    return actual, targets, sources


def load_frame_results(path):
    """Load metadata and slices, using actual fitted-anchor depths when available.

    ``slice['depth']`` is the actual saved or reconstructed camera depth.
    ``target_depth`` preserves the band's target, and ``depth_source`` identifies
    saved/reconstructed depths or an explicit band-target fallback. A target-only
    fallback is not an observed fitted-centre depth. ``camera_side`` is derived
    from the actual anchor and pose; ``side`` retains its historic projected
    road-to-sidewalk direction meaning for existing view filters and colours.
    """
    with np.load(path, allow_pickle=False) as d:
        count = int(d["n_slices"])
        per_slice_keys = ("xyz", "s", "z", "lab", "bins", "fit_sz", "cloud_idx")
        global_keys = [key for key in d.files if not key.startswith("slice_")]
        meta = {key: d[key] for key in global_keys}
        depths, targets, depth_sources = _loaded_depths(meta, count)
        actual_sides = _fitted_camera_sides(meta, count)
        slices = []
        for k in range(count):
            sl = {name: d[f"slice_{k}_{name}"] for name in per_slice_keys}
            diagnostics_key = f"slice_{k}_refinement_json"
            sl.update(
                depth=float(depths[k]), target_depth=float(targets[k]), depth_source=str(depth_sources[k]),
                step_cm=float(d["steps_cm"][k]),
                side=str(d["sides"][k]), camera_side=actual_sides[k],
                mean=d["means_xy"][k], normal=d["normals_xy"][k],
                fit=dict(c=float(d["fit_c"][k]), width=float(d["fit_width"][k]),
                         beta=d["betas"][k], mse=float(d["fit_mse"][k])),
                curve_xyz=d["curves_xyz"][k], anchor_3d=d["anchors_3d"][k],
                refinement=json.loads(str(d[diagnostics_key])) if diagnostics_key in d else {},
            )
            slices.append(sl)
    return meta, slices
