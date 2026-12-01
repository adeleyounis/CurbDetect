"""
Stage 5 - write the results: one .npz per photo (the format is results_io's) and a candidates report (.json).

    path = save_frame(fr, results, out_dir)                  # -> <seq>_cam<id>_frame<NNNNNN>_slices.npz
    save_candidate_report(fr, results, out_dir)              # -> <seq>_cam<id>_frame<NNNNNN>_candidates.json
    retire_stale_frame_output(out_dir, seq, cam_id, frame)   # keep an older result out of the viewer's way

The .npz keys are read by the viewer and by the annotation tools (manual_reference.py); change them only in
results_io.py and re-run test_annotation_contract.py.
"""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

import results_io
from slice_computation.config import acceptance_policy
from slice_computation.points import ROAD_ID, SIDEWALK_ID


def slices_filename(seq, cam_id, frame):
    return f"{seq}_cam{cam_id}_frame{frame:06d}_slices.npz"


def save_candidate_report(fr, results, out_dir, error=None, fit_config=None):
    """Write accepted and unresolved/rejected evidence, including frames with no fits.

    This report preserves signed height estimates for review. An unverified
    candidate is not a negative training label and does not prove physical absence.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = results[0].get("fit_config", fit_config or {}) if results else (fit_config or {})
    bands = []
    for index, row in enumerate(results, start=1):
        bands.append(dict(band_index=index, depth_m=float(row["depth"]),
                          target_depth_m=float(row.get("target_depth", row["depth"])),
                          fitted_camera_depth_m=row.get("camera_depth_m"),
                          camera_side=row.get("camera_side"),
                          accepted=row["result"] is not None,
                          height_cm=float(row["height_cm"]) if np.isfinite(row["height_cm"]) else None,
                          sampling=row.get("candidate_sampling", {}),
                          attempts=row.get("candidate_attempts", [])))
    attempts = [attempt for band in bands for attempt in band["attempts"]]
    report = dict(
        format_version=1, frame=int(fr["frame"]), seq=str(fr["seq"]), cam_id=int(fr["cam_id"]),
        image_path=str(fr.get("img_path", "")), fit_config=config,
        acceptance_policy=acceptance_policy(config),
        accepted_bands=sum(band["accepted"] for band in bands), n_bands=len(bands),
        attempted_candidates=len(attempts),
        decisions=dict(Counter(attempt["decision"] for attempt in attempts)),
        accepted_tiers=dict(Counter(attempt.get("evidence_tier", "geometry_only") for attempt in attempts
                                    if attempt["decision"] == "accepted")),
        rejection_reasons=dict(Counter(attempt["reason"] for attempt in attempts
                                       if attempt["decision"] in ("rejected", "unverified"))),
        selection_exclusion_reasons=dict(Counter(attempt["reason"] for attempt in attempts
                                                 if attempt["decision"] == "not_selected")),
        error=None if error is None else str(error), bands=bands,
    )
    path = out_dir / slices_filename(fr["seq"], fr["cam_id"], fr["frame"]).replace("_slices.npz", "_candidates.json")
    path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def retire_stale_frame_output(out_dir, seq, cam_id, frame):
    """Preserve an old result without letting a folder viewer treat it as a new fit."""
    return retire_stale_output(Path(out_dir) / slices_filename(seq, cam_id, frame))


def retire_stale_output(path):
    """Move a superseded artifact aside without overwriting a previous backup."""
    path = Path(path)
    if not path.is_file():
        return None
    retired = path.with_name(f"{path.name}.stale.{time.time_ns()}")
    path.rename(retired)
    return retired


def save_frame(fr, results, out_dir, road_id=ROAD_ID, sidewalk_id=SIDEWALK_ID, **kwargs):
    """Write the frame's slices to <out_dir>/<seq>_cam<id>_frame<NNNNNN>_slices.npz."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / slices_filename(fr["seq"], fr["cam_id"], fr["frame"])
    return results_io.save_frame_results(
        path, results, fr["cloud"], fr["idx"], fr["cam_to_world"], fr["proj_matrix"], fr["img_path"],
        frame=fr["frame"], seq=fr["seq"], cam_id=fr["cam_id"],
        road_id=road_id, sidewalk_id=sidewalk_id, **kwargs)
