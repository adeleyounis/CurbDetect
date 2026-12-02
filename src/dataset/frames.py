"""
Choosing frames: which frames of a drive to slice, and which to skip because earlier runs already did them.

A frame is dropped when the car's heading changes too much around it: within +-window-m metres along the path the
heading spread (max - min, so an S-curve counts even if it ends up pointing the same way) must stay below
max-turn-deg. Among the frames that pass, one is kept every `every-m` metres driven, so a stationary car adds
nothing and the data is spread evenly along the street.

The thresholds are a first guess: look at the plot (kept = blue, dropped for turning = red) and adjust.
"""
import json
import re
from pathlib import Path

import numpy as np


def path_from_poses(poses):
    """poses: {frame: 4x4 camera-to-world}. -> frames, station (m driven), heading (rad, unwrapped), xy."""
    frames = np.array(sorted(poses))
    c2w = np.array([poses[f] for f in frames], float)
    xy = c2w[:, :2, 3]
    forward = c2w[:, :2, 2]                      # the camera's z axis = the driving direction
    heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return frames, station, heading, xy


def heading_spread_deg(station, heading, window_m):
    """For each frame: max - min heading (degrees) within +-window_m metres along the path."""
    lo = np.searchsorted(station, station - window_m, side="left")
    hi = np.searchsorted(station, station + window_m, side="right")
    return np.array([np.degrees(np.ptp(heading[a:b])) for a, b in zip(lo, hi)])


def select_frames(poses, every_m=3.0, window_m=10.0, max_turn_deg=10.0, frame_range=None):
    """-> dict(frames=selected frame numbers, all_frames, turn_deg, station, xy, straight, kept)"""
    frames, station, heading, xy = path_from_poses(poses)
    turn = heading_spread_deg(station, heading, window_m)
    in_range = np.ones(len(frames), bool) if frame_range is None else (frames >= frame_range[0]) & (frames < frame_range[1])
    straight = turn <= max_turn_deg
    kept, last = np.zeros(len(frames), bool), -np.inf
    for i in np.flatnonzero(in_range & straight):
        if station[i] - last >= every_m:
            kept[i], last = True, station[i]
    return dict(frames=frames[kept], all_frames=frames, turn_deg=turn, station=station, xy=xy,
                in_range=in_range, straight=straight, kept=kept)


def summarize(sel, every_m):
    r = sel["in_range"]
    print(f"frames with poses: {len(sel['all_frames'])}   in range: {int(r.sum())}")
    print(f"dropped for turning/swerving: {int((r & ~sel['straight']).sum())}   "
          f"heading spread percentiles 50/90/99 (deg): {np.percentile(sel['turn_deg'][r], [50, 90, 99]).round(1).tolist()}")
    print(f"selected (one every {every_m:g} m driven): {len(sel['frames'])}")


def plot(sel, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xy, r = sel["xy"], sel["in_range"]
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.plot(*xy[~r].T, ".", ms=1, color="#cccccc", label="outside range")
    ax.plot(*xy[r & sel["straight"]].T, ".", ms=2, color="#9ecae1", label="straight enough")
    ax.plot(*xy[r & ~sel["straight"]].T, ".", ms=3, color="#d62728", label="dropped (turn / swerve)")
    ax.plot(*xy[sel["kept"]].T, ".", ms=4, color="#08519c", label="selected")
    ax.set_aspect("equal"); ax.legend(markerscale=4); ax.set_title("frame selection (car path, world XY, m)")
    fig.savefig(path, dpi=130, bbox_inches="tight")


def frames_of_run(run_dir):
    """Frames an earlier run attempted: from run.json, else frames.txt, else the saved file names."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError(f"no such run folder: {run_dir}")
    try:
        record = json.loads((run_dir / "run.json").read_text())
        frames = {e["frame"] for inv in record["invocations"] for e in inv.get("frames", [])}
        if frames:
            return sorted(frames)
    except (OSError, ValueError, KeyError):
        pass
    try:
        return sorted(int(t) for t in (run_dir / "frames.txt").read_text().split())
    except (OSError, ValueError):
        pass
    found = {int(m.group(1)) for p in run_dir.iterdir() for m in [re.search(r"_frame(\d+)_", p.name)] if m}
    if not found:
        raise ValueError(f"cannot work out which frames {run_dir} used")
    return sorted(found)


def drop_near_done(sel, done_frames, min_dist_m):
    """Selected frames whose camera is at least min_dist_m (straight-line) from every already-done frame."""
    index = {int(f): i for i, f in enumerate(sel["all_frames"])}
    done_xy = np.array([sel["xy"][index[f]] for f in done_frames if f in index]).reshape(-1, 2)
    keep = []
    for f in sel["frames"]:
        if len(done_xy) == 0 or np.hypot(*(done_xy - sel["xy"][index[int(f)]]).T).min() >= min_dist_m:
            keep.append(int(f))
    return np.array(keep, dtype=int)
