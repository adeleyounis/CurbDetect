"""
Choose which frames to slice: evenly spread along the drive, and not in turns, swerves or standing still.

    python select_frames.py --range 0 12000 --every-m 3 --out ../outputs/frames.txt --plot ../outputs/frame_selection.png
    python compute_slices.py --frames $(cat ../outputs/frames.txt) --n 15 --seed 0 --slice-half-width 0.25 \
        --min-depth 5 --max-depth 25 --refine-curb --out ../outputs/train_v1

A frame is dropped when the car's heading changes too much around it: within +-window-m metres along the path the
heading spread (max - min, so an S-curve counts even if it ends up pointing the same way) must stay below
max-turn-deg. Among the frames that pass, one is kept every `every-m` metres driven, so a stationary car adds
nothing and the data is spread evenly along the street.

The thresholds are a first guess: look at the plot (kept = blue, dropped for turning = red) and adjust.
"""
import argparse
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


def main(argv=None):
    import data_loader
    from slice_computation.points import DEFAULT_SEQ
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
    ap.add_argument("--seq", default=DEFAULT_SEQ)
    ap.add_argument("--range", type=int, nargs=2, metavar=("START", "STOP"), help="only frames START <= f < STOP")
    ap.add_argument("--every-m", type=float, default=3.0, help="keep one frame per this many metres driven (default 3)")
    ap.add_argument("--window-m", type=float, default=10.0, help="look this far along the path each way (default 10)")
    ap.add_argument("--max-turn-deg", type=float, default=10.0,
                    help="drop frames whose heading spread within the window exceeds this (default 10)")
    ap.add_argument("--out", type=Path, help="write the selected frame numbers here (space separated)")
    ap.add_argument("--plot", type=Path, help="write a picture of the path: kept / dropped frames")
    a = ap.parse_args(argv)
    sel = select_frames(data_loader.load_cam0_to_world(a.root, a.seq), a.every_m, a.window_m, a.max_turn_deg, a.range)
    summarize(sel, a.every_m)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(" ".join(map(str, sel["frames"])) + "\n")
        print(f"wrote {a.out}   ->   python compute_slices.py --frames $(cat {a.out}) ...")
    if a.plot:
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        plot(sel, a.plot)
        print(f"wrote {a.plot}")


if __name__ == "__main__":
    main()