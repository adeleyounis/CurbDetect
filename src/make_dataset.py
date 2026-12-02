"""
One command from frames to a training manifest:  pick frames -> slice them -> build the manifest.

    python make_dataset.py big_run_1                       # every straight stretch, one frame per 3 m driven
    python make_dataset.py big_run_4 --max-turn-deg 20 --skip-near big_run_2 big_run_3   # add frames only
    python make_dataset.py big_run_1 --select-range 0 3000 # only part of the drive
    python make_dataset.py big_run_1 --range 200 400 25    # your own frames, no selection (also --frames ...)
    python make_dataset.py big_run_1 --n 15 --seed 0       # any other compute_slices.py option works too

Curb refinement (--refine-curb) is on unless you pass --geometry-only.

Writes ../outputs/runs/<run_id>/ with the slices, run.json, frames.txt, frames.png (when selecting)
and manifest.csv (+ manifest.meta.json). Choosing frames is optional: it only drops turns/swerves and
thins out near-duplicate neighbours. Give --frames or --range and it is skipped.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import build_manifest
import compute_slices
import select_frames
from slice_computation.points import DEFAULT_SEQ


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id", help="name of the run folder under ../outputs/runs/")
    ap.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
    ap.add_argument("--seq", default=DEFAULT_SEQ)
    ap.add_argument("--runs-dir", type=Path, default=Path.cwd().parent / "outputs" / "runs")
    ap.add_argument("--select-range", type=int, nargs=2, metavar=("START", "STOP"),
                    help="only choose frames START <= f < STOP (default: the whole drive)")
    ap.add_argument("--skip-near", nargs="+", metavar="RUN_ID",
                    help="don't pick frames within --every-m metres of a frame these earlier runs already did "
                         "(use it to add frames, e.g. with a looser --max-turn-deg, without redoing old ones)")
    ap.add_argument("--every-m", type=float, default=3.0)
    ap.add_argument("--window-m", type=float, default=10.0)
    ap.add_argument("--max-turn-deg", type=float, default=10.0)
    ap.add_argument("--geometry-only", action="store_true",
                    help="skip --refine-curb (the unchecked baseline; not for training data)")
    ap.add_argument("--dry-run", action="store_true",
                    help="choose frames, write frames.txt/frames.png and stop (no slicing)")
    ap.add_argument("--verbose", action="store_true", help="print every loading/saving message (default: a progress line)")
    ap.add_argument("--block-m", type=float, default=build_manifest.DEFAULT_BLOCK_M)
    a, rest = ap.parse_known_args(argv)

    out = a.runs_dir / a.run_id
    if not a.geometry_only and "--refine-curb" not in rest:
        rest = [*rest, "--refine-curb"]       # refinement is what rejects bad fits; training data needs it
    own_frames = any(r in ("--frames", "--range") for r in rest)
    if own_frames:
        frame_args = []
    else:
        import data_loader
        sel = select_frames.select_frames(data_loader.load_cam0_to_world(a.root, a.seq), a.every_m,
                                          a.window_m, a.max_turn_deg, a.select_range)
        select_frames.summarize(sel, a.every_m)
        if a.skip_near:
            try:
                done = {f for run in a.skip_near for f in frames_of_run(a.runs_dir / run)}
            except ValueError as exc:
                ap.error(str(exc))
            before = len(sel["frames"])
            sel["frames"] = drop_near_done(sel, done, a.every_m)
            print(f"skipped {before - len(sel['frames'])} of {before} selected frames that are within "
                  f"{a.every_m:g} m of a frame already done in {', '.join(a.skip_near)}; "
                  f"{len(sel['frames'])} new frames")
        if len(sel["frames"]) == 0:
            print("no frames selected", file=sys.stderr)
            return 1
        out.mkdir(parents=True, exist_ok=True)
        (out / "frames.txt").write_text(" ".join(map(str, sel["frames"])) + "\n")
        select_frames.plot(sel, out / "frames.png")
        if a.dry_run:
            print(f"dry run: {len(sel['frames'])} frames; wrote {out / 'frames.txt'} and {out / 'frames.png'}")
            return 0
        frame_args = ["--frames", *map(str, sel["frames"])]

    compute_slices.main([*rest, *frame_args, "--root", str(a.root), "--seq", a.seq, "--out", str(out),
                          *([] if a.verbose else ["--quiet"])])
    if not list(out.glob("*_slices.npz")):
        print("no slices were produced, so there is nothing to put in a manifest", file=sys.stderr)
        return 1
    return build_manifest.main([str(out), "--out", str(out / "manifest.csv"), "--block-m", str(a.block_m)])


if __name__ == "__main__":
    sys.exit(main())