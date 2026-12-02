"""
One command from frames to a training manifest:  pick frames -> slice them -> build the manifest.

    python make_dataset.py big_run_1                       # every straight stretch, one frame per 3 m driven
    python make_dataset.py big_run_1 --select-range 0 3000 # only part of the drive
    python make_dataset.py big_run_1 --range 200 400 25    # your own frames, no selection (also --frames ...)
    python make_dataset.py big_run_1 --n 15 --seed 0       # any other compute_slices.py option works too

Curb refinement (--refine-curb) is on unless you pass --geometry-only.

Writes ../outputs/runs/<run_id>/ with the slices, run.json, frames.txt, frames.png (when selecting)
and manifest.csv (+ manifest.meta.json). Choosing frames is optional: it only drops turns/swerves and
thins out near-duplicate neighbours. Give --frames or --range and it is skipped.
"""
import argparse
import sys
from pathlib import Path

import build_manifest
import compute_slices
import select_frames
from slice_computation.points import DEFAULT_SEQ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id", help="name of the run folder under ../outputs/runs/")
    ap.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
    ap.add_argument("--seq", default=DEFAULT_SEQ)
    ap.add_argument("--runs-dir", type=Path, default=Path.cwd().parent / "outputs" / "runs")
    ap.add_argument("--select-range", type=int, nargs=2, metavar=("START", "STOP"),
                    help="only choose frames START <= f < STOP (default: the whole drive)")
    ap.add_argument("--every-m", type=float, default=3.0)
    ap.add_argument("--window-m", type=float, default=10.0)
    ap.add_argument("--max-turn-deg", type=float, default=10.0)
    ap.add_argument("--geometry-only", action="store_true",
                    help="skip --refine-curb (the unchecked baseline; not for training data)")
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
        if len(sel["frames"]) == 0:
            print("no frames selected", file=sys.stderr)
            return 1
        out.mkdir(parents=True, exist_ok=True)
        (out / "frames.txt").write_text(" ".join(map(str, sel["frames"])) + "\n")
        select_frames.plot(sel, out / "frames.png")
        frame_args = ["--frames", *map(str, sel["frames"])]

    compute_slices.main([*rest, *frame_args, "--root", str(a.root), "--seq", a.seq, "--out", str(out),
                          *([] if a.verbose else ["--quiet"])])
    if not list(out.glob("*_slices.npz")):
        print("no slices were produced, so there is nothing to put in a manifest", file=sys.stderr)
        return 1
    return build_manifest.main([str(out), "--out", str(out / "manifest.csv"), "--block-m", str(a.block_m)])


if __name__ == "__main__":
    sys.exit(main())