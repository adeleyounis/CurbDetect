"""
Compute curb slices for KITTI-360 frames: one .npz per photo.

Run from src/:

    python run_slicer.py --frames 380 384 --along-length 1                       # even spacing (default), 2 m
    python run_slicer.py --frames 380 384 --along-length 1 --spacing 1 --max-distance 15
    python run_slicer.py --frames 380 384 --positions bands                      # the notebook's depth bands
    python run_slicer.py --range 200 400 25                                      # frames 200, 225, ..., 375
    python curb_viewer.py ../outputs/slices                                      # then look at them

For each frame, the four stages in slice_computation/:
    1. points     load the photo's visible LiDAR points
    2. positions  where to put slices: every --spacing m along each curb (spaced), or one per
                  camera-depth band (bands)
    3. measure    fit each slice (analyze_boundary.boundary_estimator)
    4. slices_io  save
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import data_loader
from slice_computation import measure, points, positions, quality, slices_io


def slice_frame(pts, car_path=None, method="spaced", spacing=2.0, n=10, candidates=5, seed=0, along_length=None,
                max_distance=20.0):
    """Stages 2 + 3 for one photo: returns (records, sites).
    car_path (from positions.drive_path) is needed for method="spaced"."""
    if method == "spaced":
        sites = positions.even_spacing(pts, car_path, spacing=spacing, max_depth=max_distance)
    else:
        sites = positions.depth_bands(pts, n=n, candidates=candidates, seed=seed)
    records = [r for r in (measure.measure_site(pts, site, along_length) for site in sites) if r is not None]
    return records, sites


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--frames", type=int, nargs="+")
    which.add_argument("--range", type=int, nargs=3, metavar=("START", "STOP", "STEP"))
    ap.add_argument("--positions", choices=["spaced", "bands"], default="spaced",
                    help="spaced: every --spacing m along each curb (world-fixed); bands: one per depth band")
    ap.add_argument("--spacing", type=float, default=2.0, help="m between slices along the curb (spaced)")
    ap.add_argument("--max-distance", type=float, default=20.0,
                    help="no slices farther than this in front of the camera, in m (spaced)")
    ap.add_argument("--along-length", type=float, default=None,
                    help="metres of curb each slice uses, centred on its anchor (default: no limit)")
    ap.add_argument("--n", type=int, default=10, help="number of depth bands (bands)")
    ap.add_argument("--candidates", type=int, default=5, help="anchors tried per band (bands)")
    ap.add_argument("--seed", type=int, default=0, help="-1 = random every run, like the notebook (bands)")
    ap.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
    ap.add_argument("--seq", default=points.DEFAULT_SEQ)
    ap.add_argument("--split", default=points.DEFAULT_SPLIT)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path.cwd().parent / "outputs" / "slices")
    a = ap.parse_args(argv)

    frames = a.frames or list(range(*a.range))
    seed = None if a.seed < 0 else a.seed
    if a.positions == "spaced":
        settings = dict(positions="even_spacing", spacing=a.spacing, max_distance=a.max_distance,
                        along_length=a.along_length)
        car_path = positions.drive_path(data_loader.load_cam0_to_world(a.root, a.seq))   # once per drive
    else:
        settings = dict(positions="depth_bands", n=a.n, candidates=a.candidates, seed=seed,
                        along_length=a.along_length)
        car_path = None
    print(f"{len(frames)} frame(s) -> {a.out}   settings: {settings}")

    written = []
    for frame in frames:
        try:
            pts = points.load_photo_points(a.root, a.seq, a.split, a.cam, frame)
        except (KeyError, ValueError, FileNotFoundError) as e:
            print(f"  frame {frame}: skipped ({e})")
            continue
        records, sites = slice_frame(pts, car_path, a.positions, a.spacing, a.n, a.candidates, seed, a.along_length,
                                     a.max_distance)
        if not records:
            print(f"  frame {frame}: no fits ({len(sites)} sites tried)")
            continue
        out_file = slices_io.save(a.out / slices_io.file_name(a.seq, a.cam, frame), pts, records, settings, len(sites))
        sides = [r["side"] for r in records]
        steps = np.array([r["step_cm"] for r in records])
        n_flagged = sum(bool(quality.flags(r)) for r in records)
        print(f"  frame {frame}: {len(records)}/{len(sites)} slices · left {sides.count('left')} / right "
              f"{sides.count('right')} · step {steps.min():.1f}–{steps.max():.1f} cm · {n_flagged} flagged")

        written.append(out_file)
    if written:
        print(f"\nview with:\n  python curb_viewer.py {a.out}")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())