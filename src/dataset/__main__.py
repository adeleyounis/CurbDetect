"""Command line for the dataset pipeline; see dataset/__init__.py or `python -m dataset --help`."""
import argparse
import datetime
import json
import sys
from pathlib import Path


from dataset import browse, frames, manifest, report, splits

OUTPUTS = Path.cwd().parent / "outputs"
DEFAULT_SEQ = "2013_05_28_drive_0000_sync"


# ----------------------------------------------------------------------------------------------- build
def cmd_build(a, rest):
    import compute_slices
    out = a.runs_dir / a.run_id
    if not a.geometry_only and "--refine-curb" not in rest:
        rest = [*rest, "--refine-curb"]       # refinement is what rejects bad fits; training data needs it
    if any(r in ("--frames", "--range") for r in rest):
        frame_args = []
    else:
        import data_loader
        sel = frames.select_frames(data_loader.load_cam0_to_world(a.root, a.seq), a.every_m, a.window_m,
                                   a.max_turn_deg, a.select_range)
        frames.summarize(sel, a.every_m)
        if a.skip_near:
            done = {f for run in a.skip_near for f in frames.frames_of_run(a.runs_dir / run)}
            before = len(sel["frames"])
            sel["frames"] = frames.drop_near_done(sel, done, a.every_m)
            print(f"skipped {before - len(sel['frames'])} of {before} selected frames that are within "
                  f"{a.every_m:g} m of a frame already done in {', '.join(a.skip_near)}; "
                  f"{len(sel['frames'])} new frames")
        if len(sel["frames"]) == 0:
            print("no frames selected", file=sys.stderr)
            return 1
        out.mkdir(parents=True, exist_ok=True)
        (out / "frames.txt").write_text(" ".join(map(str, sel["frames"])) + "\n")
        frames.plot(sel, out / "frames.png")
        if a.dry_run:
            print(f"dry run: {len(sel['frames'])} frames; wrote {out / 'frames.txt'} and {out / 'frames.png'}")
            return 0
        frame_args = ["--frames", *map(str, sel["frames"])]

    compute_slices.main([*rest, *frame_args, "--root", str(a.root), "--seq", a.seq, "--out", str(out),
                         *([] if a.verbose else ["--quiet"])])
    if not list(out.glob("*_slices.npz")):
        print("no slices were produced, so there is nothing to put in a manifest", file=sys.stderr)
        return 1
    rows = manifest.build_manifest([out], out / "manifest.csv", a.block_m, echo=lambda *_: None)
    rows = manifest.read_manifest(out / "manifest.csv")
    text = report.manifest_text(rows) + "\n\n" + report.candidates_text(out)
    report.manifest_plots(rows, out / "report")
    (out / "report" / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    print(f"\nwrote {out / 'manifest.csv'}\n      {out / 'report'}/  (summary.txt, heights_depth.png, slice_map.png)")
    return 0


# ----------------------------------------------------------------------------------------------- make
def split_folder_name(a):
    tiers = "all" if not a.tiers else "+".join(a.tiers)
    name = f"{tiers}_b{a.block_m:g}_g{a.gap_m:g}_s{a.seed}"
    return name + (f"_test-{a.test_drive.split('_drive_')[-1]}" if a.test_drive else "")


def cmd_make(a):
    out = a.out_root / a.name
    out.mkdir(parents=True, exist_ok=True)
    runs = [a.runs_dir / r for r in a.runs]
    manifest.build_manifest(runs, out / "manifest.csv", a.block_m, echo=lambda *_: None)
    rows = manifest.read_manifest(out / "manifest.csv")
    mtext = report.manifest_text(rows)
    report.manifest_plots(rows, out / "report")
    (out / "report" / "summary.txt").write_text(mtext + "\n")

    sha = manifest._sha256(out / "manifest.csv")
    tiers = None if a.tiers == ["all"] else a.tiers
    a.tiers = tiers
    split_name = a.split_name or split_folder_name(a)
    sdir = out / "splits" / split_name
    stext, _, _ = splits.make_splits(
        rows, sdir, block_m=a.block_m, gap_m=a.gap_m, fractions=a.fractions, dup_radius=a.dup_radius,
        seed=a.seed, tiers=tiers, test_drive=a.test_drive, manifest_sha256=sha, name=split_name)
    (out / "dataset.json").write_text(json.dumps(dict(
        format_version=1, name=a.name, runs=a.runs, manifest_sha256=sha, n_rows=len(rows),
        updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        git=manifest.git_state(), seq=sorted({r["seq"] for r in rows})), indent=2) + "\n")
    print(mtext + f"\n\n=== split {split_name} ===\n" + stext)
    print(f"\nwrote {out}/\n  manifest.csv, report/ (heights_depth.png, slice_map.png, summary.txt)\n"
          f"  splits/{split_name}/ (splits.csv, split_map.png, split_summary.txt)")
    print(f"browse it:  python -m dataset browse {a.name} --split {split_name}")
    return 0


# ----------------------------------------------------------------------------------------------- browse
def cmd_browse(a):
    base = a.out_root / a.name
    if not (base / "manifest.csv").is_file():
        print(f"no dataset at {base}", file=sys.stderr)
        return 2
    sdir = None
    if a.split:
        sdir = base / "splits" / a.split
    else:
        found = sorted((base / "splits").glob("*/splits.csv"), key=lambda p: p.stat().st_mtime)
        sdir = found[-1].parent if found else None
        if sdir:
            print(f"using the most recent split: {sdir.name}")
    splits_csv = (sdir / "splits.csv") if sdir and (sdir / "splits.csv").is_file() else None
    browse.run(base / "manifest.csv", splits_csv, a.port, not a.no_open)
    return 0


# ----------------------------------------------------------------------------------------------- parser
def parser():
    ap = argparse.ArgumentParser(prog="python -m dataset", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="slice frames of a drive into outputs/runs/RUN_ID (extra options go to compute_slices.py)")
    b.add_argument("run_id", help="name of the run folder under --runs-dir")
    b.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
    b.add_argument("--seq", default=DEFAULT_SEQ, help="the drive")
    b.add_argument("--runs-dir", type=Path, default=OUTPUTS / "runs")
    b.add_argument("--select-range", type=int, nargs=2, metavar=("START", "STOP"),
                   help="only choose frames START <= f < STOP (default: the whole drive)")
    b.add_argument("--skip-near", nargs="+", metavar="RUN_ID",
                   help="don't pick frames within --every-m metres of a frame these earlier runs already did")
    b.add_argument("--every-m", type=float, default=3.0)
    b.add_argument("--window-m", type=float, default=10.0)
    b.add_argument("--max-turn-deg", type=float, default=10.0)
    b.add_argument("--block-m", type=float, default=manifest.DEFAULT_BLOCK_M)
    b.add_argument("--geometry-only", action="store_true", help="skip --refine-curb (not for training data)")
    b.add_argument("--dry-run", action="store_true", help="choose frames, write frames.txt/frames.png and stop")
    b.add_argument("--verbose", action="store_true", help="print every loading/saving message")

    m = sub.add_parser("make", help="combine runs into outputs/datasets/NAME and split them")
    m.add_argument("name")
    m.add_argument("--runs", nargs="+", required=True, metavar="RUN_ID")
    m.add_argument("--runs-dir", type=Path, default=OUTPUTS / "runs")
    m.add_argument("--out-root", type=Path, default=OUTPUTS / "datasets")
    m.add_argument("--tiers", nargs="+", default=["raised_curb"], metavar="TIER",
                   help="evidence tiers to split and train on (default raised_curb; 'all' for every row)")
    m.add_argument("--block-m", type=float, default=100.0, help="map block size for the split (m)")
    m.add_argument("--gap-m", type=float, default=30.0, help="photos closer than this to a higher-priority split are dropped")
    m.add_argument("--fractions", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    m.add_argument("--dup-radius", type=float, default=2.0)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--test-drive", metavar="SEQ", help="hold this whole drive out as the test set")
    m.add_argument("--split-name", help="folder name for this split (default: built from the settings)")

    w = sub.add_parser("browse", help="click through a dataset on a map, with photos and fits")
    w.add_argument("name")
    w.add_argument("--out-root", type=Path, default=OUTPUTS / "datasets")
    w.add_argument("--split", help="split folder name (default: the most recent)")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--no-open", action="store_true")
    return ap


def main(argv=None):
    ap = parser()
    a, rest = ap.parse_known_args(argv)
    if a.command != "build" and rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    try:
        if a.command == "build":
            return cmd_build(a, rest)
        if a.command == "make":
            return cmd_make(a)
        return cmd_browse(a)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
