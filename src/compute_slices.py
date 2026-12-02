"""
Compute curb slices for one or more KITTI-360 frames and save one .npz per frame.

Run from src/:

    python compute_slices.py --frames 250 325
    python compute_slices.py --range 200 400 25        # frames 200, 225, ..., 375
    python compute_slices.py --frames 250 --out ../outputs/runs/my_run   # a named run (see below)
    python curb_viewer.py ../outputs/slices/<file>.npz  # then look at a result

Frames that can't be loaded (no pose, no static chunk) or give no fit are reported and skipped.

A "run" is just an output folder. Next to the results this script writes run.json: the command, all
settings, the git commit, the frames and what each one gave. Running again into the same folder adds
another entry to run.json instead of replacing the old one. run.json is not read by the slicing
code, the viewer or the annotation tools, so it never changes a result; build_manifest.py uses it.
For training data, give each run its own folder: ../outputs/runs/<run_id>/.
"""
import argparse
import contextlib
import datetime
import io
import json
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

import slice_pipeline as sp

RUN_FILE = "run.json"
RUN_FORMAT_VERSION = 1


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--frames", type=int, nargs="+", help="explicit frame numbers")
    which.add_argument("--range", type=int, nargs=3, metavar=("START", "STOP", "STEP"),
                       help="frames START, START+STEP, ... (< STOP)")
    ap.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
    ap.add_argument("--seq", default=sp.DEFAULT_SEQ)
    ap.add_argument("--split", default=sp.DEFAULT_SPLIT)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--n", type=int, default=15, help="number of camera-depth bands")
    ap.add_argument("--candidates", type=int, default=None,
                    help="candidate budget per band (default: 12 with balanced refinement, otherwise 5)")
    ap.add_argument("--seed", type=int, default=0, help="-1 = random every run (like the notebook)")
    ap.add_argument("--road-id", type=int, default=sp.ROAD_ID)
    ap.add_argument("--sidewalk-id", type=int, default=sp.SIDEWALK_ID)
    ap.add_argument("--context-max", type=int, default=40_000, help="max LiDAR context points saved")
    ap.add_argument("--out", type=Path, default=Path.cwd().parent / "outputs" / "slices")
    ap.add_argument("--spacing", type=float, default=None, metavar="M",
                    help="even spacing: one slice every M metres along each curb, at stations that are the same in "
                         "every photo of the drive, instead of --n depth bands (use with --min-depth/--max-depth; "
                         "3 and 20 m if not given)")
    ap.add_argument("--spacing-offset", type=float, default=0.0, metavar="M",
                    help="with --spacing: shift the stations by M metres (default 0)")
    ap.add_argument("--quiet", action="store_true",
                    help="one progress line and a short summary instead of per-frame messages")
    sp.add_fitting_arguments(ap)
    args = ap.parse_args(argv)
    try:
        sp.fitting_kwargs(args)
        sp.candidate_budget(args.candidates, args.refine_curb, args.validation_mode)
    except ValueError as exc:
        ap.error(str(exc))
    if args.spacing is not None and not args.spacing > 0:
        ap.error("--spacing must be positive")
    if args.spacing is None and args.spacing_offset:
        ap.error("--spacing-offset needs --spacing")
    return args


def show_progress(done, total, frame, status, t0):
    """One updating line (or a plain line every 10 frames when output is not a terminal)."""
    elapsed = time.time() - t0
    eta = elapsed / done * (total - done) if done else 0
    text = (f"[{done:{len(str(total))}d}/{total}] frame {frame:5d}  {status[:22]:<22} "
            f"elapsed {int(elapsed) // 60}:{int(elapsed) % 60:02d}  ETA {int(eta) // 60}:{int(eta) % 60:02d}")
    if sys.stdout.isatty():
        print("\r" + text, end="\x1b[K", flush=True)
    elif done % 10 == 0 or done == total:
        print(text, flush=True)


def git_state(repo=None):
    """Commit and whether the working tree has uncommitted changes; None values if git isn't available."""
    repo = Path(repo or __file__).resolve().parent
    def run(*cmd):
        return subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True, text=True, timeout=10)
    try:
        commit = run("rev-parse", "HEAD")
        if commit.returncode != 0:
            return dict(commit=None, dirty=None)
        # ignore untracked files and __pycache__: only changes to tracked code can change results
        status = run("status", "--porcelain", "--untracked-files=no")
        dirty = [line for line in status.stdout.splitlines() if "__pycache__" not in line]
        return dict(commit=commit.stdout.strip(), dirty=bool(dirty))
    except (OSError, subprocess.SubprocessError):
        return dict(commit=None, dirty=None)


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_run_file(out_dir, invocation):
    """Add one invocation to <out_dir>/run.json (created if missing). Never touches result files."""
    out_dir = Path(out_dir)
    path = out_dir / RUN_FILE
    record = None
    if path.is_file():
        try:
            record = json.loads(path.read_text())
        except ValueError:
            path.rename(path.with_name(f"{RUN_FILE}.unreadable"))
    if not isinstance(record, dict) or "invocations" not in record:
        record = dict(format_version=RUN_FORMAT_VERSION, run_id=out_dir.resolve().name, invocations=[])
    record["invocations"].append(_jsonable(invocation))
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n")
    return path


def main(argv=None):
    started = datetime.datetime.now(datetime.timezone.utc)
    command = ["python", Path(sys.argv[0]).name, *(sys.argv[1:] if argv is None else argv)]
    a = parse_args(argv)
    frames = a.frames if a.frames else list(range(*a.range))
    seed = None if a.seed < 0 else a.seed
    fit_kwargs = sp.fitting_kwargs(a)
    print(f"{len(frames)} frame(s) -> {a.out}")
    drive_path = None
    if a.spacing is not None:
        import data_loader
        from slice_computation import positions
        drive_path = positions.drive_path(data_loader.load_cam0_to_world(a.root, a.seq))
        print(f"Even spacing: one slice every {a.spacing:g} m along each curb (offset {a.spacing_offset:g} m)")
    if a.refine_curb:
        print(f"Refinement mode: {a.validation_mode}; image-supported boundary heights "
              "and resolved raised curbs are reported separately")

    rows, written, frame_log, notes = [], [], [], []
    t0 = time.time()
    for frame in frames:
        buffer = io.StringIO()
        with (contextlib.redirect_stdout(buffer) if a.quiet else contextlib.nullcontext()):
            fr = dict(seq=a.seq, cam_id=a.cam, frame=frame)
            results = []
            try:
                fr = sp.load_frame(a.root, a.seq, a.split, a.cam, frame)
                results = sp.run_slices(fr, a.road_id, a.sidewalk_id, a.n, a.candidates, seed,
                                        spacing_m=a.spacing, spacing_offset_m=a.spacing_offset, path=drive_path,
                                        **fit_kwargs)
                good = [r for r in results if r["result"] is not None]
                if a.refine_curb:
                    report = sp.save_candidate_report(fr, results, a.out, fit_config=fit_kwargs)
                if not good:
                    retired = sp.retire_stale_frame_output(a.out, a.seq, a.cam, frame)
                    if retired is not None:
                        print(f"  preserved previous result outside the viewer's file pattern: {retired}")
                    empty = "no supported boundaries" if a.validation_mode == "balanced" else "no validated curbs"
                    rows.append((frame, empty if a.refine_curb else "no fits", "", ""))
                    frame_log.append(dict(frame=frame, status="no_fits", n_fits=0, n_bands=len(results)))
                else:
                    path = sp.save_frame(fr, results, a.out, a.road_id, a.sidewalk_id, context_max=a.context_max)
                    sides = [r["side"] for r in good]
                    h = np.array([r["height_cm"] for r in good])
                    rows.append((frame, f"{len(good)}/{len(results)} fits",
                                 f"L {sides.count('left')} / R {sides.count('right')}",
                                 f"{np.min(h):.1f}–{np.max(h):.1f} cm"))
                    written.append(path)
                    frame_log.append(dict(frame=frame, status="ok", n_fits=len(good), n_bands=len(results),
                                          n_left=sides.count("left"), n_right=sides.count("right"),
                                          height_cm_min=float(np.min(h)), height_cm_max=float(np.max(h)),
                                          file=Path(path).name))
            except Exception as e:
                retired = sp.retire_stale_frame_output(a.out, a.seq, a.cam, frame)
                if retired is not None:
                    print(f"  preserved previous result outside the viewer's file pattern: {retired}")
                if a.refine_curb:
                    try:
                        report = sp.save_candidate_report(fr, results, a.out,
                                                          error=f"{type(e).__name__}: {e}", fit_config=fit_kwargs)
                        print(f"  candidate report: {report}")
                    except Exception as report_error:
                        print(f"  could not write candidate report: {report_error}")
                rows.append((frame, f"FAILED: {type(e).__name__}: {e}", "", ""))
                frame_log.append(dict(frame=frame, status="failed", error=f"{type(e).__name__}: {e}"))
                if not isinstance(e, (KeyError, ValueError, FileNotFoundError)):
                    traceback.print_exc()
        notes += [ln.strip() for ln in buffer.getvalue().splitlines() if "preserved previous" in ln]
        if a.quiet:
            show_progress(len(frame_log), len(frames), frame, rows[-1][1], t0)
    if a.quiet:
        counts = Counter(entry["status"] for entry in frame_log)
        total = sum(entry.get("n_fits", 0) for entry in frame_log)
        print(f"\n{len(frames)} frames: {counts.get('ok', 0)} with fits, {counts.get('no_fits', 0)} without, "
              f"{counts.get('failed', 0)} failed; {total} slices saved in {time.time() - t0:.0f} s")
        for entry in frame_log:
            if entry["status"] == "failed":
                print(f"  frame {entry['frame']}: {entry['error']}")
        for note in notes:
            print(f"  {note}")
    else:
        print("\n frame  result            sides          heights")
        for frame, res, sides, h in rows:
            print(f" {frame:5d}  {res:<16}  {sides:<13}  {h}")

    try:
        run_file = write_run_file(a.out, dict(
            created_at=started.isoformat(timespec="seconds"),
            finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            command=command, args=vars(a), fit_kwargs=fit_kwargs, git=git_state(),
            n_frames=len(frames), n_frames_with_fits=len(written), frames=frame_log))
        print(f"\nrun record: {run_file}")
    except OSError as exc:
        print(f"\ncould not write {RUN_FILE}: {exc}")

    if written:
        print(f"\nview with:\n  python curb_viewer.py {written[0]}")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())