"""
How repeatable are the curb heights? Same spot, measured from different photos.

With even spacing, every slice sits at a world-fixed station (ids like "left_38.0"), so consecutive
frames measure the same piece of curb from different distances with different points. This reads the
.npz files run_slicer.py wrote, groups slices by station, and reports:

    1. failure rate    how many slices get a quality flag (slice_computation/quality.py)
    2. repeatability   per station, the spread of the step over the frames that saw it
    3. vs distance     how far each measurement is from its station's median, by camera distance
    4. worst stations  the largest spreads, to look at in the viewer

Flagged slices are left out of 2-4. Everything also goes into a CSV (one row per slice).

Run from src/ after slicing consecutive frames, e.g.:

    python run_slicer.py --range 370 420 2 --along-length 1
    python compare_frames.py ../outputs/slices

Reading it:
    median spread ≲ 1 cm      the method is precise: a station's height doesn't depend on the photo
    spread growing with distance  trust slices only up to where it's still small (--max-distance)
    a few large spreads       look at those stations: driveways, occlusion, wrong fits
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from slice_computation import quality, slices_io


def collect(folder):
    """One row per slice from every even-spacing .npz in folder."""
    rows, settings_seen = [], set()
    for f in sorted(Path(folder).glob("*_slices.npz")):
        try:
            meta, slices = slices_io.load(f)
        except ValueError as e:
            print(f"  skipped {f.name}: {e}")
            continue
        if meta["settings"].get("positions") != "even_spacing":
            print(f"  skipped {f.name}: not even spacing (station ids only match with even spacing)")
            continue
        settings_seen.add(tuple(sorted(meta["settings"].items())))
        for s in slices:
            sid = str(s["site_id"])
            m = re.match(r"(left|right)_(-?[\d.]+)$", sid)
            rows.append(dict(seq=meta["seq"], cam=int(meta["cam_id"]), frame=meta["frame"], site_id=sid,
                             side=m.group(1) if m else s["side"], station=float(m.group(2)) if m else np.nan,
                             depth=float(s["site_depth"]), step_cm=float(s["step_cm"]),
                             ramp_width_cm=float(s["ramp_width_cm"]), flags=quality.flags(s)))
    if len(settings_seen) > 1:
        print("  WARNING: files with different settings are mixed:")
        for st in settings_seen:
            print("   ", dict(st))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", default=Path.cwd().parent / "outputs" / "slices")
    ap.add_argument("--csv", type=Path, default=None, help="default: <folder>/repeatability.csv")
    ap.add_argument("--min-frames", type=int, default=3, help="stations seen by fewer frames are not compared")
    ap.add_argument("--depth-bin", type=float, default=5.0, help="m per distance bin in table 3")
    a = ap.parse_args(argv)

    rows = collect(a.folder)
    if not rows:
        print("no even-spacing slices found")
        return 1
    frames = sorted({r["frame"] for r in rows})
    print(f"\n{len(rows)} slices from {len(frames)} frames ({frames[0]}–{frames[-1]})")

    # 1. failure rate
    flagged = [r for r in rows if r["flags"]]
    print(f"\n1. FAILURE RATE: {len(flagged)} of {len(rows)} slices flagged ({100 * len(flagged) / len(rows):.1f} %)")
    counts = defaultdict(int)
    for r in flagged:
        for fl in r["flags"]:
            counts[fl] += 1
    for fl, n in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"   {fl:<14} {n}")

    # 2. repeatability per station (unflagged only)
    by_station = defaultdict(list)
    for r in rows:
        if not r["flags"]:
            by_station[(r["seq"], r["cam"], r["site_id"])].append(r)
    stations = {k: v for k, v in by_station.items() if len(v) >= a.min_frames}
    for v in by_station.values():
        med = np.median([r["step_cm"] for r in v])
        for r in v:
            r["station_median"], r["deviation_cm"] = med, r["step_cm"] - med
    if not stations:
        print(f"\nno station was seen by {a.min_frames}+ frames: slice more consecutive frames")
    else:
        spread = {k: np.ptp([r["step_cm"] for r in v]) for k, v in stations.items()}
        sp = np.array(list(spread.values()))
        print(f"\n2. REPEATABILITY: {len(stations)} stations seen by {a.min_frames}+ frames "
              f"(median {np.median([len(v) for v in stations.values()]):.0f} frames each)")
        print(f"   spread (max − min of the step over frames): median {np.median(sp):.2f} cm, "
              f"90th percentile {np.percentile(sp, 90):.2f} cm")
        print(f"   stations with spread < 1 cm: {np.mean(sp < 1) * 100:.0f} %   < 2 cm: {np.mean(sp < 2) * 100:.0f} %")
        devs = np.array([abs(r["deviation_cm"]) for v in stations.values() for r in v])
        print(f"   |measurement − station median|: median {np.median(devs):.2f} cm, "
              f"90th percentile {np.percentile(devs, 90):.2f} cm")

        # 3. vs camera distance
        print(f"\n3. DEVIATION FROM THE STATION MEDIAN, BY CAMERA DISTANCE")
        print(f"   {'distance':>10}  {'n':>5}  {'median':>7}  {'90th pct':>8}")
        meas = [r for v in stations.values() for r in v]
        depth = np.array([r["depth"] for r in meas])
        dev = np.array([abs(r["deviation_cm"]) for r in meas])
        for lo in np.arange(np.floor(depth.min() / a.depth_bin) * a.depth_bin, depth.max(), a.depth_bin):
            m = (depth >= lo) & (depth < lo + a.depth_bin)
            if m.any():
                print(f"   {lo:4.0f}–{lo + a.depth_bin:<4.0f} m  {m.sum():5d}  {np.median(dev[m]):6.2f}   "
                      f"{np.percentile(dev[m], 90):7.2f}   cm")

        # 4. worst stations
        print(f"\n4. LARGEST SPREADS (look at these in the viewer)")
        for k in sorted(spread, key=spread.get, reverse=True)[:10]:
            v = sorted(stations[k], key=lambda r: r["frame"])
            vals = "  ".join(f"{r['frame']}:{r['step_cm']:.1f}@{r['depth']:.0f}m" for r in v)
            print(f"   {k[2]:<12} spread {spread[k]:5.1f} cm   frame:step@distance  {vals}")

    # CSV: one row per slice
    csv = a.csv or a.folder / "repeatability.csv"
    cols = ["seq", "cam", "site_id", "side", "station", "frame", "depth", "step_cm", "ramp_width_cm",
            "station_median", "deviation_cm", "flags"]
    with open(csv, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in sorted(rows, key=lambda r: (r["seq"], r["side"], r["station"], r["frame"])):
            vals = [r.get(c, "") for c in cols]
            vals[-1] = ";".join(r["flags"])
            f.write(",".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in vals) + "\n")
    print(f"\nall slices -> {csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())