"""
Where do the slices of one frame get lost, per side? Run from src/:

    python diagnose_even_spacing.py --frames 250 --refine-curb --spacing 1 --min-depth 3 --max-depth 20

Prints, for the frame:
  1. which semantic labels the visible LiDAR points have on the left / right of the camera
  2. per camera-depth bin and side: road points, sidewalk points, boundary points (road within 0.3 m of sidewalk)
  3. per site (target depth, side): how many candidate anchors, and why each attempt was rejected
  4. with --refine-curb the same run again WITHOUT refinement (geometry only), to see if the image check drops a side
and saves a top-down picture (camera lateral x vs depth) to --png: road / sidewalk / boundary points,
the candidate anchors and the accepted fits.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import data_loader
import slice_pipeline as sp
from slice_computation import positions


def label_table(fr):
    sem = fr["cloud"]["semantic"][fr["idx"]]
    xyz = np.asarray(fr["cloud"]["xyz"])[fr["idx"]]
    w2c = np.linalg.inv(np.asarray(fr["cam_to_world"], float))
    cx = xyz @ w2c[0, :3] + w2c[0, 3]
    print("\n1. visible points per semantic label (ids: road=%d, sidewalk=%d)" % (sp.ROAD_ID, sp.SIDEWALK_ID))
    print("   label    left   right")
    for lab in sorted(set(sem.tolist())):
        m = sem == lab
        tag = " <- road" if lab == sp.ROAD_ID else " <- sidewalk" if lab == sp.SIDEWALK_ID else ""
        print(f"   {lab:5d} {int((m & (cx < 0)).sum()):7d} {int((m & (cx >= 0)).sum()):7d}{tag}")
    return cx


def depth_table(fr, lo, hi, step=2.0, edge_radius=0.3):
    from scipy.spatial import cKDTree
    z, idx = fr["z"], fr["idx"]
    sem = fr["cloud"]["semantic"][idx]
    xyz = np.asarray(fr["cloud"]["xyz"])[idx]
    w2c = np.linalg.inv(np.asarray(fr["cam_to_world"], float))
    cx = xyz @ w2c[0, :3] + w2c[0, 3]
    road = np.flatnonzero(sem == sp.ROAD_ID)
    side = np.flatnonzero(sem == sp.SIDEWALK_ID)
    edge = np.zeros(len(sem), bool)
    if len(road) and len(side):
        d, _ = cKDTree(xyz[side, :2]).query(xyz[road, :2], distance_upper_bound=edge_radius)
        edge[road[np.isfinite(d)]] = True
    print(f"\n2. points per camera-depth bin (boundary = road within {edge_radius} m of sidewalk)")
    print("   depth        |  LEFT road sidewalk boundary |  RIGHT road sidewalk boundary")
    for a in np.arange(lo, hi, step):
        m = (z >= a) & (z < a + step)
        row = []
        for s in (cx < 0, cx >= 0):
            row.append(f"{int((m & s & (sem == sp.ROAD_ID)).sum()):6d} {int((m & s & (sem == sp.SIDEWALK_ID)).sum()):8d} "
                       f"{int((m & s & edge).sum()):8d}")
        print(f"   {a:5.1f}-{a + step:5.1f} | {row[0]} | {row[1]}")
    return edge, cx


def site_table(results, title):
    print(f"\n{title}")
    print("   site          cands  fit  fitted_depth  attempts -> stage:reason")
    per_side = defaultdict(lambda: [0, 0])
    for r in results:
        sm = r["candidate_sampling"]
        side = sm.get("requested_side", "?")
        ok = r["result"] is not None
        per_side[side][0] += 1
        per_side[side][1] += ok
        why = Counter(f"{a.get('stage')}:{a.get('reason')}" for a in r["candidate_attempts"] if a.get("decision") != "accepted")
        cd = r["camera_depth_m"]
        steps = [round(a["initial_height_cm"], 1) for a in r["candidate_attempts"] if "initial_height_cm" in a]
        print(f"   {sm.get('site_id', '?'):<12} {sm.get('proposed', len(r['candidate_attempts'])):5d}  "
              f"{'yes' if ok else ' - '}  {'' if cd is None else format(cd, '8.2f'):>12}  "
              f"initial step cm {steps}  {dict(why) if why else ''}")
    for side, (n, ok) in sorted(per_side.items()):
        print(f"   => {side}: {ok}/{n} sites fitted")


def spacing_table(results, title, spacing):
    """Per side: the real distance (m) between the saved slices of neighbouring stations, and which stations have
    no site (curb line gap, no boundary point within the snap radius, outside the depth limits) or no fit.
    Uses the fitted slice centre (result["mean"], on the curb line at the anchor's station)."""
    print(f"\n{title}")
    for side in ("left", "right"):
        rows = [r for r in results if r["candidate_sampling"].get("requested_side") == side]
        rows.sort(key=lambda r: r["candidate_sampling"]["station_m"])
        if not rows:
            print(f"   {side}: no sites at all")
            continue
        st = np.array([r["candidate_sampling"]["station_m"] for r in rows])
        grid = np.arange(st.min(), st.max() + 1e-9, spacing)
        no_site = [g for g in grid if np.min(np.abs(st - g)) > 1e-6]
        fitted = [r for r in rows if r["result"] is not None]
        print(f"   {side}: stations {st.min():.1f}-{st.max():.1f} m, {len(rows)} sites, {len(fitted)} with a saved slice")
        gaps, prev, prev_st = [], None, None
        for r in rows:
            if r["result"] is None:
                prev = None
                continue
            pos = np.asarray(r["result"]["mean"], float)[:2]
            s = r["candidate_sampling"]["station_m"]
            if prev is not None and abs(s - prev_st - spacing) < 1e-6:
                gaps.append(float(np.linalg.norm(pos - prev)))
            prev, prev_st = pos, s
        if gaps:
            g = np.array(gaps)
            print(f"      distance between slices of ADJACENT stations (step {spacing:g} m): "
                  f"min {g.min():.2f}  median {np.median(g):.2f}  max {g.max():.2f}  ({len(g)} pairs)")
        miss = [r["candidate_sampling"]["station_m"] for r in rows if r["result"] is None]
        print(f"      stations with no site ({len(no_site)}): {', '.join(f'{m:g}' for m in no_site) if no_site else '-'}")
        print(f"      stations with a site but no slice ({len(miss)}): {', '.join(f'{m:g}' for m in miss) if miss else '-'}")


def rgb_table(results):
    """The numbers behind the RGB check, for every attempt that got that far (see curb_rgb_edges._validate_edge_profile).
    Thresholds: peak >= 2*flank + 0.003, peak - flank >= 0.012, peak near the top >= 0.015, coherent >= 0.67, align >= 0.7."""
    print("\n6. RGB edge numbers per attempt (needs: peak-flank >= 0.012 and peak >= 2*flank+0.003; coherent >= 0.67; align >= 0.7)")
    print("   site          att  verdict                               peak   flank  contrast  coher  align  rival  offset_px")
    for r in results:
        sm = r["candidate_sampling"]
        for k, a in enumerate(r["candidate_attempts"], start=1):
            e = a.get("rgb_edge") or {}
            if not e:
                continue
            f = lambda key, w=6: ("-" if e.get(key) is None else format(e[key], f".{3}f")).rjust(w)
            print(f"   {sm.get('site_id', '?'):<12} {k:3d}  {str(e.get('reason')):<36} {f('peak_gradient')} {f('flank_gradient')} "
                  f"{f('peak_contrast', 8)} {f('coherent_fraction', 5)} {f('gradient_alignment', 5)} {f('competing_gradient', 5)} "
                  f"{f('peak_offset_px', 8)}")


def rgb_picture(fr, results, path):
    """The photo with the image strip each attempt's edge check looked at: green = accepted, red = rejected."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = plt.imread(str(fr["img_path"]))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.imshow(img)
    seen = set()
    for r in results:
        side = r["candidate_sampling"].get("requested_side")
        for a in r["candidate_attempts"]:
            e = a.get("rgb_edge") or {}
            uv = np.asarray(e.get("image_support_uv", []), float).reshape(-1, 2)
            if not len(uv):
                continue
            ok = a.get("decision") == "accepted"
            ax.plot(uv[:, 0], uv[:, 1], "-", c="lime" if ok else "red", lw=2)
            if (side, ok) not in seen:
                seen.add((side, ok))
            c = uv.mean(axis=0)
            ax.text(c[0], c[1] - 6, f"{side[0].upper()}{r['candidate_sampling']['target_depth_m']:.0f}", color="yellow", fontsize=7)
    ax.set_title(f"frame {fr['frame']}: image strips of the RGB check (green accepted, red rejected; L/R + target depth)")
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"picture: {path}")


def picture(fr, results, edge, cx, path, lo, hi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z, idx = fr["z"], fr["idx"]
    sem = fr["cloud"]["semantic"][idx]
    xyz = np.asarray(fr["cloud"]["xyz"])[idx]
    w2c = np.linalg.inv(np.asarray(fr["cam_to_world"], float))
    fig, ax = plt.subplots(figsize=(7, 10))
    near = (z > 0) & (z < hi + 5)
    ax.scatter(cx[near], z[near], s=1, c="#cccccc", label="other visible")
    for lab, col, name in ((sp.ROAD_ID, "#4477aa", "road"), (sp.SIDEWALK_ID, "#ddaa33", "sidewalk")):
        m = near & (sem == lab)
        ax.scatter(cx[m], z[m], s=2, c=col, label=name)
    m = near & edge
    ax.scatter(cx[m], z[m], s=3, c="k", label="boundary points")

    def cam(p_xy, zz):
        p = np.column_stack((p_xy, np.full(len(p_xy), zz)))
        pc = p @ w2c[:3, :3].T + w2c[:3, 3]
        return pc[:, 0], pc[:, 2]
    ground_z = float(np.median(xyz[sem == sp.ROAD_ID, 2])) if (sem == sp.ROAD_ID).any() else 0.0
    first = True
    for r in results:
        for a in r["candidate_attempts"]:
            x, d = cam(np.asarray([a["anchor_xy"]]), ground_z)
            ax.scatter(x, d, s=40, marker="x", c="red", label="candidate anchors" if first else None)
            first = False
        if r["result"] is not None:
            x, d = cam(np.asarray([r["anchor"]]), ground_z)
            ax.scatter(x, d, s=90, marker="o", facecolors="none", edgecolors="green", linewidths=2, label="accepted")
    for t in np.arange(lo, hi + 1e-9, 2):
        ax.axhline(t, c="k", lw=0.2)
    ax.axvline(0, c="k", lw=0.5)
    ax.set_xlabel("camera x (m)   <- left | right ->")
    ax.set_ylabel("camera depth z (m)")
    ax.set_aspect("equal")
    ax.set_ylim(0, hi + 5)
    ax.legend(loc="upper right", fontsize=7, markerscale=3)
    ax.set_title(f"frame {fr['frame']}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"\npicture: {path}")


def diagnose(fr, fit_kwargs, spacing, path, offset=0.0, png=None, bands=0, band_candidates=1):
    lo = 3.0 if fit_kwargs["min_depth_m"] is None else fit_kwargs["min_depth_m"]
    hi = 20.0 if fit_kwargs["max_depth_m"] is None else fit_kwargs["max_depth_m"]
    print(f"frame {fr['frame']}: {len(fr['z'])} visible points, depth {fr['z'].min():.1f}-{fr['z'].max():.1f} m")
    label_table(fr)
    edge, cx = depth_table(fr, lo, hi)
    run = dict(spacing_m=spacing, spacing_offset_m=offset, path=path)
    results = sp.run_slices(fr, **run, **fit_kwargs)
    site_table(results, "3. sites as run" + (" (with --refine-curb)" if fit_kwargs["refine_curb"] else " (geometry only)"))
    geo_results = None
    if fit_kwargs["refine_curb"]:
        geo_results = sp.run_slices(fr, **run, **dict(fit_kwargs, refine_curb=False))
        site_table(geo_results, "4. the same sites WITHOUT refinement (geometry only)")
    if bands:
        old = sp.run_slices(fr, n=bands, candidate_num=band_candidates, **fit_kwargs)
        got = Counter(r["camera_side"] for r in old if r["result"] is not None)
        print(f"\n5. OLD depth-band method, n={bands}, {band_candidates} candidate(s) per band: "
              f"{sum(got.values())}/{len(old)} bands fitted, left {got.get('left', 0)} / right {got.get('right', 0)}")
    if fit_kwargs["refine_curb"]:
        rgb_table(results)
    spacing_table(results, "7. real spacing of the saved slices" + (" (with --refine-curb)" if fit_kwargs["refine_curb"] else ""), spacing)
    if geo_results is not None:
        spacing_table(geo_results, "8. real spacing of the slices WITHOUT refinement (geometry only)", spacing)
    if png:
        picture(fr, results, edge, cx, png, lo, hi)
        if fit_kwargs["refine_curb"]:
            try:
                rgb_picture(fr, results, Path(png).with_name(Path(png).stem + "_rgb.png"))
            except Exception as exc:
                print(f"(no RGB picture: {type(exc).__name__}: {exc})")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
    ap.add_argument("--seq", default=sp.DEFAULT_SEQ)
    ap.add_argument("--split", default=sp.DEFAULT_SPLIT)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--spacing", type=float, default=2.0, help="metres between stations along each curb")
    ap.add_argument("--spacing-offset", type=float, default=0.0)
    ap.add_argument("--bands", type=int, default=0, help="also run the old depth-band method with N bands, 1 candidate each (default: skip)")
    ap.add_argument("--png", type=Path, default=None, help="default ../outputs/diagnose_frame<N>.png")
    sp.add_fitting_arguments(ap)
    a = ap.parse_args(argv)
    fit_kwargs = sp.fitting_kwargs(a)
    print(f"diagnose_even_spacing: frames {a.frames}, root {a.root}, seq {a.seq}, spacing {a.spacing} m", flush=True)
    path = positions.drive_path(data_loader.load_cam0_to_world(a.root, a.seq))
    for frame in a.frames:
        print(f"loading frame {frame} ...", flush=True)
        fr = sp.load_frame(a.root, a.seq, a.split, a.cam, frame)
        png = a.png or Path.cwd().parent / "outputs" / f"diagnose_frame{frame}.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        diagnose(fr, fit_kwargs, a.spacing, path, a.spacing_offset, png, a.bands)


if __name__ == "__main__":
    main()