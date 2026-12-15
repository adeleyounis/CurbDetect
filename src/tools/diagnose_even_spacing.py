"""
Where do the slices of one frame get lost, per side? Run from src/:

    python diagnose_even_spacing.py --frames 250 380 --refine-curb --spacing 1 --slice-half-width 0.5 --min-depth 4 --max-depth 16

Prints, for each frame:
  0. what the site sampler found BEFORE any fitting (boundary points, curb-line bins, stations skipped and why, and which
     label lies right next to the road edge on each side: sidewalk, or parking / terrain / ground ...)
  1. which semantic labels the visible LiDAR points have on the left / right of the camera
  2. per camera-depth bin and side: road points, sidewalk points, boundary points (road within 0.3 m of sidewalk)
  3. per site (target depth, side): how many candidate anchors, and why each attempt was rejected
  4. with --refine-curb the same run again WITHOUT refinement (geometry only), to see if the image check drops a side
  3b. for every interior_fit failure: which check failed and the numbers (points, flatness in cm, ...)
  6. the numbers behind every RGB-check verdict
  7/8. the real spacing of the saved slices
and saves everything into ONE folder (--out-dir, default ../outputs/diagnose), per frame N:
  frame_<N>_photo.png    the photo with EVERY site marked and coloured by what happened to it, plus a table of all sites
                         underneath (side, depth, initial step, outcome, RGB numbers)
  frame_<N>_profiles.png the cross-section of every site (height vs distance across the curb, road blue, sidewalk orange):
                         what the lidar actually shows at each site, with the windows the interior fit uses shaded
  frame_<N>_topdown.png  the top-down picture (camera lateral x vs depth)
  sites_frame<N>.csv     one row per attempt, with the same numbers
After the last frame it adds up the outcomes over ALL frames in the folder (reason_tally.csv), so frames from earlier
runs count too. That table is the answer to "which check removes the most real curbs".
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from slice_computation import rgb_refinement
from dataset import data_loader
import slice_computation.pipeline as sp
from slice_computation import positions

# outcome -> (short code on the photo, colour). Matched on the full "stage:reason", or on the stage for geometry_validation.
OUTCOME_STYLE = {
    "accepted": ("ok", "#00e676"),
    "accepted*": ("ok*", "#b2ff59"),      # accepted only because RGB thresholds were relaxed (--rgb-*)
    "interior_fit:insufficient_reliable_surface_support": ("int", "#d500f9"),
    "geometry_validation": ("geo", "#a1887f"),
    "rgb_validation:occluded_edge": ("occ", "#ff9100"),
    "rgb_validation:ambiguous_parallel_edges": ("amb", "#ff1744"),
    "rgb_validation:no_local_edge_contrast": ("ctr", "#00e5ff"),
    "rgb_validation:weak_or_incoherent_edge": ("weak", "#ffea00"),
    "rgb_validation:edge_not_at_projected_top": ("top", "#ff80ab"),
    "rgb_validation:edge_at_search_boundary": ("bnd", "#ffffff"),
}
CLEAR_STEP_CM = 7.0      # a lidar-only height this big counts as a clear curb step in the tally
CSV_FIELDS = ["frame", "side", "site_id", "station_m", "target_depth_m", "camera_depth_m", "attempt", "outcome", "initial_cm",
              "refit_cm", "peak", "flank", "contrast", "coherent", "alignment", "rival", "peak_offset_px", "hidden", "known",
              "nearer_by_median_m", "interior_detail", "rescued_from"]


def outcome_of(a):
    if a.get("decision") == "accepted":
        return "accepted"
    return f"{a.get('stage')}:{a.get('reason')}"


def style_of(outcome):
    if outcome in OUTCOME_STYLE:
        return OUTCOME_STYLE[outcome]
    if outcome.startswith("geometry_validation"):
        return OUTCOME_STYLE["geometry_validation"]
    return (outcome.split(":")[-1][:4], "#9e9e9e")


def row_outcome(row):
    """The outcome used for colours and counts: 'accepted*' = accepted only under relaxed RGB thresholds."""
    return "accepted*" if row.get("rescued_from") else row["outcome"]


def detail_text(d):
    """interior_fit_detail -> 'which check (numbers)'."""
    if not d:
        return ""
    skip = ("detail", "surface", "window_m", "corridor_m")
    nums = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items()
                     if k not in skip and not isinstance(v, list))
    return f"{d.get('detail')} ({nums})"


def interior_table(results):
    print("\n3b. interior_fit failures: which check failed (road/sidewalk windows are the 5 cm-binned strips either side of the step)")
    n = 0
    for r in sorted(results, key=lambda r: (r["candidate_sampling"].get("requested_side") != "left", r["candidate_sampling"]["target_depth_m"])):
        sm = r["candidate_sampling"]
        for a in r["candidate_attempts"]:
            if a.get("stage") == "interior_fit":
                n += 1
                step = a.get("initial_height_cm")
                print(f"   {sm.get('site_id', '?'):<12} depth {sm['target_depth_m']:5.1f} m  step {'-' if step is None else format(step, '5.1f')} cm  "
                      f"{detail_text(a.get('interior_fit_detail'))}")
    if not n:
        print("   none")


LABEL_NAMES = {0: "unlabeled", 6: "ground", 7: "road", 8: "sidewalk", 9: "parking", 11: "building", 12: "wall", 13: "fence",
               14: "guard rail", 17: "pole", 20: "traffic sign", 21: "vegetation", 22: "terrain", 26: "car", 27: "truck",
               34: "garage", 35: "gate", 37: "smallpole", 38: "lamp", 39: "trash bin"}   # KITTI-360 label ids


def sampler_table(fr, fit_kwargs, spacing, offset, path, lo, hi, radius=0.3):
    """Section 0: why a side can end up with no sites at all, found by re-running the sampler with a report."""
    from scipy.spatial import cKDTree
    rep = {}
    positions.even_spacing_sites(fr, path, spacing=spacing, offset=offset, min_depth=lo, max_depth=hi,
                                 band_halfwidth=fit_kwargs["band_halfwidth"], road_id=sp.ROAD_ID, sidewalk_id=sp.SIDEWALK_ID,
                                 report=rep)
    print("\n0. what the site sampler found (before any fitting)")
    if "_early" in rep:
        print(f"   no sites at all: {rep['_early']}")
    for side in ("left", "right"):
        r = rep.get(side)
        if r is None:
            print(f"   {side:<5}: no boundary points on this side")
            continue
        extra = f"  [{r['note']}]" if r.get("note") else ""
        if "stations" in r:
            print(f"   {side:<5}: {r['boundary_points']} boundary points, {r.get('station_bins', 0)} station bins, {r.get('bins_kept', 0)} kept; "
                  f"{r['stations']} stations tried -> {r['sites']} sites (skipped: no curb line {r['no_curb_line']}, "
                  f"no boundary point near the anchor {r['no_boundary_near']}, outside depth limits {r['outside_depth']}){extra}")
        else:
            print(f"   {side:<5}: {r['boundary_points']} boundary points, {r.get('station_bins', 0)} station bins -> 0 sites{extra}")
    idx, z = fr["idx"], fr["z"]
    sem = fr["cloud"]["semantic"][idx]
    xyz = np.asarray(fr["cloud"]["xyz"])[idx]
    w2c = np.linalg.inv(np.asarray(fr["cam_to_world"], float))
    cx = xyz @ w2c[0, :3] + w2c[0, 3]
    road = np.flatnonzero((sem == sp.ROAD_ID) & (z >= lo) & (z <= hi))
    other = np.flatnonzero(sem != sp.ROAD_ID)
    print(f"   what lies right next to the road edge (label of the nearest non-road lidar point within {radius} m of a road point,"
          f" depth {lo:g}-{hi:g} m):")
    if not len(road) or not len(other):
        print("   (no road or no other points)")
        return
    if len(road) > 100_000:
        road = np.random.default_rng(0).choice(road, 100_000, replace=False)
    d, j = cKDTree(xyz[other]).query(xyz[road], distance_upper_bound=radius)
    near = np.isfinite(d)
    for name, on_side in (("left", cx[road] < 0), ("right", cx[road] >= 0)):
        m = near & on_side
        labs = Counter(sem[other[j[m]]].tolist())
        total = int(m.sum())
        parts = [f"{LABEL_NAMES.get(l, l)} {100 * c / max(total, 1):.0f}%" for l, c in labs.most_common(5)]
        print(f"   {name:<5}: {total} road points touch something; {', '.join(parts) if parts else 'nothing'}")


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
    print("   site          att  verdict                               peak   flank  contrast  coher  align  rival  offset_px  hidden/known  nearer_by_m (tol)")
    for r in results:
        sm = r["candidate_sampling"]
        for k, a in enumerate(r["candidate_attempts"], start=1):
            e = a.get("rgb_edge") or {}
            if not e:
                continue
            f = lambda key, w=6: ("-" if e.get(key) is None else format(e[key], f".{3}f")).rjust(w)
            print(f"   {sm.get('site_id', '?'):<12} {k:3d}  {str(e.get('reason')):<36} {f('peak_gradient')} {f('flank_gradient')} "
                  f"{f('peak_contrast', 8)} {f('coherent_fraction', 5)} {f('gradient_alignment', 5)} {f('competing_gradient', 5)} "
                  f"{f('peak_offset_px', 8)}  {str(e.get('occluded_sample_count', '-')) + '/' + str(e.get('depth_sample_count', '-')):<12}"
                  + ("" if e.get("occluded_excess_median_m") is None else
                     f"  {e['occluded_excess_median_m']:.2f} (max {e['occluded_excess_max_m']:.2f}, tol {e['occluded_tolerance_m']:.2f})"))
    print("   hidden/known = how many of the 17 points along the projected curb top the lidar depth map says are behind something nearer"
          " (out of those that have a depth reading). The site is called occluded if the CENTRE point is hidden, even when the others are visible.\n"
          "   nearer_by_m = how much nearer the depth map is than the curb at the hidden points. A few tenths of a metre just over the tolerance"
          " = grazing-angle artefact of the depth map; metres = a real object in front.")


# ----------------------------------------------------------------------------- one row per attempt: CSV, photo table, tally
def attempt_rows(fr, results):
    rows = []
    for r in results:
        sm = r["candidate_sampling"]
        for k, a in enumerate(r["candidate_attempts"], start=1):
            e = a.get("rgb_edge") or {}
            rows.append(dict(
                frame=fr["frame"], side=sm.get("requested_side"), site_id=sm.get("site_id"), station_m=sm.get("station_m"),
                target_depth_m=sm.get("target_depth_m"), camera_depth_m=r.get("camera_depth_m"), attempt=k,
                outcome=outcome_of(a), initial_cm=a.get("initial_height_cm"), refit_cm=a.get("height_cm"),
                peak=e.get("peak_gradient"), flank=e.get("flank_gradient"), contrast=e.get("peak_contrast"),
                coherent=e.get("coherent_fraction"), alignment=e.get("gradient_alignment"), rival=e.get("competing_gradient"),
                peak_offset_px=e.get("peak_offset_px"), hidden=e.get("occluded_sample_count"), known=e.get("depth_sample_count"),
                nearer_by_median_m=e.get("occluded_excess_median_m"),
                interior_detail=detail_text(a.get("interior_fit_detail")),
                rescued_from=(e.get("strict_reason") or "relaxed") if (outcome_of(a) == "accepted"
                                                                     and e.get("strict_decision") not in (None, "accepted")) else "",
                _attempt=a, _result=r))
    return rows


def write_rows(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in CSV_FIELDS})
    print(f"sites: {path}")


def photo_picture(fr, rows, path, settings=""):
    """The photo with EVERY site marked and coloured by its outcome, and a table of all sites underneath.
    Solid line = the image strip the RGB check measured; dashed = called occluded (never measured);
    ring = never reached the RGB check (dropped earlier), drawn at the site's anchor on the ground."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    img = plt.imread(str(fr["img_path"]))
    n = len(rows)
    table_h = 0.16 * (n + 5)
    fig = plt.figure(figsize=(14, 5.0 + table_h))
    gs = fig.add_gridspec(2, 1, height_ratios=[5.0, max(table_h, 0.5)], hspace=0.03)
    ax, tx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax.imshow(img)

    sem = fr["cloud"]["semantic"][fr["idx"]]
    xyz = np.asarray(fr["cloud"]["xyz"])[fr["idx"]]
    ground_z = float(np.median(xyz[sem == sp.ROAD_ID, 2])) if (sem == sp.ROAD_ID).any() else 0.0
    outline = [pe.withStroke(linewidth=2, foreground="black")]
    for row in rows:
        a = row["_attempt"]
        code, col = style_of(row_outcome(row))
        e = a.get("rgb_edge") or {}
        tag = f"{row['side'][0].upper()}{row['target_depth_m']:.0f} {code}"
        uv = np.asarray(e.get("image_support_uv", []), float).reshape(-1, 2)
        top = np.asarray(e.get("projected_top_uv", []), float).reshape(-1, 2)
        if len(uv):
            ax.plot(uv[:, 0], uv[:, 1], "-", c=col, lw=2.2, path_effects=outline)
            c = uv.mean(axis=0)
        elif len(top) and e.get("reason") == "occluded_edge":
            ax.plot(top[:, 0], top[:, 1], "--", c=col, lw=2.2, path_effects=outline)
            c = top.mean(axis=0)
        elif a.get("anchor_xy") is not None:
            p, _, ok = rgb_refinement.project_world_points(np.array([[*a["anchor_xy"], ground_z]]), fr["cam_to_world"],
                                                           fr["proj_matrix"])
            if not ok[0]:
                continue
            c = p[0]
            ax.scatter([c[0]], [c[1]], s=55, facecolors="none", edgecolors=col, linewidths=2)
        else:
            continue
        ax.text(c[0], c[1] - 7, tag, color=col, fontsize=6.5, ha="center", path_effects=outline)
    counts = Counter(row_outcome(row) for row in rows)
    handles = [Line2D([0], [0], color=style_of(o)[1], lw=3,
                      label=f"{style_of(o)[0]:<4} {'accepted only under relaxed RGB rules' if o == 'accepted*' else o}  ({counts[o]})")
               for o in sorted(counts, key=lambda o: (not o.startswith("accepted"), o != "accepted", -counts[o]))]
    ax.legend(handles=handles, loc="upper right", fontsize=6.5, framealpha=0.85, prop=dict(family="monospace", size=6.5))
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])

    sides = {s: [r for r in rows if r["side"] == s] for s in ("left", "right")}
    summary = "   ".join(f"{s}: {sum(r['outcome'] == 'accepted' for r in v)}/{len(v)} accepted" for s, v in sides.items())
    ax.set_title(f"frame {fr['frame']}   {summary}   (label = side + depth m + outcome code)\n{settings}", fontsize=9)
    tx.axis("off")
    tx.set_xlim(0, 1)
    tx.set_ylim(n + 2, 0)
    mono = dict(family="monospace", fontsize=6.5, va="center")
    tx.text(0.008, 0.6, f"{'S':<3}{'depth':>5}  {'step':>5}  {'outcome':<56}{'peak':>5} {'flank':>5} {'contr':>5} {'rival':>5}  hid/known", **mono)
    ordered = sorted(rows, key=lambda r: (r["side"] != "left", r["target_depth_m"]))
    for i, row in enumerate(ordered, start=1):
        code, col = style_of(row_outcome(row))
        f = lambda key: "    -" if row[key] is None else f"{row[key]:5.3f}"
        step = "    -" if row["initial_cm"] is None else f"{row['initial_cm']:5.1f}"
        hid = "" if row["hidden"] is None else f"{row['hidden']}/{row['known']}"
        tx.scatter([0.002], [i + 0.6], s=22, c=col, edgecolors="k", linewidths=0.4, marker="s")
        what = row["outcome"]
        if row["rescued_from"]:
            what = f"accepted (rescued; default rules: {row['rescued_from']})"
        if what.startswith("interior_fit") and row["interior_detail"]:
            what = f"interior_fit: {row['interior_detail'].split(' (')[0]}"
        tx.text(0.008, i + 0.6, f"{row['side'][0].upper()}  {row['target_depth_m']:5.1f}  {step}  {what:<56}"
                                f"{f('peak')} {f('flank')} {f('contrast')} {f('rival')}  {hid}", **mono)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"photo: {path}")


def profiles_picture(fr, geo_results, rows, path, settings=""):
    """One small plot per site: the lidar cross-section the fit works from. x = distance across the curb from the fitted step
    (m, road on the left of 0, sidewalk on the right), y = height above the road level at the step (cm). Blue = road points,
    orange = sidewalk points, grey = other. Shaded = the windows the interior fit must find flat, wide, well-populated
    support in (road 25 cm to 1.5 m before the step, sidewalk 10 cm to 1.5 m after)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outcome = {r["site_id"]: r for r in rows}
    items = []
    for r in geo_results:
        res = r.get("result")
        if res is None or "pts" not in res:
            continue
        sm = r["candidate_sampling"]
        items.append((sm.get("requested_side") != "left", sm["target_depth_m"], sm, res))
    items.sort(key=lambda t: (t[0], t[1]))
    if not items:
        return
    cols = 4
    nrows = -(-len(items) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(14, 2.3 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, _, sm, res) in zip(axes.ravel(), items):
        ax.axis("on")
        s_, z_, lab = np.asarray(res["pts"], float), np.asarray(res["z"], float), np.asarray(res["lab"])
        c = float(res["fit"]["c"])
        base = float(np.asarray(res["fit"]["beta"], float)[0])
        x, y = s_ - c, 100 * (z_ - base)
        ax.axvspan(-1.5, -0.25, color="#4477aa", alpha=0.10, lw=0)
        ax.axvspan(0.10, 1.5, color="#ddaa33", alpha=0.10, lw=0)
        other = (lab != sp.ROAD_ID) & (lab != sp.SIDEWALK_ID)
        ax.scatter(x[other], y[other], s=3, c="#aaaaaa")
        ax.scatter(x[lab == sp.ROAD_ID], y[lab == sp.ROAD_ID], s=3, c="#1f5fa8")
        ax.scatter(x[lab == sp.SIDEWALK_ID], y[lab == sp.SIDEWALK_ID], s=3, c="#e08a00")
        ax.axvline(0, c="k", lw=0.6)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-8, 25)
        ax.tick_params(labelsize=6)
        row = outcome.get(sm.get("site_id"))
        what = "" if row is None else row["outcome"].split(":")[-1]
        if row is not None and row["interior_detail"]:
            what = row["interior_detail"].split(" (")[0]
        col = "k" if row is None else style_of(row_outcome(row))[1]
        ax.set_title(f"{sm['requested_side'][0].upper()} {sm['target_depth_m']:.1f} m   step {res['step_cm']:.1f} cm\n{what}", fontsize=7,
                     color="k" if (row and row["outcome"] == "accepted") or row is None else "#b00020")
    fig.suptitle(f"frame {fr['frame']}: lidar cross-sections per site (x: m across the curb, y: cm above road at the step)   {settings}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"profiles: {path}")


def tally(folder):
    """Add up the outcomes in every sites_frame*.csv of the folder, by side; the second table keeps only attempts whose
    lidar-only height is a clear step, so it shows what removes REAL curbs."""
    files = sorted(Path(folder).glob("sites_frame*.csv"))
    if not files:
        return
    rows = []
    for f in files:
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    out = []
    print(f"\nOUTCOMES over {len(files)} frame file(s) in {folder}")
    for title, keep in (("all attempts", lambda r: True),
                        (f"only attempts with a clear lidar step (>= {CLEAR_STEP_CM:g} cm)",
                         lambda r: (num(r["initial_cm"]) or 0) >= CLEAR_STEP_CM)):
        sub = [r for r in rows if keep(r)]
        print(f"\n  {title}: {len(sub)}")
        for side in ("left", "right", "both"):
            mine = [r for r in sub if side == "both" or r["side"] == side]
            if not mine:
                continue
            acc = sum(r["outcome"] == "accepted" for r in mine)
            print(f"   {side}: {acc}/{len(mine)} accepted ({100 * acc / len(mine):.0f}%)")
            for o, c in Counter(r["outcome"] for r in mine if r["outcome"] != "accepted").most_common():
                print(f"      {c:4d}  {o}")
            rescued = Counter(r.get("rescued_from") for r in mine if r.get("rescued_from"))
            if rescued:
                print(f"      of the accepted, {sum(rescued.values())} only under the relaxed RGB rules (default rules said: "
                      + ", ".join(f"{k} {v}" for k, v in rescued.most_common()) + ")")
            out += [dict(subset=title, side=side, outcome=o, n=c) for o, c in Counter(r["outcome"] for r in mine).most_common()]
    inter = [r for r in rows if r["outcome"].startswith("interior_fit") and r.get("interior_detail")]
    if inter:
        print("\n  interior_fit failures by check:")
        for side in ("left", "right"):
            mine = [r for r in inter if r["side"] == side]
            for o, c in Counter(r["interior_detail"].split(" (")[0] for r in mine).most_common():
                print(f"   {side:<5} {c:4d}  {o}")
                out.append(dict(subset="interior_fit checks", side=side, outcome=o, n=c))
    path = Path(folder) / "reason_tally.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["subset", "side", "outcome", "n"])
        w.writeheader()
        w.writerows(out)
    print(f"\ntally: {path}")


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
    plt.close(fig)
    print(f"\ntop-down: {path}")


def diagnose(fr, fit_kwargs, spacing, path, offset=0.0, outdir=None, bands=0, band_candidates=1):
    lo = 3.0 if fit_kwargs["min_depth_m"] is None else fit_kwargs["min_depth_m"]
    hi = 20.0 if fit_kwargs["max_depth_m"] is None else fit_kwargs["max_depth_m"]
    settings = (f"spacing {spacing:g} m, offset {offset:g} m, slice half-width {fit_kwargs['slice_half_width_m']:g} m, "
                f"depth {lo:g}-{hi:g} m, refine {'on' if fit_kwargs['refine_curb'] else 'off'}")
    changed = {k: v for k, v in rgb_refinement.RGB_RULES.items() if v != rgb_refinement.DEFAULT_RGB_RULES[k]}
    if changed and fit_kwargs["refine_curb"]:
        settings += ", RELAXED RGB rules " + ", ".join(f"{k}={v:g}" for k, v in changed.items())
    print(f"frame {fr['frame']}: {len(fr['z'])} visible points, depth {fr['z'].min():.1f}-{fr['z'].max():.1f} m")
    print(f"settings: {settings}")
    label_table(fr)
    edge, cx = depth_table(fr, lo, hi)
    sampler_table(fr, fit_kwargs, spacing, offset, path, lo, hi)
    run = dict(spacing_m=spacing, spacing_offset_m=offset, path=path)
    results = sp.run_slices(fr, **run, **fit_kwargs)
    site_table(results, "3. sites as run" + (" (with --refine-curb)" if fit_kwargs["refine_curb"] else " (geometry only)"))
    geo_results = None
    if fit_kwargs["refine_curb"]:
        geo_results = sp.run_slices(fr, **run, **dict(fit_kwargs, refine_curb=False))
        site_table(geo_results, "4. the same sites WITHOUT refinement (geometry only)")
    if fit_kwargs["refine_curb"]:
        interior_table(results)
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
    if outdir:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        stem = f"frame_{int(fr['frame']):04d}"
        rows = attempt_rows(fr, results)
        write_rows(rows, outdir / f"sites_frame{int(fr['frame']):04d}.csv")
        try:
            photo_picture(fr, rows, outdir / f"{stem}_photo.png", settings)
        except Exception as exc:
            print(f"(no photo: {type(exc).__name__}: {exc})")
        try:
            profiles_picture(fr, geo_results if geo_results is not None else results, rows, outdir / f"{stem}_profiles.png", settings)
        except Exception as exc:
            print(f"(no profiles: {type(exc).__name__}: {exc})")
        picture(fr, results, edge, cx, outdir / f"{stem}_topdown.png", lo, hi)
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
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="one folder for all pictures and CSVs (default ../outputs/diagnose). Use a new folder per setting "
                         "(spacing, half-width, ...) because the tally adds up every frame file in the folder")
    sp.add_fitting_arguments(ap)
    a = ap.parse_args(argv)
    fit_kwargs = sp.fitting_kwargs(a)
    outdir = a.out_dir or Path.cwd().parent / "outputs" / "diagnose"
    print(f"diagnose_even_spacing: frames {a.frames}, root {a.root}, seq {a.seq}, spacing {a.spacing} m, out {outdir}", flush=True)
    path = positions.drive_path(data_loader.load_cam0_to_world(a.root, a.seq))
    for frame in a.frames:
        print(f"loading frame {frame} ...", flush=True)
        fr = sp.load_frame(a.root, a.seq, a.split, a.cam, frame)
        diagnose(fr, fit_kwargs, a.spacing, path, a.spacing_offset, outdir, a.bands)
    tally(outdir)


if __name__ == "__main__":
    main()