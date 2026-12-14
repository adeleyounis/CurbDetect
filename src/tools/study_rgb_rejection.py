"""
Why does the RGB check reject so many slices? Run from src/ over several frames:

    python study_rgb_rejection.py --range 250 1250 50 --refine-curb --spacing 0.5 --slice-half-width 0.2 \
        --min-depth 4 --max-depth 16

It runs the even-spacing pipeline with refinement on each frame and only READS the evidence the RGB check
saved for each attempt (nothing in the check is changed). It prints:

  A. outcome of every site, by side
  B. acceptance by camera depth (a 10 cm curb is ~7 px tall at 10 m and ~4 px at 16 m)
  C. the 'ambiguous_parallel_edges' rejections: where is the rival edge, relative to where the curb's OWN base
     edge should be? (expected distance from the top = curb height in px along the image normal)
  D. what-if: how many more attempts would pass if one rule were relaxed (counts only, nothing is saved)
  E. how much the RGB check changes the height of the slices it accepts

and writes every attempt with its numbers to --csv (default ../outputs/rgb_study_attempts.csv).
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from dataset import data_loader
import slice_computation.slice_pipeline as sp
from slice_computation import positions

# the rules of curb_rgb_edges._validate_edge_profile (read-only copies, used for the what-if)
RULES = dict(contrast=0.012, ratio=2.0, ratio_add=0.003, rival_frac=0.65, rival_floor=0.015, coherence=2 / 3, alignment=0.7)


def rows_of_frame(fr, results):
    fy = float(np.asarray(fr["proj_matrix"])[1, 1])
    rows = []
    for r in results:
        sm = r["candidate_sampling"]
        for a in r["candidate_attempts"]:
            e = a.get("rgb_edge") or {}
            row = dict(frame=fr["frame"], site=sm["site_id"], side=sm["requested_side"], station=sm["station_m"],
                       depth=sm["target_depth_m"], decision=a.get("decision"), stage=a.get("stage"),
                       reason=a.get("reason"), initial_cm=a.get("initial_height_cm"), final_cm=a.get("height_cm"),
                       peak=e.get("peak_gradient"), flank=e.get("flank_gradient"), contrast=e.get("peak_contrast"),
                       coherent=e.get("coherent_fraction"), alignment=e.get("gradient_alignment"),
                       rival=e.get("competing_gradient"), peak_offset=e.get("peak_offset_px"),
                       base_sep_px=None, rival_offset=None)
            uv = np.asarray(e.get("image_support_uv", []), float).reshape(-1, 2)
            if len(uv) >= 2 and a.get("initial_height_cm") is not None:
                t = uv[-1] - uv[0]
                n_y = abs(t[0]) / (np.linalg.norm(t) + 1e-12)
                row["base_sep_px"] = abs(a["initial_height_cm"]) / 100 * fy / sm["target_depth_m"] * n_y
            row["_profile"] = (e.get("profile_offsets_px"), e.get("profile_median_gradients"))
            rows.append(row)
    return rows


def rival_location(row, exclude_base_px=None):
    """(offset, strength) of the strongest response >= 2.5 px from the peak. With exclude_base_px, responses within that
    many px of where the curb's own base should be (+-expected separation from the peak) are ignored."""
    offs, st = row["_profile"]
    if offs is None or row["peak_offset"] is None:
        return None, None
    offs, st = np.asarray(offs, float), np.asarray(st, float)
    ok = np.abs(offs - row["peak_offset"]) >= 2.5
    if exclude_base_px is not None and row["base_sep_px"] is not None:
        for sign in (-1, 1):
            ok &= np.abs(offs - (row["peak_offset"] + sign * row["base_sep_px"])) > exclude_base_px
    if not ok.any():
        return None, 0.0
    k = np.argmax(np.where(ok, st, -1))
    return float(offs[k]), float(st[k])


def passes(row, **over):
    """Would the attempt pass the profile rules (those with saved numbers), with some rules changed?
    Returns True / False / None (None = a number the rule needs was never computed for this attempt)."""
    p = {**RULES, **{k: v for k, v in over.items() if k != "rival"}}
    if row["peak"] is None or row["flank"] is None:
        return None
    if row["coherent"] is not None and row["coherent"] < p["coherence"]:
        return False
    if row["alignment"] is not None and row["alignment"] < p["alignment"]:
        return False
    if row["contrast"] < p["contrast"] or row["peak"] < p["ratio"] * row["flank"] + p["ratio_add"]:
        return False
    rival = over.get("rival", row["rival"])
    if rival is None:
        return None
    return not rival >= max(p["rival_floor"], p["rival_frac"] * row["peak"])


def report(rows, csv_path):
    csv_path = Path(csv_path)
    # A. per side: one line per site's outcome (a site has exactly one attempt: one anchor)
    print(f"\nA. {len(rows)} attempts (one per site) in {len(set(r['frame'] for r in rows))} frames")
    for side in ("left", "right"):
        mine = [r for r in rows if r["side"] == side]
        acc = sum(r["decision"] == "accepted" for r in mine)
        why = Counter(f"{r['stage']}:{r['reason']}" for r in mine if r["decision"] != "accepted")
        print(f"   {side:<5} {acc}/{len(mine)} accepted ({100 * acc / max(len(mine), 1):.0f}%)")
        for k, v in why.most_common():
            print(f"        {v:5d}  {k}")

    # B. by depth
    print("\nB. accepted by camera depth (m)")
    print("   depth      left            right")
    for lo in np.arange(np.floor(min(r["depth"] for r in rows)), max(r["depth"] for r in rows), 2.0):
        cells = []
        for side in ("left", "right"):
            mine = [r for r in rows if r["side"] == side and lo <= r["depth"] < lo + 2]
            acc = sum(r["decision"] == "accepted" for r in mine)
            cells.append(f"{acc:4d}/{len(mine):<4d} {100 * acc / max(len(mine), 1):3.0f}%")
        print(f"   {lo:4.0f}-{lo + 2:<4.0f} {cells[0]}      {cells[1]}")

    # C. where is the rival edge of the 'ambiguous' rejections?
    amb = [r for r in rows if r["reason"] == "ambiguous_parallel_edges" and r["base_sep_px"] is not None]
    print(f"\nC. 'ambiguous_parallel_edges': {len(amb)} attempts. Is the rival the curb's own base edge?")
    print("   (expected distance of the base from the top = curb height in px along the image normal)")
    like, near_miss = 0, 0
    by_depth = defaultdict(lambda: [0, 0])
    print("   site              depth  peak  rival  limit   rival_at_px  expected_base_px  base-like?")
    for r in sorted(amb, key=lambda r: (r["frame"], r["site"]))[:60]:
        off, st = rival_location(r)
        if off is None:
            continue
        gap = abs(off - r["peak_offset"])
        base_like = abs(gap - r["base_sep_px"]) <= 3.0
        like += base_like
        near_miss += r["rival"] < 1.15 * max(RULES["rival_floor"], RULES["rival_frac"] * r["peak"])
        print(f"   {r['frame']}:{r['site']:<12} {r['depth']:5.1f} {r['peak']:5.3f} {r['rival']:5.3f} "
              f"{max(RULES['rival_floor'], RULES['rival_frac'] * r['peak']):5.3f}   {off - r['peak_offset']:+6.1f}        "
              f"{r['base_sep_px']:6.1f}           {'YES' if base_like else 'no'}")
    for r in amb:
        off, st = rival_location(r)
        if off is not None:
            by_depth[int(r["depth"] // 4 * 4)][0] += abs(abs(off - r["peak_offset"]) - r["base_sep_px"]) <= 3.0
            by_depth[int(r["depth"] // 4 * 4)][1] += 1
    tot = sum(v[1] for v in by_depth.values())
    print(f"   rival sits where the curb's own base should be (+-3 px): {sum(v[0] for v in by_depth.values())}/{tot}")
    for d, (n_like, n) in sorted(by_depth.items()):
        print(f"      depth {d}-{d + 4} m: {n_like}/{n}")
    print(f"   rival within 15% of the limit: {sum(r['rival'] < 1.15 * max(RULES['rival_floor'], RULES['rival_frac'] * r['peak']) for r in amb)}/{len(amb)}")

    # D. what-if
    print("\nD. what-if (extra attempts that would pass; 'maybe' = the rule after the relaxed one was never evaluated)")
    evaluated = [r for r in rows if r["decision"] != "accepted" and r["peak"] is not None]

    def base_free_rival(r, w):
        _, st = rival_location(r, exclude_base_px=w)
        return st

    variants = {
        "ignore responses within 3 px of the expected base edge (ambiguity rule)": lambda r: passes(r, rival=base_free_rival(r, 3.0)),
        "ignore responses within 4 px of the expected base edge": lambda r: passes(r, rival=base_free_rival(r, 4.0)),
        "ambiguity limit 0.65*peak -> 0.85*peak": lambda r: passes(r, rival_frac=0.85),
        "flank rule peak >= 2.0*flank -> 1.5*flank": lambda r: passes(r, ratio=1.5),
        "contrast >= 0.012 -> 0.008": lambda r: passes(r, contrast=0.008),
        "base-edge ignore (3 px) + flank 1.5*flank": lambda r: passes(r, rival=base_free_rival(r, 3.0), ratio=1.5),
    }
    n_accepted = sum(r["decision"] == "accepted" for r in rows)
    print(f"   now: {n_accepted}/{len(rows)} accepted; {len(evaluated)} rejected attempts have saved numbers")
    for name, fn in variants.items():
        res = [fn(r) for r in evaluated]
        print(f"   {name:<75} +{sum(x is True for x in res):4d} sure, +{sum(x is None for x in res):4d} maybe")

    # E. how much does the RGB check move the height of accepted slices?
    acc = [r for r in rows if r["decision"] == "accepted" and r["initial_cm"] is not None and r["final_cm"] is not None]
    if acc:
        d = np.abs(np.array([r["final_cm"] - r["initial_cm"] for r in acc]))
        print(f"\nE. accepted slices: |final - initial height| median {np.median(d):.2f} cm, 90% {np.percentile(d, 90):.2f} cm, "
              f"max {d.max():.2f} cm ({len(acc)} slices)")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [k for k in rows[0] if not k.startswith("_")]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})
    print(f"\nall attempts: {csv_path}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--frames", type=int, nargs="+")
    which.add_argument("--range", type=int, nargs=3, metavar=("START", "STOP", "STEP"))
    ap.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
    ap.add_argument("--seq", default=sp.DEFAULT_SEQ)
    ap.add_argument("--split", default=sp.DEFAULT_SPLIT)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--spacing", type=float, default=0.5)
    ap.add_argument("--road-id", type=int, default=sp.ROAD_ID)
    ap.add_argument("--sidewalk-id", type=int, default=sp.SIDEWALK_ID)
    ap.add_argument("--csv", type=Path, default=Path.cwd().parent / "outputs" / "rgb_study_attempts.csv")
    sp.add_fitting_arguments(ap)
    a = ap.parse_args(argv)
    if not a.refine_curb:
        ap.error("--refine-curb is needed (the study is about the RGB check)")
    fit_kwargs = sp.fitting_kwargs(a)
    frames = a.frames if a.frames else list(range(*a.range))
    path = positions.drive_path(data_loader.load_cam0_to_world(a.root, a.seq))
    rows = []
    for i, frame in enumerate(frames, 1):
        print(f"[{i}/{len(frames)}] frame {frame}", flush=True)
        try:
            fr = sp.load_frame(a.root, a.seq, a.split, a.cam, frame)
            results = sp.run_slices(fr, a.road_id, a.sidewalk_id, spacing_m=a.spacing, path=path, **fit_kwargs)
            rows += rows_of_frame(fr, results)
        except Exception as exc:                     # a frame that cannot be loaded / fitted is skipped, not fatal
            print(f"   skipped: {type(exc).__name__}: {exc}")
    if not rows:
        print("no attempts")
        return 1

    return report(rows, a.csv)


if __name__ == "__main__":
    raise SystemExit(main())