"""Why do slices rarely appear on BOTH sides of the same frame?  Read-only; uses the CSV from study_rgb_rejection.py.

Run (from src/):  python study_side_balance.py
                  python study_side_balance.py --csv ../outputs/rgb_study_attempts.csv

A. one line per frame: accepted/sites on the left and right, and each side's most common rejection.
B. is "both sides" less common than chance?  If every site were accepted independently at its side's overall rate,
   how many frames would have at least one slice on each side?  Observed far below that = something acts on a whole
   side of a frame (light, shadow, occlusion, camera angle), not on single sites.
C. does acceptance on one side go with acceptance on the other?  (frame-level correlation)
D. light proxy: edge strength seen by the RGB check on each side (median contrast, peak/flank), compared between
   sides that got slices and sides that got none.
E. what removes sites on each side (stage:reason), and where along depth.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("frame", "station", "depth", "initial_cm", "final_cm", "peak", "flank", "contrast"):
            r[k] = num(r.get(k))
    return rows


def sites_of(rows):
    """One record per (frame, site): accepted if any attempt for it was accepted; keep the last attempt's reason."""
    by = defaultdict(list)
    for r in rows:
        by[(r["frame"], r["side"], r["site"], r["station"])].append(r)
    out = []
    for (frame, _side, site, _st), rs in by.items():
        acc = any(r["decision"] == "accepted" for r in rs)
        last = rs[-1]
        ev = [r for r in rs if r["peak"] is not None and r["flank"] is not None and r["contrast"] is not None]
        e = ev[-1] if ev else None
        out.append(dict(frame=int(frame), side=last["side"], depth=last["depth"], accepted=acc,
                        why="accepted" if acc else f"{last['stage']}:{last['reason']}",
                        contrast=e["contrast"] if e else None,
                        ratio=(e["peak"] / max(e["flank"], 1e-6)) if e else None))
    return out


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path.cwd().parent / "outputs" / "rgb_study_attempts.csv")
    a = ap.parse_args()
    sites = sites_of(load(a.csv))
    frames = sorted({s["frame"] for s in sites})
    sides = ("left", "right")
    cell = {(f, sd): [s for s in sites if s["frame"] == f and s["side"] == sd] for f in frames for sd in sides}

    print(f"{len(sites)} sites in {len(frames)} frames\n")
    print("A. per frame (accepted/sites)  [most common rejection]")
    for f in frames:
        parts = []
        for sd in sides:
            m = cell[(f, sd)]
            acc = sum(s["accepted"] for s in m)
            rej = Counter(s["why"] for s in m if not s["accepted"]).most_common(1)
            parts.append(f"{sd[0].upper()} {acc:>2}/{len(m):<2} [{rej[0][0] if rej else '-'}]")
        print(f"   frame {f:>5}:  " + "   ".join(parts))

    print("\nB. both sides in one frame: observed vs expected if sites were independent")
    rate = {sd: sum(s["accepted"] for s in sites if s["side"] == sd) / max(sum(s["side"] == sd for s in sites), 1)
            for sd in sides}
    obs = exp = 0.0
    for f in frames:
        p = 1.0
        has_both = 1
        for sd in sides:
            m = cell[(f, sd)]
            p *= 1 - (1 - rate[sd]) ** len(m)
            has_both &= any(s["accepted"] for s in m)
        obs += has_both
        exp += p
    print(f"   per-site acceptance: left {100 * rate['left']:.0f}%, right {100 * rate['right']:.0f}%")
    print(f"   frames with a slice on both sides: observed {int(obs)}, expected {exp:.1f} of {len(frames)}")
    none = [f for f in frames if not any(s["accepted"] for sd in sides for s in cell[(f, sd)])]
    one = [f for f in frames if sum(any(s["accepted"] for s in cell[(f, sd)]) for sd in sides) == 1]
    print(f"   frames with none: {len(none)}   one side only: {len(one)}")
    if obs < exp - 1:
        print("   -> fewer 'both' frames than chance: something acts on a whole side of a frame")
    else:
        print("   -> 'both' is about as common as chance; low yield alone explains it")

    print("\nC. acceptance rate left vs right across frames")
    L = [np.mean([s["accepted"] for s in cell[(f, 'left')]]) if cell[(f, 'left')] else np.nan for f in frames]
    R = [np.mean([s["accepted"] for s in cell[(f, 'right')]]) if cell[(f, 'right')] else np.nan for f in frames]
    ok = ~(np.isnan(L) | np.isnan(R))
    if ok.sum() >= 4 and np.std(np.array(L)[ok]) > 0 and np.std(np.array(R)[ok]) > 0:
        print(f"   Pearson r = {np.corrcoef(np.array(L)[ok], np.array(R)[ok])[0, 1]:+.2f} over {int(ok.sum())} frames "
              "(positive = a good frame is good on both sides; negative = one side wins at the other's expense)")
    else:
        print("   not enough variation to compute")

    print("\nD. light proxy: edge strength at the projected curb top (attempts that reached the RGB check)")
    print("   side  has slices   n   median contrast   median peak/flank")
    for sd in sides:
        for label, want in (("yes", True), ("no", False)):
            m = [s for f in frames for s in cell[(f, sd)] if s["contrast"] is not None
                 and any(t["accepted"] for t in cell[(f, sd)]) == want]
            if m:
                print(f"   {sd:<5} {label:<11} {len(m):>3}   {np.median([s['contrast'] for s in m]):.4f}"
                      f"            {np.median([s['ratio'] for s in m]):.2f}")
    print("   (accept needs contrast >= 0.012 and peak/flank >= 2; sides with no slices sitting just under"
          " these = weak light/contrast; far under = something else)")

    print("\nE. what removes sites, by side")
    for sd in sides:
        m = [s for s in sites if s["side"] == sd]
        print(f"   {sd}: {pct(sum(s['accepted'] for s in m), len(m))} accepted")
        for why, n in Counter(s["why"] for s in m if not s["accepted"]).most_common(6):
            print(f"      {n:>4}  {why}")
    print("\n   accepted by camera depth (m)")
    edges = [4, 6, 8, 10, 12, 14, 16]
    print("   depth      left          right")
    for lo, hi in zip(edges[:-1], edges[1:]):
        cells = []
        for sd in sides:
            m = [s for s in sites if s["side"] == sd and s["depth"] is not None and lo <= s["depth"] < hi]
            cells.append(f"{pct(sum(s['accepted'] for s in m), len(m)):<13}")
        print(f"   {lo:>2}-{hi:<2}      " + " ".join(cells))


if __name__ == "__main__":
    main()