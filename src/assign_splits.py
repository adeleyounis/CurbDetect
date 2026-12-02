"""
Split the manifest into train / val / test by LOCATION, with a safety gap, and flag repeated views of the same spot.

    python assign_splits.py ../outputs/runs/big_run_1/manifest.csv
    python assign_splits.py manifest.csv --block-m 100 --gap-m 30 --fractions 0.7 0.15 0.15 --seed 0

Why by location: frames are only a few metres apart and each photo shows ~20 m of curb ahead, so neighbouring
photos show the same curb. A random split would put the same stretch of curb in train and test and flatter the
score. So:

  * A photo is the unit: all slices of one frame always go to the same split.
  * Each photo belongs to the map block (--block-m squares) its CAMERA was in; whole blocks go to a split.
  * Any train/val photo whose footprint (its curb points + its camera position) comes within --gap-m of a photo
    in a split with higher priority (test > val > train) is dropped from the split as "gap" and not used.
    Keep --gap-m above the length of curb one photo sees (~20 m) or a photo's view can reach across the gap.
  * Revisits of the same street later in the drive are handled too, because blocks are world positions,
    not times.

Repeated views: the same curb spot shows up in several frames. n_near_other_frames counts slices from OTHER
frames within --dup-radius metres; dedup_weight = 1 / (1 + n_near_other_frames) can down-weight crowded spots
when training. (Approximate: it treats the neighbours as separate views.)

With --tiers raised_curb only those rows are split (the footprints, gaps and block balance are computed
from them alone), so the other rows have no entry in splits.csv.

Writes <manifest folder>/splits.csv (key: run_id, sample_id) and splits.meta.json. The manifest is not changed.
Needs cam_x/cam_y in the manifest: rebuild it with build_manifest.py if they are missing.
"""
import argparse
import csv
import datetime
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def read_manifest(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no rows")
    for col in ("cam_x", "cam_y", "x", "y", "block_id"):
        if col not in rows[0]:
            raise ValueError(f"manifest has no '{col}' column; rebuild it with the current build_manifest.py")
    return rows


def min_distance_per_group(points_a, group_a, n_groups, points_b, chunk=2000):
    """For each group of points in A, the smallest 2D distance from any of its points to any point in B."""
    best = np.full(n_groups, np.inf)
    if len(points_b) == 0:
        return best
    for start in range(0, len(points_a), chunk):
        part = points_a[start:start + chunk]
        d = np.sqrt(((part[:, None, :] - points_b[None, :, :]) ** 2).sum(-1)).min(axis=1)
        np.minimum.at(best, group_a[start:start + chunk], d)
    return best


def assign_blocks(block_counts, fractions, seed):
    """Greedy: visit blocks in random order, give each to the split furthest below its target share."""
    rng = np.random.default_rng(seed)
    blocks = sorted(block_counts)
    order = rng.permutation(len(blocks))
    total = sum(block_counts.values())
    have = dict.fromkeys(SPLITS, 0)
    out = {}
    for i in order:
        block = blocks[i]
        deficit = {s: fractions[k] * total - have[s] for k, s in enumerate(SPLITS)}
        pick = max(SPLITS, key=lambda s: deficit[s] / max(fractions[SPLITS.index(s)], 1e-9))
        out[block] = pick
        have[pick] += block_counts[block]
    return out


def near_other_frames(xy, frame_idx, radius, chunk=1000):
    """For each slice, how many slices from different frames lie within `radius` metres (2D)."""
    counts = np.zeros(len(xy), int)
    for start in range(0, len(xy), chunk):
        part = xy[start:start + chunk]
        close = np.sqrt(((part[:, None, :] - xy[None, :, :]) ** 2).sum(-1)) <= radius
        close &= frame_idx[start:start + chunk, None] != frame_idx[None, :]
        counts[start:start + chunk] = close.sum(axis=1)
    return counts


def assign(rows, block_m, gap_m, fractions, dup_radius, seed):
    # frames = photos
    frames = {}
    for i, r in enumerate(rows):
        key = (r["seq"], r["frame"])
        frames.setdefault(key, []).append(i)
    keys = sorted(frames, key=lambda k: (k[0], int(k[1])))
    frame_of_row = np.empty(len(rows), int)
    cam = np.zeros((len(keys), 2))
    n_slices = np.zeros(len(keys), int)
    for f, key in enumerate(keys):
        idx = frames[key]
        frame_of_row[idx] = f
        cam[f] = (float(rows[idx[0]]["cam_x"]), float(rows[idx[0]]["cam_y"]))
        n_slices[f] = len(idx)
    cam_block = [f"{keys[f][0]}:{int(np.floor(cam[f, 0] / block_m))}_{int(np.floor(cam[f, 1] / block_m))}"
                 for f in range(len(keys))]

    counts = Counter()
    for f, b in enumerate(cam_block):
        counts[b] += int(n_slices[f])
    block_split = assign_blocks(counts, fractions, seed)
    frame_split = np.array([block_split[b] for b in cam_block], dtype=object)

    xy = np.array([(float(r["x"]), float(r["y"])) for r in rows])
    foot_pts = np.vstack([xy, cam])                                   # curb points, then camera positions
    foot_frame = np.concatenate([frame_of_row, np.arange(len(keys))])

    def points_of(selected):
        keep = np.isin(foot_frame, np.flatnonzero(selected))
        return foot_pts[keep], foot_frame[keep]

    n_frames = len(keys)
    for lower, higher in (("val", ("test",)), ("train", ("test", "val"))):
        low_mask = frame_split == lower
        high_mask = np.isin(frame_split, higher)
        pa, ga = points_of(low_mask)
        pb, _ = points_of(high_mask)
        near = min_distance_per_group(pa, ga, n_frames, pb) < gap_m
        frame_split[low_mask & near] = "gap"

    near_count = near_other_frames(xy, frame_of_row, dup_radius)
    return dict(keys=keys, cam_block=cam_block, frame_split=frame_split, frame_of_row=frame_of_row,
                xy=xy, cam=cam, foot_pts=foot_pts, foot_frame=foot_frame, near=near_count)


def _pct(values):
    values = np.asarray(values, float)
    return "-" if not len(values) else "  ".join(f"p{q}={np.percentile(values, q):.1f}" for q in (0, 10, 50, 90, 100))


COLORS = {"train": "#2b6cb0", "val": "#dd8a1a", "test": "#c0392b", "gap": "#b5b5b5"}


def plot_splits(rows, res, block_m, path):
    """Map of the curb points coloured by split (grey = dropped in the gap), with the block grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split_of_row = res["frame_split"][res["frame_of_row"]]
    xy = res["xy"]
    fig, ax = plt.subplots(figsize=(9, 9))
    for name in ("gap", "train", "val", "test"):
        keep = split_of_row == name
        if keep.any():
            ax.scatter(xy[keep, 0], xy[keep, 1], s=8, c=COLORS[name], label=f"{name} ({int(keep.sum())})")
    x0, x1 = np.floor(xy[:, 0].min() / block_m) * block_m, np.ceil(xy[:, 0].max() / block_m) * block_m
    y0, y1 = np.floor(xy[:, 1].min() / block_m) * block_m, np.ceil(xy[:, 1].max() / block_m) * block_m
    for gx in np.arange(x0, x1 + 1, block_m):
        ax.axvline(gx, c="k", lw=0.3, alpha=0.4)
    for gy in np.arange(y0, y1 + 1, block_m):
        ax.axhline(gy, c="k", lw=0.3, alpha=0.4)
    ax.set_aspect("equal")
    ax.set_xlabel("world x (m)")
    ax.set_ylabel("world y (m)")
    ax.set_title(f"train / val / test by location ({block_m:g} m blocks); grey = dropped in the gap")
    ax.legend(loc="best", markerscale=2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(rows, res, fractions, gap_m):
    split_of_row = res["frame_split"][res["frame_of_row"]]
    total = len(rows)
    print(f"\n{len(res['keys'])} photos, {total} slices, {len(set(res['cam_block']))} map blocks")
    print("\n  split   photos  slices  share (target)   height_cm")
    for k, s in enumerate((*SPLITS, "gap")):
        n_photos = int((res["frame_split"] == s).sum())
        sel = [i for i in range(total) if split_of_row[i] == s]
        tgt = f"({fractions[k]:.2f})" if s != "gap" else "(dropped)"
        print(f"  {s:<6} {n_photos:7d} {len(sel):7d}   {len(sel) / total:5.2f} {tgt:<10}  "
              f"{_pct([float(rows[i]['height_cm']) for i in sel])}")
    print("\n  camera depth_m by split:")
    for s in SPLITS:
        print(f"  {s:<6} {_pct([float(rows[i]['camera_depth_m']) for i in range(total) if split_of_row[i] == s])}")
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        ma, mb = res["frame_split"] == a, res["frame_split"] == b
        if ma.any() and mb.any():
            keep_a = np.isin(res["foot_frame"], np.flatnonzero(ma))
            keep_b = np.isin(res["foot_frame"], np.flatnonzero(mb))
            d = min_distance_per_group(res["foot_pts"][keep_a], np.zeros(keep_a.sum(), int), 1,
                                       res["foot_pts"][keep_b])[0]
            print(f"  closest {a}/{b} footprint points: {d:.1f} m  (gap setting {gap_m:g} m)")
    empty = [s for s in SPLITS if not (res["frame_split"] == s).any()]
    if empty:
        print(f"\n  WARNING: no photos in {empty}. There are too few map blocks for these fractions; "
              "use a smaller --block-m or generate frames over more of the drive.")
    dropped = int((res["frame_split"] == "gap").sum())
    if dropped > 0.25 * len(res["keys"]):
        print(f"\n  WARNING: {dropped} photos ({dropped / len(res['keys']):.0%}) fell in the gap; "
              "smaller --gap-m or larger --block-m wastes less data")
    near = res["near"]
    weight = 1.0 / (1.0 + near)
    print(f"\n  repeated views: median {int(np.median(near))} other-frame slices within the radius of each slice "
          f"(p90 {int(np.percentile(near, 90))}); {total} slices carry about {weight.sum():.0f} independent spots' "
          "worth of information")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, help="default: splits.csv next to the manifest")
    ap.add_argument("--block-m", type=float, default=100.0)
    ap.add_argument("--gap-m", type=float, default=30.0)
    ap.add_argument("--fractions", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--dup-radius", type=float, default=2.0, help="metres: slices this close count as the same spot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", type=Path, help="write a map of the split here (a .png)")
    ap.add_argument("--tiers", nargs="+", metavar="TIER",
                    help="only use rows with these evidence_tier values (e.g. raised_curb); others are left out "
                         "of the split and of splits.csv. Default: all rows")
    a = ap.parse_args(argv)
    if a.block_m <= 0 or a.gap_m < 0 or a.dup_radius <= 0 or min(a.fractions) <= 0:
        ap.error("block/dup sizes must be positive, gap non-negative, fractions positive")
    fractions = [f / sum(a.fractions) for f in a.fractions]
    try:
        rows = read_manifest(a.manifest)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if a.tiers:
        kept = [r for r in rows if r.get("evidence_tier") in a.tiers]
        tiers_seen = dict(Counter(r.get("evidence_tier") for r in rows))
        print(f"tiers in manifest: {tiers_seen}; using {a.tiers}: {len(kept)} of {len(rows)} rows")
        if not kept:
            print("error: no rows with those tiers", file=sys.stderr)
            return 2
        rows = kept
    res = assign(rows, a.block_m, a.gap_m, fractions, a.dup_radius, a.seed)
    out = a.out or a.manifest.with_name("splits.csv")
    split_of_row = res["frame_split"][res["frame_of_row"]]
    weight = 1.0 / (1.0 + res["near"])
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "sample_id", "seq", "frame", "split", "photo_block_id",
                    "n_near_other_frames", "dedup_weight"])
        for i, r in enumerate(rows):
            w.writerow([r["run_id"], r["sample_id"], r["seq"], r["frame"], split_of_row[i],
                        res["cam_block"][res["frame_of_row"][i]], int(res["near"][i]), round(float(weight[i]), 4)])
    meta = dict(format_version=1, created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                manifest=str(a.manifest.resolve()), manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                tiers=a.tiers, block_m=a.block_m, gap_m=a.gap_m, fractions=fractions, dup_radius_m=a.dup_radius, seed=a.seed,
                slices_per_split=dict(Counter(map(str, split_of_row))))
    meta_path = out.with_name(out.stem + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    report(rows, res, fractions, a.gap_m)
    if a.plot:
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        plot_splits(rows, res, a.block_m, a.plot)
        print(f"\nwrote {a.plot}")
    print(f"\nwrote {out}\n      {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())