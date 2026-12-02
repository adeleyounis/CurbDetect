"""
Train / val / test split by LOCATION, with a safety gap, and flags for repeated views of the same spot.

Why by location: frames are only a few metres apart and each photo shows ~20 m of curb ahead, so neighbouring
photos show the same curb. A random split would put the same stretch of curb in train and test and flatter the
score. So:

  * A photo is the unit: all slices of one frame always go to the same split.
  * Each photo belongs to the map block (block_m squares) its CAMERA was in; whole blocks go to a split.
  * Any train/val photo whose footprint (its curb points + its camera position) comes within gap_m of a photo
    in a split with higher priority (test > val > train) is dropped from the split as "gap" and not used.
    Keep gap_m above the length of curb one photo sees or a photo's view can reach across the gap.
  * Revisits of the same street later in the drive are handled too, because blocks are world positions,
    not times. Drives are compared in one shared coordinate system: if two drives don't share a world frame,
    the only effect is a few extra gap drops where coordinates happen to coincide.
  * test_drive holds a whole drive out as the test set (train/val are then split from the other drives).

Repeated views: the same curb spot shows up in several frames. n_near_other_frames counts slices from OTHER
frames within dup_radius metres; dedup_weight = 1 / (1 + n_near_other_frames) can down-weight crowded spots
when training. (Approximate: it treats the neighbours as separate views.)
"""
import csv
import datetime
import json
from collections import Counter
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def check_columns(rows):
    for col in ("cam_x", "cam_y", "x", "y", "block_id"):
        if col not in rows[0]:
            raise ValueError(f"manifest has no '{col}' column; rebuild it with the current code")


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


def assign_blocks(block_counts, fractions, seed, splits=SPLITS):
    """Greedy: visit blocks in random order, give each to the split furthest below its target share."""
    rng = np.random.default_rng(seed)
    blocks = sorted(block_counts)
    order = rng.permutation(len(blocks))
    total = sum(block_counts.values())
    have = dict.fromkeys(splits, 0)
    out = {}
    for i in order:
        block = blocks[i]
        deficit = {s: fractions[k] * total - have[s] for k, s in enumerate(splits)}
        pick = max(splits, key=lambda s: deficit[s] / max(fractions[list(splits).index(s)], 1e-9))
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


def assign(rows, block_m, gap_m, fractions, dup_radius, seed, test_drive=None):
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
        if test_drive is None or keys[f][0] != test_drive:
            counts[b] += int(n_slices[f])
    if test_drive is not None:
        if not any(k[0] == test_drive for k in keys):
            raise ValueError(f"test drive {test_drive!r} is not in the manifest (drives: {sorted({k[0] for k in keys})})")
        if not counts:
            raise ValueError("every frame is in the test drive; nothing left for train/val")
        two = np.array(fractions[:2]) / sum(fractions[:2])      # the test drive replaces the test share
        block_split = assign_blocks(counts, list(two), seed, splits=SPLITS[:2])
        frame_split = np.array(["test" if keys[f][0] == test_drive else block_split[cam_block[f]]
                                for f in range(len(keys))], dtype=object)
    else:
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
    """Map of the curb points coloured by split (grey = dropped in the gap), one panel per drive, with the block grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split_of_row = res["frame_split"][res["frame_of_row"]]
    xy = res["xy"]
    seq_of_row = np.array([r["seq"] for r in rows])
    seqs = sorted(set(seq_of_row))
    fig, axes = plt.subplots(1, len(seqs), figsize=(9 * len(seqs), 9), squeeze=False)
    for ax, seq in zip(axes[0], seqs):
        mine = seq_of_row == seq
        for name in ("gap", "train", "val", "test"):
            keep = mine & (split_of_row == name)
            if keep.any():
                ax.scatter(xy[keep, 0], xy[keep, 1], s=8, c=COLORS[name], label=f"{name} ({int(keep.sum())})")
        x0, x1 = np.floor(xy[mine, 0].min() / block_m) * block_m, np.ceil(xy[mine, 0].max() / block_m) * block_m
        y0, y1 = np.floor(xy[mine, 1].min() / block_m) * block_m, np.ceil(xy[mine, 1].max() / block_m) * block_m
        for gx in np.arange(x0, x1 + 1, block_m):
            ax.axvline(gx, c="k", lw=0.3, alpha=0.4)
        for gy in np.arange(y0, y1 + 1, block_m):
            ax.axhline(gy, c="k", lw=0.3, alpha=0.4)
        ax.set_aspect("equal")
        ax.set_xlabel("world x (m)")
        ax.set_ylabel("world y (m)")
        ax.set_title(f"{seq}\n{block_m:g} m blocks; grey = dropped in the gap")
        ax.legend(loc="best", markerscale=2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(rows, res, fractions, gap_m):
    lines = []
    emit = lines.append
    split_of_row = res["frame_split"][res["frame_of_row"]]
    total = len(rows)
    emit(f"\n{len(res['keys'])} photos, {total} slices, {len(set(res['cam_block']))} map blocks")
    emit("\n  split   photos  slices  share (target)   height_cm")
    for k, s in enumerate((*SPLITS, "gap")):
        n_photos = int((res["frame_split"] == s).sum())
        sel = [i for i in range(total) if split_of_row[i] == s]
        tgt = f"({fractions[k]:.2f})" if s != "gap" else "(dropped)"
        emit(f"  {s:<6} {n_photos:7d} {len(sel):7d}   {len(sel) / total:5.2f} {tgt:<10}  "
              f"{_pct([float(rows[i]['height_cm']) for i in sel])}")
    emit("\n  camera depth_m by split:")
    for s in SPLITS:
        emit(f"  {s:<6} {_pct([float(rows[i]['camera_depth_m']) for i in range(total) if split_of_row[i] == s])}")
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        ma, mb = res["frame_split"] == a, res["frame_split"] == b
        if ma.any() and mb.any():
            keep_a = np.isin(res["foot_frame"], np.flatnonzero(ma))
            keep_b = np.isin(res["foot_frame"], np.flatnonzero(mb))
            d = min_distance_per_group(res["foot_pts"][keep_a], np.zeros(keep_a.sum(), int), 1,
                                       res["foot_pts"][keep_b])[0]
            emit(f"  closest {a}/{b} footprint points: {d:.1f} m  (gap setting {gap_m:g} m)")
    empty = [s for s in SPLITS if not (res["frame_split"] == s).any()]
    if empty:
        emit(f"\n  WARNING: no photos in {empty}. There are too few map blocks for these fractions; "
              "use a smaller --block-m or generate frames over more of the drive.")
    dropped = int((res["frame_split"] == "gap").sum())
    if dropped > 0.25 * len(res["keys"]):
        emit(f"\n  WARNING: {dropped} photos ({dropped / len(res['keys']):.0%}) fell in the gap; "
              "smaller --gap-m or larger --block-m wastes less data")
    near = res["near"]
    weight = 1.0 / (1.0 + near)
    emit(f"\n  repeated views: median {int(np.median(near))} other-frame slices within the radius of each slice "
          f"(p90 {int(np.percentile(near, 90))}); {total} slices carry about {weight.sum():.0f} independent spots' "
          "worth of information")
    return "\n".join(lines)


def make_splits(rows, out_dir, *, block_m=100.0, gap_m=30.0, fractions=(0.7, 0.15, 0.15), dup_radius=2.0,
                seed=0, tiers=None, test_drive=None, manifest_sha256=None, name="splits"):
    """Split `rows` (manifest dicts) and write <out_dir>/splits.csv, split_map.png, split_summary.txt and
    splits.meta.json. Returns (summary text, per-row split list aligned with the kept rows, kept rows)."""
    if block_m <= 0 or gap_m < 0 or dup_radius <= 0 or min(fractions) <= 0:
        raise ValueError("block/dup sizes must be positive, gap non-negative, fractions positive")
    check_columns(rows)
    fractions = [f / sum(fractions) for f in fractions]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = ""
    if tiers:
        kept = [r for r in rows if r.get("evidence_tier") in tiers]
        header = (f"tiers in manifest: {dict(Counter(r.get('evidence_tier') for r in rows))}; using {list(tiers)}: "
                  f"{len(kept)} of {len(rows)} rows\n")
        if not kept:
            raise ValueError("no rows with those tiers")
        rows = kept
    res = assign(rows, block_m, gap_m, fractions, dup_radius, seed, test_drive)
    split_of_row = res["frame_split"][res["frame_of_row"]]
    weight = 1.0 / (1.0 + res["near"])
    with open(out_dir / "splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "sample_id", "seq", "frame", "split", "photo_block_id",
                    "n_near_other_frames", "dedup_weight"])
        for i, r in enumerate(rows):
            w.writerow([r["run_id"], r["sample_id"], r["seq"], r["frame"], split_of_row[i],
                        res["cam_block"][res["frame_of_row"][i]], int(res["near"][i]), round(float(weight[i]), 4)])
    meta = dict(format_version=1, name=name,
                created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                manifest_sha256=manifest_sha256, tiers=list(tiers) if tiers else None, block_m=block_m,
                gap_m=gap_m, fractions=fractions, dup_radius_m=dup_radius, seed=seed, test_drive=test_drive,
                slices_per_split=dict(Counter(map(str, split_of_row))))
    (out_dir / "splits.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    text = header + report(rows, res, fractions, gap_m)
    (out_dir / "split_summary.txt").write_text(text + "\n")
    plot_splits(rows, res, block_m, out_dir / "split_map.png")
    return text, split_of_row, rows
