"""
Curb map: fixed, world-coordinate curb slices built from the KITTI-360 static map
(instead of from one frame's visible points).

Built step by step; this file currently contains

  Step 1  load the map around a set of frames, straight from the static chunk(s), with no
          visibility filter, and remove points duplicated by overlapping chunks.
  Step 1b check whether overlapping chunks give different STEP heights at the same slices.

Run from src/:

    python curb_map.py check-map --frames 380 384
    python curb_map.py check-chunks --frame 384 --along-length 1

prints the chunks involved, point counts per label, how the overlapping chunks relate
(exact copies of the same points, or separately accumulated with an offset), and how many
duplicates the loader removes.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from slice_computation import boundary_fit

from dataset import data_loader
import legacy.slice_pipeline as sp

GROUND_LABELS = (sp.ROAD_ID, sp.SIDEWALK_ID)   # road 7, sidewalk 8


# ----------------------------------------------------------------------------- Step 1: map loading
def chunks_for_frames(root, seq, split, frames):
    """Static chunk tuples (start, end, path) covering any of the given frames, in file order."""
    chunks = data_loader.list_static_chunks(Path(root), split, seq)
    used = [c for c in chunks if any(c[0] <= f <= c[1] for f in frames)]
    if not used:
        raise ValueError(f"no static chunk covers frames {list(frames)}")
    return used


def _load_chunk(path, labels):
    part = data_loader.load_ply(path)
    keep = np.ones(len(part["xyz"]), bool) if labels is None else np.isin(part["semantic"], labels)
    return part["xyz"][keep], np.asarray(part["semantic"])[keep]


def _voxel_keys(xyz, tol):
    """One hashable row per point: coordinates rounded to `tol` metres."""
    q = np.round(xyz / tol).astype(np.int64)
    return np.ascontiguousarray(q).view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel()


def load_map(root, seq, split, frames, labels=GROUND_LABELS, dedup_tol=0.001):
    """Map points around `frames`: every chunk that covers one of them, merged.

    labels    : semantic ids to keep (None = all).
    dedup_tol : points from different chunks closer than this (after rounding to a `dedup_tol` grid)
                count as the same point; only the first copy is kept. 1 mm = exact copies only.

    Returns dict(xyz, semantic, chunk) and a report dict.
    """
    used = chunks_for_frames(root, seq, split, frames)
    xyz, sem, chunk = [], [], []
    for ci, (_, _, path) in enumerate(used):
        x, s = _load_chunk(path, labels)
        xyz.append(x); sem.append(s); chunk.append(np.full(len(x), ci, np.int16))
    xyz, sem, chunk = np.vstack(xyz), np.concatenate(sem), np.concatenate(chunk)

    report = dict(chunks=[p.name for _, _, p in used], points_per_chunk=np.bincount(chunk).tolist(),
                  points_before=len(xyz))
    if len(used) > 1:
        keys = _voxel_keys(xyz, dedup_tol)
        _, first = np.unique(keys, return_index=True)          # first occurrence = earlier chunk
        keep = np.zeros(len(xyz), bool)
        keep[first] = True
        report["removed_duplicates"] = int((~keep).sum())
        xyz, sem, chunk = xyz[keep], sem[keep], chunk[keep]
    else:
        report["removed_duplicates"] = 0
    report["points_after"] = len(xyz)
    return dict(xyz=xyz, semantic=sem, chunk=chunk), report


def overlap_report(root, seq, split, frames, labels=GROUND_LABELS, cell=0.5, min_pts=5):
    """How do overlapping chunks relate? For each pair of chunks A, B on their shared ground:

      exact copies : share of A's points that also exist in B (same position, < 1 mm)
      offset       : height difference between the two chunks' OWN points (the ones that are not
                     copies), on ROAD only (flat), compared cell by cell: median z of A-only points
                     minus median z of B-only points in each 0.5 m cell with >= min_pts of each.
                     Comparing medians of whole cells (not single neighbouring points) removes
                     surface roughness and curb edges; a systematic offset between chunks shows
                     as a non-zero median over cells.
    """
    used = chunks_for_frames(root, seq, split, frames)
    parts = [_load_chunk(p, labels) for _, _, p in used]
    rows = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            (A, sa), (B, sb) = parts[i], parts[j]
            d2, _ = cKDTree(B[:, :2]).query(A[:, :2], distance_upper_bound=0.5)
            shared = np.isfinite(d2)
            row = dict(a=used[i][2].name, b=used[j][2].name, shared=int(shared.sum()))
            if not shared.any():
                rows.append(row)
                continue
            ka, kb = _voxel_keys(A, 0.001), _voxel_keys(B, 0.001)
            a_copy = np.isin(ka, kb)
            b_copy = np.isin(kb, ka)
            row["exact_copies"] = float(a_copy[shared].mean())
            # own (non-copied) road points of each chunk, inside the shared area
            d2b, _ = cKDTree(A[:, :2]).query(B[:, :2], distance_upper_bound=0.5)
            a_own = shared & ~a_copy & (sa == sp.ROAD_ID)
            b_own = np.isfinite(d2b) & ~b_copy & (sb == sp.ROAD_ID)
            row["own_road_points"] = (int(a_own.sum()), int(b_own.sum()))
            ca = np.floor(A[a_own, :2] / cell).astype(np.int64)
            cb = np.floor(B[b_own, :2] / cell).astype(np.int64)
            diffs = []
            if len(ca) and len(cb):
                da, db = {}, {}
                for c, z in zip(map(tuple, ca), A[a_own, 2]):
                    da.setdefault(c, []).append(z)
                for c, z in zip(map(tuple, cb), B[b_own, 2]):
                    db.setdefault(c, []).append(z)
                for c in da.keys() & db.keys():
                    if len(da[c]) >= min_pts and len(db[c]) >= min_pts:
                        diffs.append(np.median(da[c]) - np.median(db[c]))
            diffs = np.array(diffs)
            row["cells"] = len(diffs)
            row["offset_cm"] = float(np.median(diffs) * 100) if len(diffs) else np.nan
            row["offset_p90_cm"] = float(np.percentile(np.abs(diffs), 90) * 100) if len(diffs) else np.nan
            rows.append(row)
    return rows


def chunk_step_comparison(root, seq, split, frame, cam_id=0, n=10, seed=0, along_length=1.0):
    """Does the choice of chunk change the STEP heights?

    Runs the depth-band slices of `frame` on the merged chunks (exact copies removed) to get anchors,
    then refits every slice at the SAME anchor and depth band using chunk A only, chunk B only
    (each chunk with all its labels, so the visibility filter sees the same occluders).
    Returns rows (depth, side, step per variant) and the chunk names.
    """
    used = [c for c in chunks_for_frames(root, seq, split, [frame])]
    if len(used) < 2:
        return [], [p.name for _, _, p in used]
    parts = [data_loader.load_ply(p) for _, _, p in used]
    keys = sorted(set.intersection(*[set(p) for p in parts]))
    merged = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    _, first = np.unique(_voxel_keys(merged["xyz"], 0.001), return_index=True)
    merged = {k: v[np.sort(first)] for k, v in merged.items()}
    variants = {"merged": merged, "A": {k: parts[0][k] for k in keys}, "B": {k: parts[1][k] for k in keys}}
    frames = {name: sp.load_frame(root, seq, split, cam_id, frame, cloud=c) for name, c in variants.items()}

    base = sp.run_slices(frames["merged"], n=n, seed=seed, along_length=along_length)
    kw = {} if along_length is None else dict(along_half=along_length / 2)
    rows = []
    for r in base:
        if r["anchor"] is None:
            continue
        row = dict(depth=r["depth"], side=r["side"])
        for name, fr in frames.items():
            gv = np.isin(fr["cloud"]["semantic"][fr["idx"]], [sp.ROAD_ID, sp.SIDEWALK_ID])
            band = gv & (np.abs(fr["z"] - r["depth"]) <= 2.0)
            dc = {k: v[fr["idx"][band]] for k, v in fr["cloud"].items()}
            res = boundary_fit.boundary_estimator(dc, r["anchor"], sp.ROAD_ID, sp.SIDEWALK_ID, **kw)
            row[name] = res
        rows.append(row)
    return rows, [p.name for _, _, p in used]


# ----------------------------------------------------------------------------- CLI
def _cmd_check_map(a):
    print(f"frames {a.frames}")
    rows = overlap_report(a.root, a.seq, a.split, a.frames)
    print("\n--- overlap between chunks (road + sidewalk points) ---")
    if not rows:
        print("only one chunk covers these frames: nothing overlaps")
    for r in rows:
        print(f"{r['a']}  vs  {r['b']}")
        if not r["shared"]:
            print("  no shared area")
            continue
        print(f"  shared ground points (in the first chunk): {r['shared']:,}")
        print(f"  exact copies (< 1 mm):           {r['exact_copies']:.1%}")
        print(f"  own road points (A only, B only): {r['own_road_points'][0]:,} / {r['own_road_points'][1]:,}")
        print(f"  road height offset, own points (A - B), over {r['cells']} cells of 0.5 m: "
              f"median {r['offset_cm']:+.2f} cm, 90% of cells within ±{r['offset_p90_cm']:.2f} cm")

    m, rep = load_map(a.root, a.seq, a.split, a.frames)
    print("\n--- merged map ---")
    print(f"chunks: {rep['chunks']}")
    print(f"ground points per chunk: {rep['points_per_chunk']}")
    print(f"before: {rep['points_before']:,}   duplicates removed: {rep['removed_duplicates']:,}   "
          f"after: {rep['points_after']:,}")
    for lab, name in ((sp.ROAD_ID, "road"), (sp.SIDEWALK_ID, "sidewalk")):
        print(f"  {name:8s}: {int((m['semantic'] == lab).sum()):,}")


def _cmd_check_chunks(a):
    rows, names = chunk_step_comparison(a.root, a.seq, a.split, a.frame, n=a.n, seed=a.seed,
                                        along_length=a.along_length)
    if len(names) < 2:
        print(f"frame {a.frame} is covered by one chunk only ({names}): nothing to compare")
        return
    print(f"\nframe {a.frame}: A = {names[0]}, B = {names[1]}, along-curb length {a.along_length} m")
    print("step height (cm) / ramp width (cm) at the same anchors;  '-' = no fit")
    print(" depth  side    merged         A only        B only      |A - B| step")
    diffs = []
    for r in rows:
        cells, st = [], {}
        for name in ("merged", "A", "B"):
            res = r[name]
            if res is None:
                cells.append(f"{'-':>12}")
            else:
                st[name] = res["step_cm"]
                cells.append(f"{res['step_cm']:6.1f} /{res['ramp_width_cm']:3.0f}")
        d = abs(st["A"] - st["B"]) if "A" in st and "B" in st else np.nan
        if np.isfinite(d):
            diffs.append(d)
        print(f" {r['depth']:5.1f}  {str(r['side'])[:5]:5}  " + "  ".join(cells) + (f"     {d:4.1f}" if np.isfinite(d) else ""))
    if diffs:
        print(f"\n|A - B| step difference: median {np.median(diffs):.2f} cm, max {np.max(diffs):.2f} cm "
              f"over {len(diffs)} slices fitted in both")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-map", help="Step 1: inspect chunk overlap and the merged map")
    c.add_argument("--frames", type=int, nargs="+", required=True)
    k = sub.add_parser("check-chunks", help="Step 1b: do overlapping chunks give different STEP heights?")
    k.add_argument("--frame", type=int, required=True)
    k.add_argument("--along-length", type=float, default=1.0)
    k.add_argument("--n", type=int, default=10)
    k.add_argument("--seed", type=int, default=0)
    for p in (c, k):
        p.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
        p.add_argument("--seq", default=sp.DEFAULT_SEQ)
        p.add_argument("--split", default=sp.DEFAULT_SPLIT)
    a = ap.parse_args(argv)
    if a.cmd == "check-map":
        _cmd_check_map(a)
    elif a.cmd == "check-chunks":
        _cmd_check_chunks(a)


if __name__ == "__main__":
    main()