"""
Check every stage on a synthetic street with known curb heights. Also a usage example.

Run from src/:   python -m slice_computation.test_pipeline

The street: camera at the origin looking along +y; road between x = -5 and x = 4;
left curb 12 cm; right curb 13 cm, except a 4 m driveway (y 14..18) lowered to 3 cm.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

import data_loader
from slice_computation import measure, points, positions, slices_io

LEFT_H, RIGHT_H, DRIVEWAY_H = 12.0, 13.0, 3.0
DRIVEWAY = (14.0, 18.0)


def synthetic_photo(seed=0):
    """A pts dict like points.load_photo_points() returns, for the synthetic street."""
    r = np.random.default_rng(seed)
    N = 500_000
    x, y = r.uniform(-9, 8, N), r.uniform(2, 40, N)
    road = (x > -5) & (x < 4)
    right = np.where((y > DRIVEWAY[0]) & (y < DRIVEWAY[1]), DRIVEWAY_H, RIGHT_H) / 100
    z = np.where(road, 0.0, np.where(x >= 4, right, LEFT_H / 100)) + 0.003 * y + r.normal(0, 0.006, N)
    cloud = {"xyz": np.column_stack([x, y, z]), "semantic": np.where(road, points.ROAD_ID, points.SIDEWALK_ID)}
    c2w = np.eye(4)
    c2w[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]          # camera x right, y down, z forward = world +y
    c2w[:3, 3] = [0, 0, 1.65]
    P = np.array([[552.0, 0, 682, 0], [0, 552, 239, 0], [0, 0, 1, 0]])
    W, H = 1408, 376
    u, v, depth, idx = data_loader.project(cloud["xyz"], c2w, P, W, H)
    vis = points.visible_mask(u, v, depth, W, H)
    return dict(cloud=cloud, idx=idx[vis], u=u[vis], v=v[vis], depth=depth[vis], cam_to_world=c2w,
                proj_matrix=P, W=W, H=H, img_path=Path("synthetic.png"), frame=1, seq="synthetic", cam_id=0)


def true_step(rec):
    x, y = rec["curb_center"][:2]
    if x < 0:
        return LEFT_H
    return DRIVEWAY_H if DRIVEWAY[0] < y < DRIVEWAY[1] else RIGHT_H


def main():
    fails = 0

    def check(ok, msg):
        nonlocal fails
        fails += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")

    # ---- 1. points
    pts = synthetic_photo()
    print("1. points")
    check(len(pts["idx"]) > 10_000 and (pts["depth"] > 0).all(), f"{len(pts['idx']):,} visible points in front of the camera")

    # ---- 2. positions
    sites = positions.depth_bands(pts, n=20, seed=0)
    print("2. positions")
    check(len(sites) == 20 and all(len(s["candidates"]) for s in sites), "20 depth bands, each with candidate anchors")

    # ---- 3. measure (1 m of curb per slice)
    recs = [r for r in (measure.measure_site(pts, s, along_length=1.0) for s in sites) if r]
    print("3. measure")
    check(len(recs) >= 18, f"{len(recs)}/20 slices fitted")
    side_ok = all((r["curb_center"][0] > 0) == (r["side"] == "right") for r in recs)
    check(side_ok, "every slice is on the curb side it says")
    xyz_ok = all(np.allclose(pts["cloud"]["xyz"][r["cloud_idx"], 2], r["z"]) and
                 np.allclose((pts["cloud"]["xyz"][r["cloud_idx"], :2] - r["mean"]) @ r["normal"], r["s"]) for r in recs)
    check(xyz_ok, "cloud_idx gives back exactly the slice's points (z and across-curb position)")
    # away from the driveway's ends (a slice there mixes both heights by design)
    clean = [r for r in recs if min(abs(r["curb_center"][1] - e) for e in DRIVEWAY) > 0.7]
    err = np.array([abs(r["step_cm"] - true_step(r)) for r in clean])
    check(np.median(err) < 0.5 and err.max() < 1.0,
          f"step heights vs truth: median error {np.median(err):.2f} cm, max {err.max():.2f} cm ({len(clean)} slices)")
    on_drive = [r for r in clean if true_step(r) == DRIVEWAY_H]
    print(f"     ({len(on_drive)} of them on the driveway: " + ", ".join(f"{r['step_cm']:.1f}" for r in on_drive) + " cm)")

    # ---- 4. save / load
    print("4. save / load")
    with tempfile.TemporaryDirectory() as tmp:
        path = slices_io.save(Path(tmp) / "x.npz", pts, recs, dict(test=True), len(sites))
        meta, back = slices_io.load(path)
        same = len(back) == len(recs) and all(
            all(np.array_equal(np.asarray(b[k]), np.asarray(r[k])) for k in slices_io.PER_SLICE + slices_io.RAGGED) and
            all(np.array_equal(np.asarray(b["fit"][k]), np.asarray(r["fit"][k])) for k in slices_io.FIT_KEYS)
            for b, r in zip(back, recs))
        check(same, "everything saved comes back identical")
        check(meta["settings"] == dict(test=True) and meta["n_sites"] == 20, "settings and site count saved")

    # ---- reproducibility
    again = [r for r in (measure.measure_site(pts, s, along_length=1.0) for s in positions.depth_bands(pts, n=20, seed=0)) if r]
    check([r["step_cm"] for r in again] == [r["step_cm"] for r in recs], "the same seed gives identical results")

    print(f"\n{'all checks passed' if not fails else f'{fails} check(s) FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
