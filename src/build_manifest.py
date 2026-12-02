"""
Build the training manifest: one row per accepted slice, from one or more run folders.

    python build_manifest.py ../outputs/runs/big_run_1
    python build_manifest.py ../outputs/runs/big_run_1 ../outputs/runs/big_run_2 --out ../outputs/manifest.csv
    python build_manifest.py ../outputs/pre_spacing_restored --block-m 100

A run folder is any folder of *_slices.npz files (compute_slices.py --out ...); a run.json next to them is
used if present but not required. The manifest is a table you can always rebuild from the run folders, so
never edit it by hand: put accept/reject decisions and splits in their own files, keyed by sample_id.

Each row says which curb slice this is, where it is in the photo, how far away it is, where it is in the
world (and which block of the map, for splitting), and the height the pipeline measured. Columns:

  run_id, sample_id          the key is (run_id, sample_id); sample_id is the same id the annotation tools use
  seq, cam_id, frame, band_index, slice_index
  side                       curb side in the world as saved by the pipeline (left/right/unknown)
  camera_side                side as seen from the camera (used to mirror crops)
  camera_depth_m             distance along the camera axis to the curb point
  target_depth_m             the band the slice was sampled for
  height_cm                  the pipeline's curb height (the training label)
  fit_mse                    quality of the slice fit
  evidence_tier              how the height was accepted (e.g. raised_curb); "unknown" for older runs
  acceptance_policy
  u, v, focal_px             curb point in the photo (pixels) and focal length, for cropping
  x, y, z                    curb point in world metres
  cam_x, cam_y, cam_z        where the camera was when the photo was taken (world metres)
  block_id                   <seq>:<ix>_<iy>, the world grid cell of (x, y), block size --block-m
  image_path, image_exists
  npz_path, npz_sha256       the file the row came from, and its hash

A sidecar <out>.meta.json records when and from what the manifest was built (runs, git commit, settings).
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

import manual_reference
from compute_slices import RUN_FILE, git_state

DEFAULT_BLOCK_M = 100.0

COLUMNS = [
    "run_id", "sample_id", "seq", "cam_id", "frame", "band_index", "slice_index",
    "side", "camera_side", "camera_depth_m", "target_depth_m", "height_cm", "fit_mse",
    "evidence_tier", "acceptance_policy",
    "u", "v", "focal_px", "x", "y", "z", "cam_x", "cam_y", "cam_z", "block_id",
    "image_path", "image_exists", "npz_path", "npz_sha256",
]


def accepted_tier(attempts_json, band_index):
    """evidence_tier of the accepted attempt for this band, or 'unknown' (older files, odd layouts)."""
    try:
        attempts = json.loads(attempts_json)[band_index]
        for attempt in attempts:
            if attempt.get("decision") == "accepted":
                return attempt.get("evidence_tier", "geometry_only")
    except (ValueError, IndexError, TypeError, AttributeError):
        pass
    return "unknown"


def block_id(seq, x, y, block_m):
    return f"{seq}:{int(np.floor(x / block_m))}_{int(np.floor(y / block_m))}"


def _num(value, digits):
    value = float(value)
    return "" if not np.isfinite(value) else round(value, digits)


def run_rows(run_dir, block_m):
    """All rows for one run folder (one row per accepted slice)."""
    run_dir = Path(run_dir)
    samples = manual_reference.load_samples(run_dir)    # one run at a time: ids can repeat across runs
    by_file = {}
    for sample in samples:
        by_file.setdefault(sample["source"]["path"], []).append(sample)

    rows = []
    for path, group in sorted(by_file.items()):
        with np.load(path, allow_pickle=False) as data:
            focal = float(np.asarray(data["proj_matrix"], float)[0, 0])
            cam = np.asarray(data["cam_to_world"], float)[:3, 3]
            attempts_json = str(data["candidate_attempts_json"]) if "candidate_attempts_json" in data else "[]"
            for sample in sorted(group, key=lambda s: s["source"]["slice_index"]):
                src = sample["source"]
                k = src["slice_index"]
                xyz = np.asarray(data["anchors_3d"][k], float)
                uv = np.asarray(data["anchors_uv"][k], float)
                rows.append(dict(
                    run_id=run_dir.resolve().name, sample_id=sample["sample_id"],
                    seq=src["seq"], cam_id=src["cam_id"], frame=src["frame"],
                    band_index=src["band_index"], slice_index=k,
                    side=src["side"],
                    camera_side=str(data["camera_sides"][k]) if "camera_sides" in data else "unknown",
                    camera_depth_m=_num(data["camera_depths"][k], 4),
                    target_depth_m=_num(data["distances"][k], 4),
                    height_cm=_num(data["steps_cm"][k], 4),
                    fit_mse=_num(data["fit_mse"][k], 8),
                    evidence_tier=accepted_tier(attempts_json, src["band_index"]),
                    acceptance_policy=sample["model_acceptance_policy"],
                    u=_num(uv[0], 3), v=_num(uv[1], 3), focal_px=_num(focal, 3),
                    x=_num(xyz[0], 4), y=_num(xyz[1], 4), z=_num(xyz[2], 4),
                    cam_x=_num(cam[0], 4), cam_y=_num(cam[1], 4), cam_z=_num(cam[2], 4),
                    block_id=block_id(src["seq"], xyz[0], xyz[1], block_m),
                    image_path=sample["image_path"], image_exists=Path(sample["image_path"]).is_file(),
                    npz_path=path, npz_sha256=src["sha256"],
                ))
    return rows


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_info(run_dir, n_rows):
    info = dict(path=str(Path(run_dir).resolve()), run_id=Path(run_dir).resolve().name, n_rows=n_rows,
                n_npz=len(list(Path(run_dir).glob("*_slices.npz"))))
    run_file = Path(run_dir) / RUN_FILE
    if run_file.is_file():
        try:
            record = json.loads(run_file.read_text())
            info["run_json_sha256"] = _sha256(run_file)
            info["invocations"] = [dict(created_at=i.get("created_at"), command=i.get("command"),
                                        git=i.get("git"), fit_kwargs=i.get("fit_kwargs"))
                                   for i in record.get("invocations", [])]
        except ValueError:
            info["run_json"] = "unreadable"
    else:
        info["run_json"] = "missing (run made before run.json existed)"
    return info


def _pct(values, qs=(0, 10, 50, 90, 100)):
    values = np.asarray([v for v in values if v != ""], float)
    if not len(values):
        return "-"
    return "  ".join(f"p{q}={np.percentile(values, q):.1f}" for q in qs)


def summarize(rows):
    print(f"\n{len(rows)} rows, {len({(r['run_id'], r['sample_id']) for r in rows})} unique (run, sample)")
    for run in sorted({r["run_id"] for r in rows}):
        sub = [r for r in rows if r["run_id"] == run]
        print(f"\n  run {run}: {len(sub)} slices, {len({r['frame'] for r in sub})} frames")
        print(f"    height_cm      {_pct([r['height_cm'] for r in sub])}")
        print(f"    camera_depth_m {_pct([r['camera_depth_m'] for r in sub])}")
        print(f"    side           {dict(Counter(r['side'] for r in sub))}")
        print(f"    evidence_tier  {dict(Counter(r['evidence_tier'] for r in sub))}")
        blocks = Counter(r["block_id"] for r in sub)
        counts = sorted(blocks.values())
        print(f"    blocks         {len(blocks)} blocks, slices per block min/median/max = "
              f"{counts[0]}/{counts[len(counts) // 2]}/{counts[-1]}")
    ids = Counter(r["sample_id"] for r in rows)
    repeated = sum(1 for n in ids.values() if n > 1)
    if repeated:
        print(f"\n  note: {repeated} sample_id(s) appear in more than one run; pick the run you want when "
              "training, or the same curb point is counted twice")
    missing = sum(1 for r in rows if not r["image_exists"])
    if missing:
        print(f"\n  WARNING: {missing} row(s) point at an image that isn't on this machine "
              "(image_path comes from where the run was made)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folder(s) containing *_slices.npz")
    ap.add_argument("--out", type=Path, default=Path.cwd().parent / "outputs" / "manifest.csv")
    ap.add_argument("--block-m", type=float, default=DEFAULT_BLOCK_M,
                    help=f"side of the square map blocks used for block_id (default {DEFAULT_BLOCK_M:g} m)")
    a = ap.parse_args(argv)
    if a.block_m <= 0:
        ap.error("--block-m must be positive")
    names = [r.resolve().name for r in a.runs]
    if len(set(names)) != len(names):
        ap.error(f"run folders need distinct names (they become run_id): {names}")

    rows, infos = [], []
    for run in a.runs:
        if not run.is_dir():
            ap.error(f"not a folder: {run}")
        try:
            got = run_rows(run, a.block_m)
        except ValueError as exc:
            print(f"error in {run}: {exc}", file=sys.stderr)
            return 2
        print(f"{run}: {len(got)} slices")
        rows.extend(got)
        infos.append(_run_info(run, len(got)))
    if not rows:
        print("no slices found", file=sys.stderr)
        return 1

    rows.sort(key=lambda r: (r["run_id"], r["seq"], r["cam_id"], r["frame"], r["band_index"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(
        format_version=1, created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        manifest=str(a.out.resolve()), manifest_sha256=_sha256(a.out), n_rows=len(rows),
        block_m=a.block_m, git=git_state(), columns=COLUMNS, runs=infos)
    meta_path = a.out.with_name(a.out.stem + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    summarize(rows)
    print(f"\nwrote {a.out}\n      {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())