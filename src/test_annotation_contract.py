"""Contract between the slice NPZ files and the hand-annotation tools.

manual_reference.py (and therefore annotate_heights.py) open the *_slices.npz files directly with
np.load, not through results_io. So any change to how slices are saved or named must keep this
contract, or hand annotations stop matching their samples (an annotation is keyed by a sample_id
hashed from seq / cam_id / frame / band_index plus the slice's raw points).

Run from src/ on any folder (or files) of *_slices.npz:

    python test_annotation_contract.py ../outputs/pre_spacing_restored
    python test_annotation_contract.py ../outputs/pre_spacing_restored \
        --annotations ../outputs/manual_pre_spacing.json          # no annotation may be orphaned

Before changing the slicing / saving code, record the sample ids of the data you annotated, then
re-check after the change (exit code 1 on any failure):

    python test_annotation_contract.py ../outputs/pre_spacing_restored --save-ids ../outputs/ids_before.json
    ... change code, regenerate NOTHING in that folder ...
    python test_annotation_contract.py ../outputs/pre_spacing_restored --check-ids ../outputs/ids_before.json

New output must satisfy the same check, so a new run folder is annotatable the same way.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manual_reference as mr  # noqa: E402

# keys manual_reference.load_samples reads unconditionally (KeyError -> the file cannot be annotated)
REQUIRED_GLOBAL = ["seq", "frame", "cam_id", "road_id", "sidewalk_id", "n_slices", "image_path",
                   "means_xy", "normals_xy"]
# per-slice arrays: slice_<k>_<name>
REQUIRED_RAGGED = ["s", "z", "lab", "xyz"]
# read if present; they change what is shown or how a sample is identified, so keep their names.
# band_index is part of the sample_id: its VALUES must not change for already-annotated data.
OPTIONAL_PER_SLICE = ["band_index", "sides", "betas", "fit_c", "fit_width", "steps_cm", "distances"]
OPTIONAL_GLOBAL = ["acceptance_policy"]


def check_archive(path):
    """Return a list of problems with one *_slices.npz (empty list = annotatable)."""
    problems = []
    try:
        with np.load(path, allow_pickle=False) as d:
            files = set(d.files)
            for key in REQUIRED_GLOBAL:
                if key not in files:
                    problems.append(f"missing required key '{key}'")
            if problems:
                return problems
            n = int(d["n_slices"])
            for key in ("means_xy", "normals_xy"):
                if d[key].shape != (n, 2):
                    problems.append(f"{key} has shape {d[key].shape}, expected ({n}, 2)")
            for key in OPTIONAL_PER_SLICE:
                if key in files and len(d[key]) != n:
                    problems.append(f"{key} has {len(d[key])} rows, expected n_slices={n}")
            for k in range(n):
                for name in REQUIRED_RAGGED:
                    if f"slice_{k}_{name}" not in files:
                        problems.append(f"missing slice_{k}_{name}")
            if n and "band_index" not in files:
                problems.append("no band_index: samples fall back to the slice order, which changes "
                                "whenever the set of accepted slices changes")
    except (OSError, ValueError) as e:
        return [f"cannot open: {e}"]
    if not problems:
        try:   # the real loader: shapes, finiteness, unit normals, sample ids
            samples = mr.load_samples(path)
            if len(samples) != n:
                problems.append(f"loader returned {len(samples)} samples for n_slices={n}")
        except ValueError as e:
            problems.append(f"manual_reference.load_samples failed: {e}")
    return problems


def collect(paths):
    files = []
    for p in map(Path, paths):
        files += sorted(p.glob("*_slices.npz")) if p.is_dir() else [p]
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="folders or *_slices.npz files")
    ap.add_argument("--annotations", type=Path, help="annotation JSON: none of its sample ids may be orphaned")
    ap.add_argument("--save-ids", type=Path, help="write the current sample ids here")
    ap.add_argument("--check-ids", type=Path, help="every id saved earlier must still be produced")
    a = ap.parse_args(argv)

    files = collect(a.paths)
    if not files:
        print("no *_slices.npz found")
        return 1
    failed = 0
    for f in files:
        problems = check_archive(f)
        print(f"{'FAIL' if problems else 'ok  '} {f.name}")
        for p in problems:
            print(f"       - {p}")
        failed += bool(problems)

    ids = {}
    if not failed:
        samples = mr.load_samples(files)
        for s in samples:
            ids.setdefault(Path(s["source"]["path"]).name, []).append(s["sample_id"])
        print(f"{len(samples)} samples, {len({s['sample_id'] for s in samples})} unique ids")
        if len(samples) != len({s['sample_id'] for s in samples}):
            print("FAIL duplicate sample ids")
            failed += 1
        known = {s["sample_id"] for s in samples}
        if a.annotations:
            annotated = set(json.loads(a.annotations.read_text())["annotations"])
            orphans = annotated - known
            print(f"{len(annotated)} annotations, {len(orphans)} orphaned")
            failed += bool(orphans)
        if a.check_ids:
            before = {i for v in json.loads(a.check_ids.read_text()).values() for i in v}
            lost = before - known
            print(f"{len(before)} earlier ids, {len(lost)} no longer produced")
            failed += bool(lost)
        if a.save_ids:
            a.save_ids.write_text(json.dumps(ids, indent=1))
            print(f"saved ids -> {a.save_ids}")
    print("CONTRACT OK" if not failed else "CONTRACT BROKEN")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())