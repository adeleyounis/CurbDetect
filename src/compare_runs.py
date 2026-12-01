"""
Compare two folders of slice results (*_slices.npz and *_candidates.json) and say whether they are identical.

    python compare_runs.py ../outputs/pre_spacing_restored ../outputs/refactor_step1

Only frames present in both folders are compared; frames in just one are listed. The pipeline is deterministic
(fixed seed), so a refactor that only moves code must give exactly equal arrays: any difference is reported
(file, key, how many values differ). --tol allows a small numeric tolerance for float arrays (default 0 = exact).
Exit status 0 = identical, 1 = differences (or nothing in common).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _equal(a, b, tol):
    if a.shape != b.shape:
        return False, f"shape {a.shape} vs {b.shape}"
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        same = np.isclose(a, b, rtol=tol, atol=tol, equal_nan=True) if tol else (a == b) | (np.isnan(a) & np.isnan(b))
        if same.all():
            return True, ""
        diff = np.abs(a - b)[~same]
        return False, f"{int((~same).sum())}/{a.size} values differ (max abs diff {np.nanmax(diff):.3g})"
    same = a == b
    return (True, "") if same.all() else (False, f"{int((~same).sum())}/{a.size} values differ")


def compare_npz(pa, pb, tol):
    problems = []
    with np.load(pa, allow_pickle=False) as a, np.load(pb, allow_pickle=False) as b:
        for key in sorted(set(a.files) ^ set(b.files)):
            problems.append(f"key {key!r} only in {'first' if key in a.files else 'second'} folder")
        for key in sorted(set(a.files) & set(b.files)):
            ok, why = _equal(a[key], b[key], tol)
            if not ok:
                problems.append(f"{key}: {why}")
    return problems


def _diff_json(a, b, path=""):
    """Paths where two JSON values differ (first few)."""
    if type(a) is not type(b):
        return [f"{path or '/'}: {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        out = [f"{path}/{k}: only in one" for k in sorted(set(a) ^ set(b))]
        for k in sorted(set(a) & set(b)):
            out += _diff_json(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _diff_json(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path, help="reference folder (e.g. the run you trust)")
    ap.add_argument("b", type=Path, help="new folder")
    ap.add_argument("--tol", type=float, default=0.0, help="relative/absolute tolerance for float arrays (default 0)")
    args = ap.parse_args(argv)

    names = {}
    for folder in (args.a, args.b):
        if not folder.is_dir():
            raise SystemExit(f"not a folder: {folder}")
        names[folder] = {p.name for p in folder.iterdir() if p.name.endswith(("_slices.npz", "_candidates.json"))}
    common = sorted(names[args.a] & names[args.b])
    for folder, other in ((args.a, args.b), (args.b, args.a)):
        only = sorted(names[folder] - names[other])
        if only:
            print(f"only in {folder}: {len(only)} file(s), e.g. {only[0]}  (not compared)")
    if not common:
        print("no files in common - nothing compared")
        return 1

    bad = 0
    for name in common:
        pa, pb = args.a / name, args.b / name
        if name.endswith(".npz"):
            problems = compare_npz(pa, pb, args.tol)
        else:
            problems = _diff_json(json.loads(pa.read_text()), json.loads(pb.read_text()))
        print(f"{'ok  ' if not problems else 'DIFF'} {name}")
        for p in problems[:8]:
            print(f"       {p}")
        if len(problems) > 8:
            print(f"       ... and {len(problems) - 8} more")
        bad += bool(problems)
    print(f"\n{len(common) - bad}/{len(common)} files identical" + ("" if not bad else f"  -  {bad} DIFFER"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
