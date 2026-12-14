"""
No-image baselines for curb height. Run these first: a model that uses the image has to beat them.

All baselines are fit on TRAIN ONLY and scored with the same `scores()` as train_hog.py, using the original
deduplication weights (`dedup_weight`). Validation is always scored. Test is scored only with --evaluate-test,
which should be used once, after everything else is frozen.

Constant predictors (no inputs):
  constant_weighted_median   dedup-weighted median of training heights. This is THE baseline: it minimizes
                             weighted MAE among constant predictors. It is not the validation median.
  constant_weighted_mean     dedup-weighted mean of training heights (minimizes RMSE; the gap to the median
                             shows how skewed the heights are).
  median_by_side             weighted median per camera_side (left / right).
  median_by_depth            weighted median per camera_depth_m bin (edges via --depth-edges).
  median_by_side_depth       weighted median per (camera_side, depth bin) cell. Cells with fewer than
                             --min-cell-n training samples fall back to the median of their side.

Metadata-only model (still no pixels):
  metadata_ridge             Ridge on camera_depth_m, camera_side (left = 1), u, v, focal_px. Weights are
                             normalized to mean 1 for fitting; scaler fit on train only; alpha chosen by
                             minimum weighted validation MAE.
Location columns (x, y, z, cam_*, block_id) are deliberately NOT used: they let a model memorize places,
which the location split is designed to prevent.

Usage (from src/):
  python train_baseline.py "$DATA" --split "$SPLIT" --out ../outputs/baseline/expanded
  python train_baseline.py "$DATA" --split "$SPLIT" --out ../outputs/baseline/expanded --evaluate-test
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Reuse the exact loader (manifest/split hash check, gap removal, photo-leak check) and the metrics.
from dataset.loading import key, load_dataset
from models.hog import scores

PRIMARY = "constant_weighted_median"
META_FEATURES = ["camera_depth_m", "camera_side_is_left", "u", "v", "focal_px"]


# ============================================================
# HELPERS
# ============================================================

def weighted_median(y, w):
    """Smallest value whose cumulative weight reaches half of the total weight."""
    order = np.argsort(y, kind="stable")
    y, w = y[order], w[order]
    cum = np.cumsum(w)
    return float(y[np.searchsorted(cum, 0.5 * cum[-1])])


def arrays(rows):
    y = np.array([float(r["height_cm"]) for r in rows])
    w = np.array([r["dedup_weight"] for r in rows])
    depth = np.array([float(r["camera_depth_m"]) for r in rows])
    left = np.array([r["camera_side"] == "left" for r in rows])
    u = np.array([float(r["u"]) for r in rows])
    v = np.array([float(r["v"]) for r in rows])
    focal = np.array([float(r["focal_px"]) for r in rows])

    if (
        not np.isfinite(y).all()
        or not np.isfinite(w).all()
        or np.any(w <= 0)
        or not np.isfinite(depth).all()
        or not np.isfinite(u).all()
        or not np.isfinite(v).all()
        or not np.isfinite(focal).all()
    ):
        raise ValueError("Invalid height, weight or metadata value.")

    unknown = {r["camera_side"] for r in rows} - {"left", "right"}
    if unknown:
        raise ValueError(f"Unexpected camera_side values: {unknown}")

    return {
        "y": y, "w": w, "depth": depth, "left": left,
        "X": np.column_stack([depth, left.astype(float), u, v, focal]),
    }


def depth_bin(depth, edges):
    """Bin index per depth; edges are inner boundaries, so len(edges)+1 bins."""
    return np.searchsorted(np.asarray(edges, float), depth, side="right")


def bin_labels(edges):
    e = [f"{x:g}" for x in edges]
    return [f"<{e[0]}"] + [f"{a}-{b}" for a, b in zip(e[:-1], e[1:])] + [f">={e[-1]}"]


# ============================================================
# BASELINES
# ============================================================

def fit_constants(tr, edges, min_cell_n):
    """Everything the constant predictors need, computed from training data only."""
    y, w = tr["y"], tr["w"]
    bins = depth_bin(tr["depth"], edges)
    glob = weighted_median(y, w)

    side_med = {}
    for name, mask in (("left", tr["left"]), ("right", ~tr["left"])):
        side_med[name] = weighted_median(y[mask], w[mask]) if mask.any() else glob

    depth_med = {}
    for b in range(len(edges) + 1):
        mask = bins == b
        depth_med[b] = weighted_median(y[mask], w[mask]) if mask.any() else glob

    cell_med, cell_n = {}, {}
    for name, side_mask in (("left", tr["left"]), ("right", ~tr["left"])):
        for b in range(len(edges) + 1):
            mask = side_mask & (bins == b)
            cell_n[(name, b)] = int(mask.sum())
            cell_med[(name, b)] = (
                weighted_median(y[mask], w[mask])
                if mask.sum() >= min_cell_n else side_med[name]
            )

    return {
        "median": glob,
        "mean": float(np.average(y, weights=w)),
        "side": side_med,
        "depth": depth_med,
        "cell": cell_med,
        "cell_n": cell_n,
    }


def predict_constants(c, d, edges):
    n = len(d["y"])
    bins = depth_bin(d["depth"], edges)
    sides = np.where(d["left"], "left", "right")
    return {
        "constant_weighted_median": np.full(n, c["median"]),
        "constant_weighted_mean": np.full(n, c["mean"]),
        "median_by_side": np.array([c["side"][s] for s in sides]),
        "median_by_depth": np.array([c["depth"][b] for b in bins]),
        "median_by_side_depth": np.array(
            [c["cell"][(s, b)] for s, b in zip(sides, bins)]
        ),
    }


def breakdowns(d, preds, edges):
    """Weighted MAE and n by camera side and by depth bin, per model."""
    labels = bin_labels(edges)
    bins = depth_bin(d["depth"], edges)
    groups = {
        f"side={name}": mask
        for name, mask in (("left", d["left"]), ("right", ~d["left"]))
    }
    groups.update({f"depth={labels[b]}": bins == b for b in range(len(labels))})

    out = {}
    for model, p in preds.items():
        err = np.abs(p - d["y"])
        out[model] = {
            g: {
                "n": int(m.sum()),
                "weighted_mae_cm": float(np.average(err[m], weights=d["w"][m])),
            }
            for g, m in groups.items() if m.any()
        }
    return out


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument(
        "--depth-edges", type=float, nargs="+", default=[6, 8, 10, 12],
        help="Inner depth bin boundaries in metres (default: <6, 6-8, 8-10, 10-12, >=12).",
    )
    ap.add_argument("--min-cell-n", type=int, default=10,
                    help="Minimum train samples for a side x depth cell median.")
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.1, 1, 10, 100, 1000, 10000])
    ap.add_argument("--evaluate-test", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if (
        any(a <= 0 for a in args.alphas)
        or sorted(args.depth_edges) != list(args.depth_edges)
        or len(set(args.depth_edges)) != len(args.depth_edges)
        or args.min_cell_n < 1
    ):
        ap.error("Alphas must be positive, depth edges strictly increasing, min-cell-n >= 1.")

    manifest = args.dataset / "manifest.csv"
    splits = args.dataset / "splits" / args.split / "splits.csv"
    data = load_dataset(manifest, splits)
    edges = args.depth_edges

    print("Split counts:", {s: len(r) for s, r in data.items()})

    if not data["train"] or not data["val"]:
        ap.error("A nonempty train and val split is required.")
    if args.evaluate_test and not data["test"]:
        ap.error("Test split is empty.")

    tiers = Counter(r.get("evidence_tier", "?") for s in data.values() for r in s)
    print("Evidence tiers in used splits:", dict(tiers))

    d = {"train": arrays(data["train"]), "val": arrays(data["val"])}
    if args.evaluate_test:
        d["test"] = arrays(data["test"])

    # ---- fit (train only) ----
    consts = fit_constants(d["train"], edges, args.min_cell_n)
    print(f"\nTrain weighted median: {consts['median']:.3f} cm, "
          f"weighted mean: {consts['mean']:.3f} cm")

    weight = d["train"]["w"] / d["train"]["w"].mean()  # keeps alpha comparable across runs
    trials, best = [], None
    for alpha in args.alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(
            d["train"]["X"], d["train"]["y"],
            standardscaler__sample_weight=weight,
            ridge__sample_weight=weight,
        )
        mae = float(np.average(
            np.abs(model.predict(d["val"]["X"]) - d["val"]["y"]),
            weights=d["val"]["w"],
        ))
        trials.append({"alpha": alpha, "weighted_val_mae_cm": mae})
        print(f"alpha={alpha:<10g} weighted validation MAE={mae:.3f} cm")
        if best is None or mae < best[0]:
            best = (mae, alpha, model)
    _, alpha, ridge = best
    print(f"Selected alpha: {alpha}")

    # ---- predict + score ----
    preds, metrics, parts = {}, {}, {}
    for split, dd in d.items():
        p = predict_constants(consts, dd, edges)
        p["metadata_ridge"] = ridge.predict(dd["X"])
        preds[split] = p
        metrics[split] = {m: scores(dd["y"], v, dd["w"]) for m, v in p.items()}
        parts[split] = breakdowns(dd, p, edges)

    # ---- save ----
    args.out.mkdir(parents=True, exist_ok=True)
    models = list(preds["val"])

    # predictions.csv: same columns as train_hog.py, for the primary constant baseline, so sample IDs
    # line up across outputs. predictions_all_models.csv: one prediction column per baseline.
    with (args.out / "predictions.csv").open("w", newline="") as f1, \
         (args.out / "predictions_all_models.csv").open("w", newline="") as f2:
        w1, w2 = csv.writer(f1), csv.writer(f2)
        w1.writerow(["run_id", "sample_id", "split", "depth_m", "weight",
                     "reference_cm", "prediction_cm", "error_cm"])
        w2.writerow(["run_id", "sample_id", "split", "depth_m", "camera_side", "weight",
                     "reference_cm", *models])
        for split, dd in d.items():
            for i, row in enumerate(data[split]):
                ref = dd["y"][i]
                prim = preds[split][PRIMARY][i]
                w1.writerow([*key(row), split, row["camera_depth_m"], dd["w"][i],
                             ref, prim, prim - ref])
                w2.writerow([*key(row), split, row["camera_depth_m"], row["camera_side"],
                             dd["w"][i], ref, *[preds[split][m][i] for m in models]])

    report = {
        "split": args.split,
        "primary_baseline": PRIMARY,
        "depth_edges_m": edges,
        "depth_bin_labels": bin_labels(edges),
        "fitted_on": "train only",
        "constants": {
            "weighted_median_cm": consts["median"],
            "weighted_mean_cm": consts["mean"],
            "median_by_side_cm": consts["side"],
            "median_by_depth_cm": {bin_labels(edges)[b]: v for b, v in consts["depth"].items()},
            "side_depth_train_n": {f"{s}|{bin_labels(edges)[b]}": n
                                   for (s, b), n in consts["cell_n"].items()},
        },
        "metadata_ridge": {
            "features": META_FEATURES,
            "alpha": alpha,
            "trials": trials,
            "coef_standardized": dict(zip(META_FEATURES, map(float, ridge[-1].coef_))),
            "intercept_cm": float(ridge[-1].intercept_),
        },
        "metrics": metrics,
        "breakdowns": parts,
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))

    # ---- summary table ----
    for split in d:
        print(f"\n{split.upper()} (n={len(d[split]['y'])})")
        print(f"{'model':<28}{'wMAE':>8}{'wRMSE':>8}{'bias':>8}{'<=2cm':>8}{'<=3cm':>8}")
        for m in models:
            s = metrics[split][m]
            print(f"{m:<28}{s['weighted_mae_cm']:>8.3f}{s['weighted_rmse_cm']:>8.3f}"
                  f"{s['weighted_bias_cm']:>8.3f}{s['weighted_within_2cm']:>8.3f}"
                  f"{s['weighted_within_3cm']:>8.3f}")

    if not args.evaluate_test:
        print("\nTest was not evaluated. Add --evaluate-test once all settings are frozen.")


if __name__ == "__main__":
    main()