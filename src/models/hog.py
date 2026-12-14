
import argparse
import csv
import hashlib
import json
from pathlib import Path

from dataset.loading import key, load_dataset
from dataset.crops import image_path, load_image

import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge

def features(row, args):
    image = load_image(image_path(row, args.root), grayscale=True)

    u = float(row["u"])
    v = float(row["v"])
    depth = float(row["camera_depth_m"])

    H, W = image.shape

    if not (
        np.isfinite([u, v, depth]).all()
        and depth > 0
        and 0 <= u < W
        and 0 <= v < H
    ):
        raise ValueError(
            f"Invalid anchor/depth: {key(row)}"
        )

    # Option A: Fixed-pixel crop (RGB-only baseline).
    side = args.crop_px

    # Option B: Metric crop using camera depth.
    if args.crop_m is not None:
        focal = float(row["focal_px"])

        if not np.isfinite(focal) or focal <= 0:
            raise ValueError(f"Invalid focal length: {key(row)}")

        side = max(2, round(args.crop_m * focal / depth))

    # Crop around the known curb location.
    x0 = round(u - side / 2)
    y0 = round(v - side / 2)

    # Edge padding preserves the centre near image borders.
    xx = np.clip(np.arange(x0, x0 + side), 0, W - 1)

    yy = np.clip(np.arange(y0, y0 + side), 0, H - 1)

    crop = Image.fromarray(image[np.ix_(yy, xx)])

    # Normalize curb orientation.
    if row["camera_side"] == "left":
        crop = ImageOps.mirror(crop)

    crop = crop.resize(
        (128, 128),
        Image.Resampling.BILINEAR,
    )

    image = np.asarray(
        crop, dtype=np.float32
    ) / 255.0

    # Histogram of Oriented Gradients.
    vector = hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(1, 1),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    # Optional camera-depth feature.
    if args.use_depth:
        vector = np.append(vector, depth)

    return vector


def extract(rows, args):
    y = np.array([
        float(r["height_cm"]) for r in rows
    ])

    w = np.array([
        r["dedup_weight"] for r in rows
    ])

    if (
        not np.isfinite(y).all()
        or not np.isfinite(w).all()
        or np.any(w <= 0)
    ):
        raise ValueError("Invalid height or weight.")

    X = np.stack([
        features(r, args) for r in rows
    ])

    return X, y, w


# ============================================================
# BASELINE AND EVALUATION
# ============================================================


def scores(y, pred, w):
    err = pred - y

    return {
        "n": len(y),

        "mae_cm": float(
            np.mean(abs(err))
        ),

        "weighted_mae_cm": float(
            np.average(abs(err), weights=w)
        ),

        "weighted_rmse_cm": float(
            np.sqrt(
                np.average(err ** 2, weights=w)
            )
        ),

        "weighted_bias_cm": float(
            np.average(err, weights=w)
        ),

        "weighted_within_2cm": float(
            np.average(abs(err) <= 2, weights=w)
        ),

        "weighted_within_3cm": float(
            np.average(abs(err) <= 3, weights=w)
        ),
    }


# ============================================================
# TRAINING
# ============================================================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("dataset", type=Path)
    ap.add_argument("--split", required=True)

    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "KITTI-360",
    )

    ap.add_argument(
        "--crop-px", type=int, default=128
    )

    ap.add_argument("--crop-m", type=float)

    ap.add_argument(
        "--use-depth", action="store_true"
    )

    ap.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.1, 1, 10, 100, 1000],
    )

    ap.add_argument(
        "--evaluate-test", action="store_true"
    )

    ap.add_argument(
        "--out", type=Path, required=True
    )

    args = ap.parse_args()

    if (
        args.crop_px < 2
        or (
            args.crop_m is not None
            and args.crop_m <= 0
        )
        or any(a <= 0 for a in args.alphas)
    ):
        ap.error("Crop sizes and alphas must be positive.")

    manifest = args.dataset / "manifest.csv"

    splits = (
        args.dataset
        / "splits"
        / args.split
        / "splits.csv"
    )

    data = load_dataset(manifest, splits)

    print(
        "Split counts:",
        {s: len(rows) for s, rows in data.items()}
    )

    if not data["train"] or not data["val"]:
        ap.error(
            "A nonempty train and val split is required."
        )

    if args.evaluate_test and not data["test"]:
        ap.error("Test split is empty.")

    print("Extracting training features...")
    X, y, w = extract(data["train"], args)

    print("Extracting validation features...")
    Xv, yv, wv = extract(data["val"], args)

    print("Training feature shape:", X.shape)

    # Normalize weights to keep alpha comparable.
    weight = w / w.mean()

    trials = []
    best = None
    
    for alpha in args.alphas:

        steps = [StandardScaler()]

        steps.append(Ridge(alpha=alpha))

        model = make_pipeline(*steps)

        model.fit(
            X,
            y,
            standardscaler__sample_weight=weight,
            ridge__sample_weight=weight,
        )

        predictions = model.predict(Xv)

        mae = float(
            np.average(
                abs(predictions - yv),
                weights=wv,
            )
        )

        trials.append({
            "alpha": alpha,
            "weighted_val_mae_cm": mae,
        })

        print(
            f"alpha={alpha:<10g} "
            f"weighted validation MAE={mae:.3f} cm"
        )

        if best is None or mae < best[0]:                
            best = (mae, alpha, model)

    _, alpha, model = best

    print(f"Selected alpha: {alpha}")


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    args.out.mkdir(
        parents=True, exist_ok=True
    )

    report = {
        "split": args.split,
        "alpha": alpha,
        "trials": trials,
        "crop_px": args.crop_px,
        "crop_m": args.crop_m,
        "use_depth": args.use_depth,
        "metrics": {},
    }

    sets = {
        "train": (X, y, w),
        "val": (Xv, yv, wv),
    }

    if args.evaluate_test:
        sets["test"] = extract(
            data["test"], args
        )

    with (args.out / "predictions.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "run_id",
            "sample_id",
            "split",
            "depth_m",
            "weight",
            "reference_cm",
            "prediction_cm",
            "error_cm",
        ])

        for split, (xs, ys, ws) in sets.items():

            pred = model.predict(xs)

            report["metrics"][split] = {
                "hog": scores(
                    ys, pred, ws
                ),
            }

            for row, target, p, weight in zip(
                data[split], ys, pred, ws
            ):
                writer.writerow([
                    *key(row),
                    split,
                    row["camera_depth_m"],
                    weight,
                    target,
                    p,
                    p - target,
                ])

    (args.out / "metrics.json").write_text(
        json.dumps(report, indent=2)
    )

    joblib.dump(
        {
            "model": model,
            "recipe": report,
            "hog_size": 128,
        },
        args.out / "hog_ridge.joblib",
    )

    print(
        json.dumps(report["metrics"], indent=2)
    )


if __name__ == "__main__":
    main()
