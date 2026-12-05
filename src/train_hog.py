
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ============================================================
# DATASET LOADING
# ============================================================

def key(row):
    return row["run_id"], row["sample_id"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_dataset(manifest, splits):
    # Verify that the splits belong to this manifest.
    meta = splits.with_suffix(".meta.json")

    if meta.exists():
        expected = json.loads(
            meta.read_text()
        ).get("manifest_sha256")

        actual = hashlib.sha256(
            manifest.read_bytes()
        ).hexdigest()

        if expected and expected != actual:
            raise ValueError(
                "Split was generated from a different manifest."
            )

    rows = read_csv(manifest)
    index = {key(r): r for r in rows}

    if len(index) != len(rows):
        raise ValueError("Duplicate manifest keys.")

    data = {
        s: [] for s in ("train", "val", "test")
    }

    seen = set()
    photo_splits = {}

    for r in read_csv(splits):
        k, split = key(r), r["split"]

        if k in seen or k not in index:
            raise ValueError(
                f"Duplicate or unknown split key: {k}"
            )

        seen.add(k)

        # Exclude Bia's spatial safety-gap samples.
        if split == "gap":
            continue

        if split not in data:
            raise ValueError(f"Unexpected split: {split}")

        m = {
            **index[k],
            "split": split,
            "dedup_weight": float(r["dedup_weight"]),
        }

        # Check that the same photo does not cross splits.
        photo = m["seq"], m["frame"]

        if (
            photo in photo_splits
            and photo_splits[photo] != split
        ):
            raise ValueError(f"Photo crosses splits: {photo}")

        photo_splits[photo] = split

        data[split].append(m)

    return data


# ============================================================
# IMAGE LOADING
# ============================================================

def image_path(row, root):
    # Resolve using the local KITTI-360 installation.
    local = (
        root
        / "data_2d_raw"
        / row["seq"]
        / f"image_{int(row['cam_id']):02d}"
        / "data_rect"
        / f"{int(row['frame']):010d}.png"
    )

    if local.is_file():
        return local

    # Fall back to the original manifest path.
    path = Path(row["image_path"])

    if path.is_file():
        return path

    raise FileNotFoundError(
        f"Image missing: {local} (original: {path})"
    )


@lru_cache(maxsize=4)
def load_image(path):
    with Image.open(path) as im:
        return np.asarray(
            ImageOps.grayscale(im)
        ).copy()


# ============================================================
# CROP EXTRACTION AND HOG FEATURES
# ============================================================

def features(row, args):
    image = load_image(
        image_path(row, args.root)
    )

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
            raise ValueError(
                f"Invalid focal length: {key(row)}"
            )

        side = max(
            2,
            round(args.crop_m * focal / depth)
        )

    # Crop around the known curb location.
    x0 = round(u - side / 2)
    y0 = round(v - side / 2)

    # Edge padding preserves the centre near image borders.
    xx = np.clip(
        np.arange(x0, x0 + side), 0, W - 1
    )

    yy = np.clip(
        np.arange(y0, y0 + side), 0, H - 1
    )

    crop = Image.fromarray(
        image[np.ix_(yy, xx)]
    )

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

    ap.add_argument(
        "--pca-components",
        type=int,
        nargs="+",
        default=None,
        help="Number of PCA components to evaluate",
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

    components = args.pca_components or [None]

    for n_components in components:

        if n_components is not None:
            max_components = min(X.shape[0] - 1, X.shape[1])

            if not 1 <= n_components <= max_components:
                raise ValueError(
                    f"PCA components must be between "
                    f"1 and {max_components}"
                )

        for alpha in args.alphas:

            steps = [StandardScaler()]

            if n_components is not None:
                steps.append(
                    PCA(
                        n_components=n_components,
                        svd_solver="randomized",
                        random_state=0,
                        whiten=False,
                    )
                )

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

            explained_variance = None

            if n_components is not None:
                explained_variance = float(
                    model.named_steps[
                        "pca"
                    ].explained_variance_ratio_.sum()
                )

            trials.append({
                "pca_components": n_components,
                "alpha": alpha,
                "weighted_val_mae_cm": mae,
                "explained_variance": explained_variance,
            })

            print(
                f"PCA={str(n_components):<5} "
                f"alpha={alpha:<10g} "
                f"weighted validation MAE={mae:.3f} cm"
            )

            if best is None or mae < best[0]:
                best = (
                    mae,
                    alpha,
                    n_components,
                    model,
                )

    _, alpha, n_components, model = best

    print(f"\nSelected PCA components: {n_components}")
    print(f"Selected alpha: {alpha}")

    if n_components is not None:
        explained = model.named_steps[
            "pca"
        ].explained_variance_ratio_.sum()

        print(f"Explained variance: {explained:.2%}")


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
        "pca_components": n_components,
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
