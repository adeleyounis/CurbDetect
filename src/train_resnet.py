
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import torch

from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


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

        # Exclude spatial safety-gap samples.
        if split == "gap":
            continue

        if split not in data:
            raise ValueError(
                f"Unexpected split: {split}"
            )

        m = {
            **index[k],
            "split": split,
            "dedup_weight": float(r["dedup_weight"]),
        }

        # Check that a photo does not cross splits.
        photo = (m["seq"], m["frame"])

        if (
            photo in photo_splits
            and photo_splits[photo] != split
        ):
            raise ValueError(
                f"Photo crosses splits: {photo}"
            )

        photo_splits[photo] = split

        data[split].append(m)

    return data


# ============================================================
# IMAGE LOADING
# ============================================================

def image_path(row, root):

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

    path = Path(row["image_path"])

    if path.is_file():
        return path

    raise FileNotFoundError(
        f"Image missing: {local} (original: {path})"
    )


@lru_cache(maxsize=4)
def load_image(path):

    with Image.open(path) as im:

        # Unlike HOG, retain all three RGB channels.
        return np.asarray(
            im.convert("RGB")
        ).copy()


# ============================================================
# CROP EXTRACTION
# ============================================================

def get_crop(row, args):

    image = load_image(
        image_path(row, args.root)
    )

    H, W = image.shape[:2]

    u = float(row["u"])
    v = float(row["v"])

    if not (
        np.isfinite([u, v]).all()
        and 0 <= u < W
        and 0 <= v < H
    ):
        raise ValueError(
            f"Invalid curb anchor: {key(row)}"
        )

    # Same fixed-pixel crop as the HOG baseline.
    side = args.crop_px

    x0 = round(u - side / 2)
    y0 = round(v - side / 2)

    # Pad image boundaries using edge pixels.
    xx = np.clip(
        np.arange(x0, x0 + side),
        0,
        W - 1,
    )

    yy = np.clip(
        np.arange(y0, y0 + side),
        0,
        H - 1,
    )

    crop = Image.fromarray(
        image[np.ix_(yy, xx)]
    )

    # Normalize left/right curb orientation.
    if row["camera_side"] == "left":
        crop = ImageOps.mirror(crop)

    return crop


# ============================================================
# DEVICE SELECTION
# ============================================================

def choose_device(name):

    if name != "auto":
        return torch.device(name)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ============================================================
# RESNET FEATURE EXTRACTOR
# ============================================================

def build_backbone(device):

    # Load pretrained ImageNet weights.
    model = resnet18(weights=WEIGHTS)

    # Remove the original classification layer.
    # The output is now a 512-dimensional vector.
    model.fc = nn.Identity()
    model.avgpool = nn.AdaptiveAvgPool2d((2, 2))

    # Freeze all ResNet parameters.
    model.requires_grad_(False)

    # Disable training-mode batch normalization.
    model = model.to(device).eval()

    # Use ImageNet normalization.
    preset = WEIGHTS.transforms()

    # Retain the entire curb crop instead of
    # applying another centre crop.
    preprocess = transforms.Compose([
        transforms.Resize(
            (224, 224),
            antialias=True,
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=preset.mean,
            std=preset.std,
        ),
    ])

    return model, preprocess


# ============================================================
# BATCH FEATURE EXTRACTION
# ============================================================

@torch.inference_mode()
def extract(rows, args, backbone, preprocess, device):

    y = np.array([
        float(r["height_cm"])
        for r in rows
    ])

    w = np.array([
        r["dedup_weight"]
        for r in rows
    ])

    if (
        not np.isfinite(y).all()
        or not np.isfinite(w).all()
        or np.any(w <= 0)
    ):
        raise ValueError(
            "Invalid height or weight."
        )

    chunks = []

    for i in range(
        0, len(rows), args.batch_size
    ):

        batch_rows = rows[
            i:i + args.batch_size
        ]

        batch = torch.stack([
            preprocess(get_crop(r, args))
            for r in batch_rows
        ]).to(device)

        # Input:  (batch_size, 3, 224, 224)
        # Output: (batch_size, 512)
        features = backbone(batch).cpu().numpy()

        chunks.append(features)

        completed = min(
            i + len(batch_rows),
            len(rows),
        )

        print(
            f"\r  {completed}/{len(rows)}",
            end="",
            flush=True,
        )

    print()

    X = np.concatenate(
        chunks,
        axis=0,
    ).astype(np.float64)

    return X, y, w


# ============================================================
# EVALUATION METRICS
# ============================================================

def scores(y, pred, w):

    err = pred - y

    return {
        "n": len(y),

        "mae_cm": float(
            np.mean(np.abs(err))
        ),

        "weighted_mae_cm": float(
            np.average(
                np.abs(err),
                weights=w,
            )
        ),

        "weighted_rmse_cm": float(
            np.sqrt(
                np.average(
                    err ** 2,
                    weights=w,
                )
            )
        ),

        "weighted_bias_cm": float(
            np.average(
                err,
                weights=w,
            )
        ),

        "weighted_within_2cm": float(
            np.average(
                np.abs(err) <= 2,
                weights=w,
            )
        ),

        "weighted_within_3cm": float(
            np.average(
                np.abs(err) <= 3,
                weights=w,
            )
        ),
    }


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description="Frozen ResNet-18 + Ridge regression"
    )

    ap.add_argument(
        "dataset",
        type=Path,
    )

    ap.add_argument(
        "--split",
        required=True,
    )

    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "KITTI-360",
    )

    ap.add_argument(
        "--crop-px",
        type=int,
        default=128,
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    ap.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )

    ap.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[
            0.1, 1, 10, 100, 300,
            1000, 3000, 10000, 30000,
        ],
    )

    ap.add_argument(
        "--evaluate-test",
        action="store_true",
    )

    ap.add_argument(
        "--out",
        type=Path,
        required=True,
    )

    args = ap.parse_args()

    if args.crop_px < 2 or args.batch_size < 1:
        ap.error(
            "Crop size and batch size must be valid positive integers."
        )

    if any(
        not np.isfinite(a) or a <= 0
        for a in args.alphas
    ):
        ap.error(
            "Alphas must be finite and positive."
        )

    # --------------------------------------------------------
    # Load existing dataset splits
    # --------------------------------------------------------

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
        {
            s: len(rows)
            for s, rows in data.items()
        },
    )

    if not data["train"] or not data["val"]:
        ap.error(
            "Nonempty training and validation splits are required."
        )

    if args.evaluate_test and not data["test"]:
        ap.error("Test split is empty.")

    # --------------------------------------------------------
    # Initialize ResNet
    # --------------------------------------------------------

    device = choose_device(args.device)

    print("Device:", device)

    backbone, preprocess = build_backbone(device)

    # --------------------------------------------------------
    # Extract pretrained features
    # --------------------------------------------------------

    print("Extracting training features...")

    X, y, w = extract(
        data["train"],
        args,
        backbone,
        preprocess,
        device,
    )

    print("Extracting validation features...")

    Xv, yv, wv = extract(
        data["val"],
        args,
        backbone,
        preprocess,
        device,
    )

    print(
        "Training feature shape:",
        X.shape,
    )

    # Normalize weights to keep alpha comparable.
    weight = w / w.mean()

    # --------------------------------------------------------
    # Ridge regression hyperparameter search
    # --------------------------------------------------------

    trials = []
    best = None

    for alpha in args.alphas:

        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=alpha),
        )

        model.fit(
            X,
            y,
            standardscaler__sample_weight=weight,
            ridge__sample_weight=weight,
        )

        pred = model.predict(Xv)

        mae = float(
            np.average(
                np.abs(pred - yv),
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

    best_mae, alpha, model = best

    print(f"\nSelected alpha: {alpha}")
    print(
        f"Best validation MAE: {best_mae:.3f} cm"
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "backbone": "resnet18",
        "weights": WEIGHTS.name,
        "frozen": True,
        "pooling": "global_average",
        "feature_dim": int(X.shape[1]),
        "crop_px": args.crop_px,
        "input_size": 224,
        "mirror_left": True,
        "border_padding": "edge",
        "split": args.split,

        "manifest_sha256": hashlib.sha256(
            manifest.read_bytes()
        ).hexdigest(),

        "splits_sha256": hashlib.sha256(
            splits.read_bytes()
        ).hexdigest(),

        "alpha": alpha,
        "trials": trials,
        "metrics": {},
    }

    sets = {
        "train": (X, y, w),
        "val": (Xv, yv, wv),
    }

    if args.evaluate_test:

        print(
            "Extracting held-out test features..."
        )

        sets["test"] = extract(
            data["test"],
            args,
            backbone,
            preprocess,
            device,
        )

    # --------------------------------------------------------
    # Export predictions
    # --------------------------------------------------------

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
                "resnet": scores(
                    ys, pred, ws
                ),
            }

            for row, target, p, wt in zip(
                data[split],
                ys,
                pred,
                ws,
            ):
                writer.writerow([
                    *key(row),
                    split,
                    row.get("camera_depth_m", ""),
                    wt,
                    target,
                    p,
                    p - target,
                ])

    # Verify that final validation metrics match
    # the hyperparameter search.
    assert np.isclose(
        report["metrics"]["val"]["resnet"]["weighted_mae_cm"],
        best_mae,
    )

    # --------------------------------------------------------
    # Save metrics and trained regression model
    # --------------------------------------------------------

    (args.out / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    # The ResNet backbone can be reconstructed from
    # the pretrained weights specified in the recipe.
    joblib.dump(
        {
            "model": model,
            "recipe": report,
        },
        args.out / "resnet_ridge.joblib",
    )

    print(
        json.dumps(
            report["metrics"],
            indent=2,
        )
    )

    print(
        f"\nSaved results to {args.out}"
    )


if __name__ == "__main__":
    main()
