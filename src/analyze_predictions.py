
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

import numpy as np


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def load_predictions(path, split):

    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [
            r for r in csv.DictReader(f)
            if r["split"] == split
        ]

    if not rows:
        raise ValueError(
            f"No {split} predictions in {path}"
        )

    def column(name):
        return np.array([
            float(r[name]) for r in rows
        ])

    y = column("reference_cm")
    pred = column("prediction_cm")
    depth = column("depth_m")
    w = column("weight")

    # Weighted regression of predictions on reference heights.
    slope, intercept = np.polyfit(
        y,
        pred,
        deg=1,
        w=np.sqrt(w),
    )

    reference_mean = np.average(y, weights=w)
    prediction_mean = np.average(pred, weights=w)

    reference_std = np.sqrt(
        np.average((y - reference_mean)**2, weights=w)
    )

    prediction_std = np.sqrt(
        np.average((pred - prediction_mean)**2, weights=w)
    )

    print(f"Prediction slope: {slope:.3f}")
    print(f"Reference std: {reference_std:.3f} cm")
    print(f"Prediction std: {prediction_std:.3f} cm")
    print(f"Std ratio: {prediction_std / reference_std:.3f}")

    if (
        not np.isfinite(
            np.column_stack([y, pred, depth, w])
        ).all()
        or np.any(w <= 0)
    ):
        raise ValueError(
            "Nonfinite values or nonpositive weights"
        )

    return y, pred, depth, w


def save(fig, path):

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 1. PREDICTED VS REFERENCE HEIGHT
# ============================================================

def plot_predictions(y, pred, split, out):

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(
        y,
        pred,
        s=22,
        alpha=0.5,
    )

    lo = min(y.min(), pred.min())
    hi = max(y.max(), pred.max())

    pad = max(0.5, (hi - lo) * 0.05)

    # Perfect prediction reference line.
    ax.plot(
        [lo - pad, hi + pad],
        [lo - pad, hi + pad],
        "--",
        label="Perfect prediction",
    )

    ax.set(
        xlim=(lo - pad, hi + pad),
        ylim=(lo - pad, hi + pad),
        xlabel="Reference height (cm)",
        ylabel="Predicted height (cm)",
        title=f"Predicted vs. reference — {split}",
    )

    ax.set_aspect("equal", adjustable="box")
    ax.legend()

    save(fig, out / "predicted_vs_reference.png")


# ============================================================
# 2. RESIDUAL DISTRIBUTION
# ============================================================

def plot_residuals(errors, w, split, out):

    bias = np.average(errors, weights=w)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.hist(
        errors,
        bins=25,
        weights=w / w.sum(),
        edgecolor="white",
    )

    ax.axvline(
        0,
        linestyle="--",
        label="Zero error",
    )

    ax.axvline(
        bias,
        linestyle=":",
        label=f"Weighted bias: {bias:+.2f} cm",
    )

    ax.set(
        xlabel="Prediction - reference (cm)",
        ylabel="Weighted share of samples",
        title=f"Residual distribution — {split}",
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.legend()

    save(fig, out / "residual_distribution.png")


# ============================================================
# 3 / 4. BINNED WEIGHTED MAE
# ============================================================

def binned_mae(
    x,
    errors,
    w,
    width,
    xlabel,
    out_path,
):

    start = np.floor(x.min() / width) * width
    stop = np.ceil(x.max() / width) * width

    edges = np.arange(
        start,
        max(stop, start + width) + width / 2,
        width,
    )

    indices = np.clip(
        np.digitize(x, edges) - 1,
        0,
        len(edges) - 2,
    )

    labels = []
    counts = []
    maes = []

    for i, (lo, hi) in enumerate(
        zip(edges[:-1], edges[1:])
    ):

        mask = indices == i

        labels.append(f"{lo:g}–{hi:g}")
        counts.append(int(mask.sum()))

        if mask.any():

            mae = np.average(
                np.abs(errors[mask]),
                weights=w[mask],
            )

        else:
            mae = np.nan

        maes.append(mae)

    fig, ax = plt.subplots(figsize=(8, 4.5))

    positions = np.arange(len(labels))

    ax.bar(positions, maes)

    # Label each bin with its MAE and sample count.
    for i, (mae, n) in enumerate(
        zip(maes, counts)
    ):

        if n:

            ax.annotate(
                f"{mae:.2f}\nn={n}",
                (i, mae),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

    overall_mae = np.average(
        np.abs(errors),
        weights=w,
    )

    ax.axhline(
        overall_mae,
        linestyle="--",
        label=f"Overall MAE: {overall_mae:.2f} cm",
    )

    ax.set_xticks(positions, labels)

    ax.set(
        xlabel=xlabel,
        ylabel="Weighted MAE (cm)",
        title=f"Height error vs. {xlabel}",
    )

    ax.set_ylim(bottom=0)
    ax.margins(y=0.25)
    ax.legend(loc="best")

    save(fig, out_path)

    # Print the same results to the terminal.
    print(f"\n{xlabel}:")

    for label, n, mae in zip(
        labels, counts, maes
    ):

        print(
            f"  {label:>10}  "
            f"n={n:4d}  "
            f"MAE={mae:.3f} cm"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description="Analyze curb-height predictions"
    )

    ap.add_argument(
        "predictions",
        type=Path,
    )

    ap.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
    )

    ap.add_argument(
        "--out",
        type=Path,
    )

    args = ap.parse_args()

    out = args.out or (
        args.predictions.parent
        / f"diagnostics_{args.split}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    y, pred, depth, w = load_predictions(
        args.predictions,
        args.split,
    )

    errors = pred - y

    mae = np.average(
        np.abs(errors),
        weights=w,
    )

    bias = np.average(
        errors,
        weights=w,
    )

    print(f"Split: {args.split}")
    print(f"Samples: {len(y)}")
    print(f"Weighted MAE: {mae:.3f} cm")
    print(f"Weighted bias: {bias:+.3f} cm")

    # 1. Prediction scatter plot.
    plot_predictions(
        y, pred, args.split, out
    )

    # 2. Residual histogram.
    plot_residuals(
        errors, w, args.split, out
    )

    # 3. MAE by camera depth (2 m bins).
    binned_mae(
        depth,
        errors,
        w,
        width=2,
        xlabel="Camera depth (m)",
        out_path=out / "mae_vs_depth.png",
    )

    # 4. MAE by reference height (5 cm bins).
    binned_mae(
        y,
        errors,
        w,
        width=5,
        xlabel="Reference height (cm)",
        out_path=out / "mae_vs_height.png",
    )

    print(f"\nSaved plots to {out}")


if __name__ == "__main__":
    main()
