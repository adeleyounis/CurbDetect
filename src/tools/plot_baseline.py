"""
Plots (and a plain-English README) for the output folder of train_baseline.py.

  python plot_baseline.py ../outputs/baseline/expanded

Writes <run folder>/plots/*.png and <run folder>/plots/README.md. Reads only metrics.json and
predictions_all_models.csv from that folder, so it never touches images or the dataset.

Train and validation are shown. Test rows are ignored unless you pass --include-test, so that
looking at the plots cannot turn into peeking at the test set.
"""
import argparse
import csv
import json
import textwrap
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ look
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"

# Order = simple to complex. Colors follow the model in every plot.
MODELS = {
    "constant_weighted_median": dict(label="Constant median", color="#555555", ls="-", marker="o",
        what="Always predicts the typical training height (the weighted median). No inputs."),
    "constant_weighted_mean": dict(label="Constant mean", color="#9a9a9a", ls="--", marker="s",
        what="Always predicts the average training height. No inputs."),
    "median_by_side": dict(label="Median by side", color=YELLOW, ls="-.", marker="^",
        what="Predicts the typical height of left curbs or of right curbs."),
    "median_by_depth": dict(label="Median by depth", color=AQUA, ls=":", marker="v",
        what="Predicts the typical height of curbs at that distance from the camera (distance bins)."),
    "median_by_side_depth": dict(label="Median by side x depth", color=ORANGE, ls="-", marker="D",
        what="Typical height for each (left/right, distance bin) cell."),
    "metadata_ridge": dict(label="Metadata ridge", color=BLUE, ls="-", marker="o",
        what="A straight-line (ridge) model of distance, side, and where the curb appears in the photo "
             "(u, v). It still sees no pixels."),
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
})


# ------------------------------------------------------------------ data
def load(run_dir):
    metrics = json.loads((run_dir / "metrics.json").read_text())
    with (run_dir / "predictions_all_models.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    models = [m for m in MODELS if m in metrics["metrics"]["val"]]
    data = {}
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        data[split] = {
            "depth": np.array([float(r["depth_m"]) for r in sub]),
            "left": np.array([r["camera_side"] == "left" for r in sub]),
            "w": np.array([float(r["weight"]) for r in sub]),
            "y": np.array([float(r["reference_cm"]) for r in sub]),
            **{m: np.array([float(r[m]) for r in sub]) for m in models},
        }
    return metrics, data, models


def weighted_ecdf(values, weights, grid):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w) / w.sum()
    return np.interp(grid, v, cum, left=0.0)


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


# ------------------------------------------------------------------ plots
def plot_explained(data, models, metrics, path):
    d = data["train"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), models):
        ax.scatter(d["depth"], d["y"], s=7, c="#c9c9c9", alpha=0.6, linewidths=0, label="real curb heights")
        ax.scatter(d["depth"], d[m], s=9, c=MODELS[m]["color"], alpha=0.95, linewidths=0, label="what it predicts")
        ax.set_title(MODELS[m]["label"], loc="left", fontweight="bold", pad=36)
        ax.text(0, 1.03, textwrap.fill(MODELS[m]["what"], 46), transform=ax.transAxes, fontsize=7.5,
                color=MUTED, va="bottom")
    for ax in axes[1]:
        ax.set_xlabel("distance of the curb from the camera (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("curb height (cm)")
    axes[0, 0].legend(loc="lower right", markerscale=2, fontsize=8)
    fig.suptitle("What each baseline predicts (training slices): grey = real height, colour = prediction",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, path)


def plot_heights(data, metrics, path):
    lo = np.floor(min(d["y"].min() for d in data.values()))
    hi = np.ceil(max(d["y"].max() for d in data.values()))
    bins = np.arange(lo, hi + 1, 1.0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = {"train": BLUE, "val": ORANGE, "test": "#6a4ce2"}
    for split, d in data.items():
        ax.hist(d["y"], bins=bins, density=True, histtype="step", linewidth=2, color=colors.get(split, MUTED),
                label=f"{split} (n={len(d['y'])})")
    med = metrics["constants"]["weighted_median_cm"]
    ax.axvline(med, color="#555555", ls="--", lw=1.5)
    ax.text(med - 0.3, ax.get_ylim()[1] * 0.97, f"constant baseline\npredicts {med:.1f} cm", va="top", ha="right",
            fontsize=9, color="#555555", bbox=dict(fc="white", ec="none", alpha=0.9, pad=2))
    ax.set_xlabel("curb height (cm)")
    ax.set_ylabel("share of slices (density)")
    ax.set_title("How curb heights are spread (unweighted).\nThe constant baseline guesses the same value every time.",
                 loc="left", fontweight="bold", fontsize=11)
    ax.legend(loc="upper right")
    save(fig, path)


def plot_scoreboard(metrics, models, splits, path):
    val = metrics["metrics"]["val"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"width_ratios": [3, 2]})
    y = np.arange(len(models))[::-1]
    v = np.array([val[m]["weighted_mae_cm"] for m in models])
    ax.barh(y, v, height=0.55, color=BLUE, label="validation")
    marks = {"train": ("D", "#191919", "train"), "test": ("s", "#6a4ce2", "test")}
    for split in splits:
        if split in marks:
            mk, col, name = marks[split]
            ax.scatter([metrics["metrics"][split][m]["weighted_mae_cm"] for m in models], y, marker=mk,
                       s=55, facecolor="white", edgecolor=col, linewidths=1.6, zorder=3, label=name)
    top = max(max(v), *(metrics["metrics"][s][m]["weighted_mae_cm"] for s in splits for m in models))
    for yi, vi in zip(y, v):
        ax.text(top * 1.1, yi, f"{vi:.3f}", va="center", ha="left", fontsize=9.5, color=TEXT, fontweight="bold")
    ref = val["constant_weighted_median"]["weighted_mae_cm"]
    ax.axvline(ref, color="#555555", ls="--", lw=1.2)
    ax.set_yticks(y, [MODELS[m]["label"] for m in models])
    ax.set_xlim(0, top * 1.25)
    ax.set_xlabel("average error in cm (weighted MAE). Lower is better.")
    ax.set_title("Average error (validation value at right)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3, fontsize=8)
    for key, fill, name in (("weighted_within_2cm", True, "within 2 cm"), ("weighted_within_3cm", False, "within 3 cm")):
        ax2.scatter([val[m][key] for m in models], y, s=60, marker="o", edgecolor=BLUE, linewidths=1.8,
                    facecolor=BLUE if fill else "white", label=name, zorder=3)
    ax2.set_xlim(0.3, 0.9)
    ax2.set_xlabel("share of predictions that are close. Higher is better.")
    ax2.set_title("How often is it close? (validation)", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, fontsize=8)
    fig.suptitle("Scoreboard on validation (bars) with training scores (diamonds). Dashed line = constant baseline.",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, path)


def plot_by_depth(metrics, models, path):
    labels = metrics["depth_bin_labels"]
    show = [m for m in ("constant_weighted_median", "median_by_depth", "median_by_side_depth", "metadata_ridge")
            if m in models]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, split in zip(axes, ("train", "val")):
        bd = metrics["breakdowns"][split]
        ns = [bd[show[0]].get(f"depth={lab}", {}).get("n", 0) for lab in labels]
        x = np.arange(len(labels))
        for m in show:
            ys = [bd[m].get(f"depth={lab}", {}).get("weighted_mae_cm", np.nan) for lab in labels]
            st = MODELS[m]
            ax.plot(x, ys, color=st["color"], ls=st["ls"], lw=2, label=st["label"])
            for xi, yi, n in zip(x, ys, ns):
                ax.scatter(xi, yi, s=45, marker=st["marker"], zorder=3, linewidths=1.5, edgecolor=st["color"],
                           facecolor=st["color"] if n >= 20 else "white")
        ax.set_xticks(x, [f"{lab} m\nn={n}" for lab, n in zip(labels, ns)])
        ax.set_xlabel("distance of the curb from the camera")
        ax.set_title(f"{split}", loc="left", fontweight="bold")
    axes[0].set_ylabel("average error in cm (weighted MAE)")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=len(show), fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Error by distance. Hollow markers: fewer than 20 slices, do not trust those points.",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, path)


def plot_pred_vs_ref(data, models, path):
    d = data["val"]
    show = [m for m in ("constant_weighted_median", "metadata_ridge") if m in models]
    lo = min(d["y"].min(), *(d[m].min() for m in show)) - 1
    hi = max(d["y"].max(), *(d[m].max() for m in show)) + 1
    fig, axes = plt.subplots(1, len(show), figsize=(5.8 * len(show), 5.4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, show):
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.2, ls="--")
        ax.scatter(d["y"], d[m], s=16, c=MODELS[m]["color"], alpha=0.55, linewidths=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(MODELS[m]["label"], loc="left", fontweight="bold")
        ax.set_xlabel("real height (cm)")
        ax.text(0.03, 0.97, f"prediction spread (std): {d[m].std():.2f} cm\nreal height spread (std): "
                f"{d['y'].std():.2f} cm", transform=ax.transAxes, va="top", fontsize=9)
    axes[0].set_ylabel("predicted height (cm)")
    fig.suptitle("Validation: predicted vs real height. Dashed line = perfect.",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, path)


def plot_within(data, models, path):
    d = data["val"]
    grid = np.linspace(0, 8, 400)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for m in models:
        st = MODELS[m]
        ax.plot(grid, weighted_ecdf(np.abs(d[m] - d["y"]), d["w"], grid), color=st["color"], ls=st["ls"],
                lw=2.2, label=st["label"])
    for cm in (2, 3):
        ax.axvline(cm, color=MUTED, lw=1, ls=":")
        ax.text(cm + 0.05, 0.02, f"{cm} cm", color=MUTED, fontsize=9)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("error (cm)")
    ax.set_ylabel("share of validation predictions with error up to this size")
    ax.set_title("A higher curve is better: more predictions are close to the truth",
                 loc="left", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, path)


# ------------------------------------------------------------------ readme
def write_readme(metrics, models, splits, path):
    val, tr = metrics["metrics"]["val"], metrics["metrics"]["train"]
    ref = val["constant_weighted_median"]["weighted_mae_cm"]
    c = metrics["constants"]
    lines = [
        "# Baseline results: what they are and what they say", "",
        f"Split: `{metrics['split']}`. Everything is fitted on the training photos only and scored on the "
        "validation photos. Errors are in cm. \"Weighted\" uses the repeated-view weights "
        "(`dedup_weight`) so a curb spot seen in many photos does not count many times.", "",
        "## The baselines (none of them looks at the image)", "",
    ]
    for m in models:
        lines.append(f"- **{MODELS[m]['label']}**: {MODELS[m]['what']}")
    lines += ["",
              f"The constant baseline predicts **{c['weighted_median_cm']:.2f} cm** for every curb. "
              "A model only counts as using the image if it beats the best baseline above, not just the constant.", "",
              "## Validation scores", "",
              "| model | weighted MAE | vs constant | unweighted MAE | within 2 cm | within 3 cm | train weighted MAE |",
              "|---|---|---|---|---|---|---|"]
    for m in models:
        s = val[m]
        lines.append(f"| {MODELS[m]['label']} | {s['weighted_mae_cm']:.3f} | "
                     f"{100 * (s['weighted_mae_cm'] - ref) / ref:+.1f}% | {s['mae_cm']:.3f} | "
                     f"{s['weighted_within_2cm']:.3f} | {s['weighted_within_3cm']:.3f} | "
                     f"{tr[m]['weighted_mae_cm']:.3f} |")
    lines += ["", "Median height of training slices by distance bin (cm): " +
              ", ".join(f"{k} m: {v:.1f}" for k, v in c["median_by_depth_cm"].items()), "",
              "## The plots", "",
              "1. `01_baselines_explained.png`: one panel per baseline. Grey dots are real training heights, "
              "coloured dots are what that baseline predicts.",
              "2. `02_height_distribution.png`: how spread out curb heights are. This spread is why even a "
              "constant guess is only a few cm off.",
              "3. `03_scoreboard.png`: average error and how often predictions are close, for every baseline.",
              "4. `04_error_by_depth.png`: error by distance bin. Hollow markers have under 20 slices.",
              "5. `05_predicted_vs_real.png`: predicted against real height on validation. Predictions that "
              "cover a narrower range than the real heights are being pulled toward the average.",
              "6. `06_within_x_cm.png`: for each size of error, the share of predictions at least that close.", ""]
    path.write_text("\n".join(lines))
    print("wrote", path)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path, help="output folder of train_baseline.py")
    ap.add_argument("--include-test", action="store_true",
                    help="also show test rows (only if train_baseline.py was run with --evaluate-test)")
    args = ap.parse_args()

    for name in ("metrics.json", "predictions_all_models.csv"):
        if not (args.run_dir / name).is_file():
            ap.error(f"{args.run_dir / name} not found. Run train_baseline.py first, or check the folder.")

    metrics, data, models = load(args.run_dir)
    for hidden in [s for s in data if s not in ("train", "val") and not args.include_test]:
        del data[hidden]
    splits = [s for s in ("train", "val", "test") if s in data]
    out = args.run_dir / "plots"
    out.mkdir(exist_ok=True)

    plot_explained(data, models, metrics, out / "01_baselines_explained.png")
    plot_heights(data, metrics, out / "02_height_distribution.png")
    plot_scoreboard(metrics, models, splits, out / "03_scoreboard.png")
    plot_by_depth(metrics, models, out / "04_error_by_depth.png")
    plot_pred_vs_ref(data, models, out / "05_predicted_vs_real.png")
    plot_within(data, models, out / "06_within_x_cm.png")
    write_readme(metrics, models, splits, out / "README.md")


if __name__ == "__main__":
    main()