"""
Map of the train / val / test split, and every setting that produced the data and the models.

  python dataset_overview.py "$DATA" --split "$SPLIT"
  python dataset_overview.py "$DATA" --split "$SPLIT" --runs ../outputs/hog/crop_32 ../outputs/hog/crop_128

Writes ../outputs/overview/<split>/split_map.png and settings.md (change with --out). Reads only the manifest,
the split files and (optionally) the metrics.json of model runs. No images are needed.

split_map.png: every curb point, coloured by split, in world coordinates, with the block grid. Grey points are
the gap (photos dropped so that no curb is seen on both sides of a split boundary).
settings.md: how the slices were made (the commands recorded in manifest.meta.json), the split settings and
counts, the fixed model settings, and, for each run in --runs, the crop size, alpha and validation score.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"train": "#257de0", "val": "#f47230", "test": "#6a4ce2", "gap": "#c4c4c4"}
ORDER = ["gap", "train", "val", "test"]

# Fixed settings written in the scripts (train_hog.py / train_resnet.py / train_baseline.py). Not read from
# files, so check this block if you change those scripts.
MODEL_SETTINGS = """\
**HOG + Ridge** (`train_hog.py`)
- crop: square window centred on the anchor (u, v), `--crop-px` wide (default 128), border pixels repeated;
  left curbs mirrored; the crop is resized to 128 x 128 (bilinear) whatever its original size
- image converted to grayscale, values divided by 255
- HOG: 9 orientations, 16 x 16 pixel cells (8 x 8 cells), 1 x 1 cell blocks, L2-Hys normalisation, 576 features
- optional (off by default): `--use-depth` appends camera depth, `--crop-m` sizes the crop in metres
- regressor: StandardScaler + Ridge, both fitted on training data with weights = dedup_weight / mean(weight)
- alpha: chosen from `--alphas` by lowest weighted validation MAE; test only with `--evaluate-test`

**Frozen ResNet-18 + Ridge** (`train_resnet.py`)
- same crop as HOG (`--crop-px`, default 128), kept in RGB, resized to 224 x 224, ImageNet normalisation
- ImageNet-pretrained ResNet-18, classification layer removed, all weights frozen, eval mode
- final feature map pooled to 2 x 2 and flattened: 512 x 2 x 2 = 2048 features
- regressor and alpha selection as for HOG; default alphas 0.1 ... 30000; batch size 16

**Baselines** (`train_baseline.py`)
- fitted on training data only: weighted median / mean, medians by side, depth bin (<6, 6-8, 8-10, 10-12, >=12 m)
  and side x depth, and a Ridge on camera depth, side, u, v, focal length (alpha chosen on validation)

**Metrics (all scripts):** weighted MAE (primary), weighted RMSE, bias, share within 2 cm and 3 cm,
weights = dedup_weight; unweighted MAE is also stored as `mae_cm`.
"""


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def short(text, n=110):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--runs", type=Path, nargs="*", default=[],
                    help="model output folders (with metrics.json) to list in the settings table")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    split_dir = args.dataset / "splits" / args.split
    manifest = {(r["run_id"], r["sample_id"]): r for r in read_csv(args.dataset / "manifest.csv")}
    splits = read_csv(split_dir / "splits.csv")
    out = args.out or Path("../outputs/overview") / args.split
    out.mkdir(parents=True, exist_ok=True)

    def meta_of(path):
        return json.loads(path.read_text()) if path.is_file() else {}

    man_meta = meta_of(args.dataset / "manifest.meta.json")
    split_meta = meta_of(split_dir / "splits.meta.json")
    block_m = float(split_meta.get("block_m", 100.0))

    # ---- join split labels to curb positions
    pts = defaultdict(lambda: defaultdict(list))        # seq -> split -> [(x, y)]
    photos, blocks, slices = defaultdict(set), defaultdict(set), Counter()
    for s in splits:
        m = manifest[(s["run_id"], s["sample_id"])]
        pts[m["seq"]][s["split"]].append((float(m["x"]), float(m["y"])))
        photos[s["split"]].add((m["seq"], m["frame"]))
        blocks[s["split"]].add(s.get("photo_block_id", ""))
        slices[s["split"]] += 1

    # ---- map
    seqs = sorted(pts)
    heights = []
    for seq in seqs:
        a = np.array([p for sp in pts[seq].values() for p in sp])
        heights.append(float(np.clip(np.ptp(a[:, 1]) / max(np.ptp(a[:, 0]), 1) * 11, 2.5, 11)) + 1.6)
    fig, axes = plt.subplots(len(seqs), 1, figsize=(11, sum(heights)), squeeze=False,
                             gridspec_kw={"height_ratios": heights})
    for ax, seq in zip(axes[:, 0], seqs):
        allp = np.array([p for sp in pts[seq].values() for p in sp])
        for name in ORDER:
            if pts[seq].get(name):
                a = np.array(pts[seq][name])
                ax.scatter(a[:, 0], a[:, 1], s=7, c=COLORS[name], linewidths=0,
                           label=f"{name}: {len(a)} slices")
        x0, x1 = np.floor(allp[:, 0].min() / block_m) * block_m, np.ceil(allp[:, 0].max() / block_m) * block_m
        y0, y1 = np.floor(allp[:, 1].min() / block_m) * block_m, np.ceil(allp[:, 1].max() / block_m) * block_m
        for gx in np.arange(x0, x1 + 1, block_m):
            ax.axvline(gx, color="#191919", lw=0.4, alpha=0.35)
        for gy in np.arange(y0, y1 + 1, block_m):
            ax.axhline(gy, color="#191919", lw=0.4, alpha=0.35)
        ax.set_aspect("equal")
        ax.set_xlabel("world x (m)")
        ax.set_ylabel("world y (m)")
        ax.set_title(f"{seq}\ngrid = {block_m:g} m blocks; grey = gap (dropped)", loc="left", fontsize=10)
        ax.legend(loc="best", markerscale=2.5, fontsize=9, frameon=False)
    fig.suptitle(f"Where each split lives: {args.split}", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "split_map.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out / "split_map.png")

    # ---- settings.md
    L = [f"# Settings: dataset `{args.dataset.name}`, split `{args.split}`", ""]
    L += ["## How the slices were made", ""]
    if man_meta:
        git = (man_meta.get("git") or {})
        L += [f"- manifest created {man_meta.get('created_at')}, {man_meta.get('n_rows')} rows "
              f"(all tiers), sha256 `{str(man_meta.get('manifest_sha256'))[:16]}...`",
              f"- manifest code version: git `{str(git.get('commit', '?'))[:10]}`"
              f"{' (uncommitted changes)' if git.get('dirty') else ''}", ""]
        for run in man_meta.get("runs", []):
            L.append(f"- run `{run.get('run_id')}`: {run.get('n_rows')} slices")
            if "invocations" in run:
                for inv in run["invocations"]:
                    L.append(f"  - `{short(inv.get('command'), 200)}`")
            else:
                L.append(f"  - no run.json: {run.get('run_json', 'missing')}")
    else:
        L.append("- manifest.meta.json not found")

    L += ["", "## Split", ""]
    keys = ("tiers", "block_m", "gap_m", "fractions", "dup_radius_m", "seed", "test_drive", "created_at")
    L += [f"- {k}: {split_meta.get(k)}" for k in keys if k in split_meta]
    L += ["", "| split | slices | photos | blocks |", "|---|---|---|---|"]
    for name in ["train", "val", "test", "gap"]:
        L.append(f"| {name} | {slices[name]} | {len(photos[name])} | {len(blocks[name] - {''})} |")
    L += ["", "gap = photos dropped for being within `gap_m` of a photo in a higher-priority split.", ""]

    L += ["## Model and baseline settings (fixed in the scripts)", "", MODEL_SETTINGS]

    if args.runs:
        L += ["## Runs", "", "| run | crop_px | crop_m | use_depth | alpha | val weighted MAE | train weighted MAE |",
              "|---|---|---|---|---|---|---|"]
        for run in args.runs:
            mj = run / "metrics.json"
            if not mj.is_file():
                L.append(f"| {run} | metrics.json missing | | | | | |")
                continue
            r = json.loads(mj.read_text())

            def first(split):
                d = r.get("metrics", {}).get(split, {})
                return next(iter(d.values()), {}).get("weighted_mae_cm") if d else None

            fmt = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
            L.append(f"| {run.name} | {fmt(r.get('crop_px'))} | {fmt(r.get('crop_m'))} | {fmt(r.get('use_depth'))} "
                     f"| {fmt(r.get('alpha'))} | {fmt(first('val'))} | {fmt(first('train'))} |")
        L.append("")

    (out / "settings.md").write_text("\n".join(L) + "\n")
    print("wrote", out / "settings.md")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()