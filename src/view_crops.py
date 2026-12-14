"""
Look at the crops the models are given, at several crop sizes side by side.

  python view_crops.py "$DATA" --split "$SPLIT" --which val --crop-px 32 64 128 --n 10

Each row is one slice. The left panel is the photo around the curb anchor (u, v) with a box for every crop
size (white dot = anchor). The other panels are the crops cut with the SAME code as train_hog.py and
train_resnet.py: a window centred on (u, v), edge pixels repeated at the image border, mirrored if the curb is on
the left. Crops are shown at their real pixel size (no smoothing), so a small crop looks blocky, which is
what the model gets before it is resized.

Which slices:
  --pick spread   evenly across the height range, short to tall (default)
  --pick random | tall | short | near | far
  --pick worst | best   by error; needs --predictions
  --ids run_id:sample_id ...   specific slices
Add --crop-m 1.0 to include a metric crop (1.0 m wide at the curb's depth, as in `train_hog.py --crop-m`).
Only train and val slices can be shown.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from dataset.loading import key, load_dataset
from dataset.crops import image_path

BOX_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def window(u, v, side, W, H):
    """Same indexing as the training scripts: top-left from rounding, border pixels repeated."""
    x0, y0 = round(u - side / 2), round(v - side / 2)
    xx = np.clip(np.arange(x0, x0 + side), 0, W - 1)
    yy = np.clip(np.arange(y0, y0 + side), 0, H - 1)
    return x0, y0, xx, yy


def grab(image, u, v, side):
    H, W = image.shape[:2]
    x0, y0, xx, yy = window(u, v, side, W, H)
    return image[np.ix_(yy, xx)], x0, y0


def pick_rows(rows, how, n, seed, preds):
    if how in ("worst", "best") and not preds:
        raise SystemExit("--pick worst/best needs --predictions FILE")
    rng = np.random.default_rng(seed)
    if how == "random":
        idx = rng.choice(len(rows), min(n, len(rows)), replace=False)
    elif how == "spread":
        order = np.argsort([float(r["height_cm"]) for r in rows])
        idx = order[np.linspace(0, len(rows) - 1, min(n, len(rows))).round().astype(int)]
    else:
        keyfn = {
            "tall": lambda r: -float(r["height_cm"]),
            "short": lambda r: float(r["height_cm"]),
            "near": lambda r: float(r["camera_depth_m"]),
            "far": lambda r: -float(r["camera_depth_m"]),
            "worst": lambda r: -abs(preds[key(r)] - float(r["height_cm"])),
            "best": lambda r: abs(preds[key(r)] - float(r["height_cm"])),
        }[how]
        idx = np.argsort([keyfn(r) for r in rows], kind="stable")[:n]
    return [rows[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--which", choices=["train", "val"], default="val")
    ap.add_argument("--crop-px", type=int, nargs="*", default=[32, 64, 128])
    ap.add_argument("--crop-m", type=float, nargs="*", default=[],
                    help="metric crop widths in metres (size = crop_m * focal_px / camera_depth_m)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--pick", default="spread",
                    choices=["spread", "random", "tall", "short", "near", "far", "worst", "best"])
    ap.add_argument("--ids", nargs="*", help="run_id:sample_id of the slices to show")
    ap.add_argument("--predictions", type=Path,
                    help="a predictions.csv with run_id, sample_id, prediction_cm (shows the prediction)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "KITTI-360")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if not args.crop_px and not args.crop_m:
        ap.error("give at least one --crop-px or --crop-m")

    data = load_dataset(args.dataset / "manifest.csv", args.dataset / "splits" / args.split / "splits.csv")
    rows = data[args.which]
    if not rows:
        ap.error(f"no {args.which} slices in this split")

    preds = None
    if args.predictions:
        with args.predictions.open(newline="") as f:
            preds = {(r["run_id"], r["sample_id"]): float(r["prediction_cm"]) for r in csv.DictReader(f)}
        rows_p = [r for r in rows if key(r) in preds]
        if not rows_p:
            ap.error("no overlap between --predictions and the chosen split (check --which)")
        rows = rows_p

    if args.ids:
        wanted = [tuple(i.split(":", 1)) for i in args.ids]
        by_key = {key(r): r for r in rows}
        missing = [w for w in wanted if w not in by_key]
        if missing:
            ap.error(f"not in the {args.which} split: {missing}")
        chosen = [by_key[w] for w in wanted]
    else:
        chosen = pick_rows(rows, args.pick, args.n, args.seed, preds)

    specs = [("px", s) for s in args.crop_px] + [("m", m) for m in args.crop_m]
    k = len(specs)
    fig = plt.figure(figsize=(3.4 + 2.2 * k, 2.4 * len(chosen) + 0.9))
    gs = fig.add_gridspec(len(chosen), 1 + k, width_ratios=[1.35] + [1] * k, wspace=0.1, hspace=0.75)

    for r_i, row in enumerate(chosen):
        with Image.open(image_path(row, args.root)) as im:
            image = np.asarray(im.convert("RGB"))
        H, W = image.shape[:2]
        u, v = float(row["u"]), float(row["v"])
        depth, focal, h = float(row["camera_depth_m"]), float(row["focal_px"]), float(row["height_cm"])
        left = row["camera_side"] == "left"
        sides = [round(val) if kind == "px" else max(2, round(val * focal / depth)) for kind, val in specs]

        ctx_side = int(max(sides) * 2.2)
        ctx, cx0, cy0 = grab(image, u, v, ctx_side)
        ax0 = fig.add_subplot(gs[r_i, 0])
        ax0.imshow(ctx, interpolation="nearest")
        for (kind, val), side, color in zip(specs, sides, BOX_COLORS * 3):
            x0, y0, _, _ = window(u, v, side, W, H)
            ax0.add_patch(Rectangle((x0 - cx0 - 0.5, y0 - cy0 - 0.5), side, side, fill=False, ec=color, lw=1.8))
        ax0.plot([u - cx0], [v - cy0], "o", ms=5, mfc="white", mec="#191919", mew=1.2)
        ax0.set_xticks([])
        ax0.set_yticks([])
        pred = f"\npredicted {preds[key(row)]:.1f} cm (error {preds[key(row)] - h:+.1f})" if preds else ""
        curb_px = h / 100 * focal / depth
        ax0.set_title(f"{row['run_id']}:{row['sample_id']}  {row['camera_side']}\nheight {h:.1f} cm, depth {depth:.1f} m\n"
                      f"curb is about {curb_px:.0f} px tall{pred}", loc="left", fontsize=8.5)

        for c_i, ((kind, val), side, color) in enumerate(zip(specs, sides, BOX_COLORS * 3), start=1):
            crop, _, _ = grab(image, u, v, side)
            if left:
                crop = np.asarray(ImageOps.mirror(Image.fromarray(crop)))
            ax = fig.add_subplot(gs[r_i, c_i])
            ax.imshow(crop, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(color)
                sp.set_linewidth(2.2)
            what = f"{side}px" if kind == "px" else f"{val:g} m = {side}px"
            ax.set_title(f"{what}, about {side * depth / focal:.1f} m wide" if kind == "px" else what,
                         fontsize=8.5, color="#191919")

    mir = " Crops of left curbs are mirrored, as the models see them."
    fig.suptitle(f"{args.which} slices ({args.pick}). Boxes on the photo match the crop colours. White dot = anchor.{mir}",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=0.995)
    out = args.out or Path("../outputs/crops") / f"crops_{args.which}_{args.pick}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()