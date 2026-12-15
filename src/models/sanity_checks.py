"""
Sanity checks for the image models chosen by compare_models.py. Run it after compare_models.py.

  python sanity_checks.py "$DATA" --split "$SPLIT" --compare-dir ../outputs/compare --device cpu --out ../outputs/sanity

It re-uses the same block-wise folds and the same configurations (by default the best configuration of each
model family in <compare-dir>/cv_results.csv) and asks three questions. It never reads the test split.

  1. Shuffled labels.  The heights are randomly reassigned among slices, which destroys any real link between
     an image and its height. A sound pipeline then cannot beat the constant predictor. If it does, some
     information leaks between folds or into the labels.
  2. Noise instead of the image.  The image features are replaced by random numbers (the metadata, if the
     configuration uses it, is kept). The score should fall back to the metadata ridge (or to the constant
     for an image-only configuration). Whatever the real image adds is the gap between this and the real run.
  3. Anchor error.  The curb anchor (u, v) given to the model at evaluation time is moved by a fixed number of
     pixels in a random direction, as if the curb had been located slightly wrong. The model is still trained on
     the exact anchors and keeps its alpha. The curve shows how fast the score degrades.

Files written to --out: sanity_checks.md (the numbers and a plain verdict), sanity_checks.csv, sanity_checks.png.
Features of the shifted crops are cached in --cache like the others.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import models.compare_models as C

H = C.H
TOL = 0.05                 # cm: how close to the reference counts as "no better than"
IMG_W, IMG_H = 1408, 376   # KITTI-360 perspective image size


def parse_config(text):
    family, crop, features = text.split(":", 2)
    return dict(family=family, crop_px=int(crop), features=features)


def pick_configs(compare_dir, models):
    path = compare_dir / "cv_results.csv"
    rows = list(csv.DictReader(open(path)))
    out = []
    for fam in models:
        cand = [r for r in rows if r["family"] == fam]
        if not cand:
            continue
        b = min(cand, key=lambda r: float(r["cv_wmae"]))
        out.append(dict(family=fam, crop_px=int(b["crop_px"]), features=b["features"], alpha=float(b["alpha"]),
                        cv_wmae=float(b["cv_wmae"])))
    return out


def label_of(cfg):
    return f"{C.FAMILY_LABEL[cfg['family']]}, {cfg['crop_px']} px, {C.pretty_features(cfg['features'])}"


def split_features(features):
    if features == "image":
        return "plain", None
    mode, meta = features.split(":")
    return mode, meta


def with_labels(t, y):
    t2 = SimpleNamespace(**vars(t))
    t2.y = y
    return t2


def run_cv(t_tr, t_te, A_tr, A_te, y, w, mode, meta, folds, alphas, fixed_alpha=None, fixed_meta_alpha=None):
    """Out-of-fold predictions. t_tr/A_tr are used for training rows, t_te/A_te for held-out rows (they differ
    only when the held-out rows are altered). Returns (prediction, alpha, metadata alpha)."""
    N = len(y)
    meta_alpha = fixed_meta_alpha
    Mtr = Mte = None
    if mode == "residual":
        Mtr = C.meta_matrix(t_tr, C.META_SETS[meta])
        Mte = C.meta_matrix(t_te, C.META_SETS[meta])
        if meta_alpha is None:
            P = np.full((N, len(C.META_ALPHAS)), np.nan)
            for tr, te in folds:
                P[te] = C.RidgePath(Mtr[tr], y[tr], w[tr]).predict(Mte[te], C.META_ALPHAS)
            meta_alpha = float(C.META_ALPHAS[C.pick_alpha(P, y, w, C.META_ALPHAS)[0]])
    P = np.full((N, len(alphas)), np.nan)
    for tr, te in folds:
        if mode == "residual":
            fm = C.RidgePath(Mtr[tr], y[tr], w[tr])
            m_tr = fm.predict(Mtr[tr], [meta_alpha])[:, 0]
            m_te = fm.predict(Mte[te], [meta_alpha])[:, 0]
            P[te] = C.RidgePath(A_tr[tr], y[tr] - m_tr, w[tr]).predict(A_te[te], alphas) + m_te[:, None]
        else:
            P[te] = C.RidgePath(A_tr[tr], y[tr], w[tr]).predict(A_te[te], alphas)
    ia = C.pick_alpha(P, y, w, alphas)[0] if fixed_alpha is None else int(np.argmin(np.abs(alphas - fixed_alpha)))
    return P[:, ia], float(alphas[ia]), meta_alpha


def constant_and_metadata(dev, y, folds):
    """Cross-validated weighted MAE of the constant median and of the metadata ridge for labels y."""
    t = with_labels(dev, y)
    pc = np.full(dev.n, np.nan)
    for tr, te in folds:
        pc[te] = C.baseline_fit_predict("constant_median", t, tr, t, te)
    M = C.meta_matrix(dev, C.META_SETS[C.MAIN_META])
    pm, _, _ = run_cv(dev, dev, M, M, y, dev.w, "plain", None, folds, np.array(C.META_ALPHAS))
    return C.wmae(pc - y, dev.w), C.wmae(pm - y, dev.w)


def jitter_rows(rows, px, seed):
    rng = np.random.default_rng(seed)
    out = []
    for r in rows:
        ang = rng.uniform(0, 2 * np.pi)
        r2 = dict(r)
        r2["u"] = float(np.clip(float(r["u"]) + px * np.cos(ang), 0, IMG_W - 1))
        r2["v"] = float(np.clip(float(r["v"]) + px * np.sin(ang), 0, IMG_H - 1))
        out.append(r2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", type=Path, default=C.HERE.parent / "KITTI-360")
    ap.add_argument("--compare-dir", type=Path, default=C.HERE.parent / "outputs" / "compare")
    ap.add_argument("--configs", nargs="*", help="family:crop:features, e.g. resnet:32:residual:depth+side+uv "
                                                 "(default: the best configuration of each family in cv_results.csv)")
    ap.add_argument("--models", nargs="+", choices=["hog", "resnet"], default=["hog", "resnet"])
    ap.add_argument("--shuffles", type=int, default=5)
    ap.add_argument("--jitter-px", type=float, nargs="*", default=[4, 8, 16, 32])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cv-gap-m", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alphas", type=float, nargs="+", default=C.ALPHAS_DEFAULT)
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cache", type=Path, default=C.HERE.parent / "outputs" / "feature_cache")
    ap.add_argument("--out", type=Path, default=C.HERE.parent / "outputs" / "sanity")
    args = ap.parse_args()
    alphas = np.array(sorted(args.alphas), float)
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = args.dataset / "manifest.csv"
    splits = args.dataset / "splits" / args.split / "splits.csv"
    data = H.load_dataset(manifest, splits)
    tag = f"{C.sha(manifest)[:10]}_{C.sha(splits)[:10]}"
    dev_rows = data["train"] + data["val"]
    dev = C.build_table(dev_rows)
    folds, _ = C.make_folds(dev, args.folds, args.seed, args.cv_gap_m)
    print(f"Development pool: {dev.n} slices; folds (kept/held out): " +
          ", ".join(f"{len(a)}/{len(b)}" for a, b in folds), flush=True)

    if args.configs:
        cfgs = [parse_config(c) for c in args.configs]
        for c in cfgs:
            c["alpha"] = None
    else:
        cfgs = pick_configs(args.compare_dir, args.models)
    if not cfgs:
        ap.error("no configurations found; run compare_models.py first or pass --configs")
    for c in cfgs:
        print("config:", label_of(c), flush=True)

    fargs = SimpleNamespace(cache=args.cache, device=args.device, batch_size=args.batch_size)
    rng = np.random.default_rng(args.seed)
    rows_out = []

    # reference scores with the true labels
    const_true, meta_true = constant_and_metadata(dev, dev.y, folds)
    print(f"reference (true labels): constant {const_true:.3f}, metadata ridge {meta_true:.3f}", flush=True)

    # ---- 1. shuffled labels (constant and metadata first)
    shuf_ref = [constant_and_metadata(dev, rng.permutation(dev.y), folds) for _ in range(args.shuffles)]
    shuf_const = float(np.mean([a for a, _ in shuf_ref]))
    shuf_meta = float(np.mean([b for _, b in shuf_ref]))

    results = {}
    for cfg in cfgs:
        fam, crop = cfg["family"], cfg["crop_px"]
        mode, meta = split_features(cfg["features"])
        Xi = C.get_features(fam, crop, "dev", dev, args.root, fargs, tag)
        A = C.image_block(Xi, dev, mode if mode != "plain" else "plain", meta)
        res = dict(label=label_of(cfg))

        # real run, alpha fixed to the one compare_models chose (or selected here when --configs was used)
        p0, a0, ma0 = run_cv(dev, dev, A, A, dev.y, dev.w, mode, meta, folds, alphas, cfg.get("alpha"))
        res["real"] = C.wmae(p0 - dev.y, dev.w)
        res["alpha"], res["meta_alpha"] = a0, ma0

        # shuffled labels
        sh = []
        for k in range(args.shuffles):
            ys = rng.permutation(dev.y)
            p, _, _ = run_cv(dev, dev, A, A, ys, dev.w, mode, meta, folds, alphas)
            sh.append(C.wmae(p - ys, dev.w))
        res["shuffled"], res["shuffled_sd"] = float(np.mean(sh)), float(np.std(sh))

        # noise instead of the image
        Xn = rng.normal(size=Xi.shape)
        An = C.image_block(Xn, dev, mode if mode != "plain" else "plain", meta)
        pn, _, _ = run_cv(dev, dev, An, An, dev.y, dev.w, mode, meta, folds, alphas)
        res["noise"] = C.wmae(pn - dev.y, dev.w)

        # anchor error at evaluation time
        res["jitter"] = {0.0: res["real"]}
        for px in args.jitter_px:
            jr = jitter_rows(dev_rows, px, args.seed + int(px))
            tj = C.build_table(jr)
            Xj = C.get_features(fam, crop, f"devjit{px:g}s{args.seed}", tj, args.root, fargs, tag)
            Aj = C.image_block(Xj, tj, mode if mode != "plain" else "plain", meta)
            pj, _, _ = run_cv(dev, tj, A, Aj, dev.y, dev.w, mode, meta, folds, alphas, a0, ma0)
            res["jitter"][float(px)] = C.wmae(pj - dev.y, dev.w)
        results[cfg["family"] + ":" + cfg["features"]] = res
        print(f"  done: {res['label']}", flush=True)

    # ---- report
    md = ["# Sanity checks", "",
          f"Block-wise cross-validation on train+val ({dev.n} slices, {args.folds} folds). Weighted MAE in cm. "
          f"Reference scores with the true labels: constant median {const_true:.3f}, metadata ridge {meta_true:.3f}.", ""]
    md += ["## 1. Shuffled labels (should be no better than the constant)", "",
           f"Reference with shuffled labels, mean of {args.shuffles} shuffles: constant {shuf_const:.3f}, "
           f"metadata ridge {shuf_meta:.3f}.", "",
           "| model | true labels | shuffled labels (mean +- sd) | verdict |", "|---|---|---|---|"]
    for r in results.values():
        ok = r["shuffled"] >= shuf_const - TOL
        md.append(f"| {r['label']} | {r['real']:.3f} | {r['shuffled']:.3f} +- {r['shuffled_sd']:.3f} | "
                  f"{'OK: not better than the constant' if ok else 'PROBLEM: beats the constant on shuffled labels'} |")
    md += ["", "## 2. Random numbers instead of the image", "",
           "| model | real image | random features | what it falls back to | verdict |", "|---|---|---|---|---|"]
    for key, r in results.items():
        cfg_mode = key.split(":", 1)[1]
        ref_val, ref_name = (const_true, "constant") if cfg_mode == "image" else (meta_true, "metadata ridge")
        ok = r["noise"] >= ref_val - TOL
        gain = r["noise"] - r["real"]
        md.append(f"| {r['label']} | {r['real']:.3f} | {r['noise']:.3f} | {ref_name} ({ref_val:.3f}) | "
                  f"{'OK' if ok else 'PROBLEM'}; the real image is {gain:+.3f} better than noise |")
    md += ["", "## 3. Anchor error at evaluation time", "",
           "The curb anchor is moved by the given number of pixels in a random direction. The model is trained on exact "
           "anchors.", "", "| model | " + " | ".join(f"{px:g} px" for px in [0.0] + [float(x) for x in args.jitter_px]) + " |",
           "|---|" + "---|" * (len(args.jitter_px) + 1)]
    for r in results.values():
        md.append(f"| {r['label']} | " + " | ".join(f"{r['jitter'][px]:.3f}" for px in sorted(r["jitter"])) + " |")
    md += ["", f"For scale: constant {const_true:.3f}, metadata ridge {meta_true:.3f}. A 32 px crop moved by 16 px is "
               "half off the curb; if the score is still well below the metadata ridge there, the model is not "
               "relying on a precise anchor. If it reaches the metadata ridge or worse, anchor error matters.", ""]
    (args.out / "sanity_checks.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md), flush=True)

    for r in results.values():
        rows_out.append(dict(model=r["label"], real=r["real"], shuffled=r["shuffled"], shuffled_sd=r["shuffled_sd"],
                             noise_features=r["noise"], **{f"jitter_{px:g}px": v for px, v in sorted(r["jitter"].items())}))
    C.write_csv(args.out / "sanity_checks.csv", rows_out)
    (args.out / "settings.json").write_text(json.dumps(dict(
        configs=cfgs, shuffles=args.shuffles, jitter_px=args.jitter_px, folds=args.folds, cv_gap_m=args.cv_gap_m,
        seed=args.seed, reference=dict(constant=const_true, metadata_ridge=meta_true,
                                       shuffled_constant=shuf_const, shuffled_metadata=shuf_meta)), indent=2) + "\n")

    # ---- plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    labels = [r["label"] for r in results.values()]
    ypos = np.arange(len(labels))
    colors = [C.FAMILY_COLOR[k.split(":")[0]] for k in results]
    for i, (r, col) in enumerate(zip(results.values(), colors)):
        ax.plot(r["real"], i + 0.12, "o", color=col, ms=8)
        ax.plot(r["noise"], i, "s", color=col, mfc="white", mew=1.8, ms=8)
        ax.errorbar(r["shuffled"], i - 0.12, xerr=r["shuffled_sd"], fmt="^", color=col, mfc="white", mew=1.8, ms=8,
                    capsize=3)
    ax.axvline(const_true, color=C.C_GREY, ls="--", lw=1.3)
    ax.text(const_true, len(labels) - 0.35, " constant", fontsize=8.5, color="#555555", ha="left")
    ax.axvline(meta_true, color=C.C_META, lw=1.6)
    ax.text(meta_true, len(labels) - 0.35, "metadata ridge ", fontsize=8.5, color=C.C_META, ha="right")
    ax.set_yticks(ypos)
    ax.set_yticklabels([l.replace(", ", "\n", 1) for l in labels], fontsize=8.5)
    ax.set_ylim(len(labels) - 0.2, -0.7)
    ax.set_xlabel("cross-validated weighted MAE (cm)")
    ax.set_title("Real  |  random features  |  shuffled labels", loc="left", fontsize=10.5)
    ax.plot([], [], "o", color="#444444", label="real image, true labels")
    ax.plot([], [], "s", color="#444444", mfc="white", label="random numbers instead of image")
    ax.plot([], [], "^", color="#444444", mfc="white", label="shuffled labels")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    C.style(ax)
    ax = axes[1]
    for r, col in zip(results.values(), colors):
        xs = sorted(r["jitter"])
        ax.plot(xs, [r["jitter"][x] for x in xs], "-o", color=col, lw=1.8, label=r["label"])
    ax.axhline(const_true, color=C.C_GREY, ls="--", lw=1.3)
    ax.text(1.0, const_true, " constant", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color="#555555")
    ax.axhline(meta_true, color=C.C_META, lw=1.6)
    ax.text(1.0, meta_true, " metadata ridge", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
            color="#555555")
    ax.set_xlabel("anchor moved by (pixels) at evaluation time")
    ax.set_ylabel("cross-validated weighted MAE (cm)")
    ax.set_title("How much anchor error the models tolerate", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    C.style(ax)
    fig.tight_layout()
    fig.savefig(args.out / "sanity_checks.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote results to {args.out}", flush=True)


if __name__ == "__main__":
    main()