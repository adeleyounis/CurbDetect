"""
Compare image models (HOG, frozen ResNet-18) with the baselines, with uncertainty.

  python compare_models.py "$DATA" --split "$SPLIT" --crop-px 32 64 96 128 192 --models hog resnet \
      --device cpu --out ../outputs/compare

Add --evaluate-test ONLY when the choices are frozen. Without it no test image is read and no test number is made.

What it does
  1. Features are extracted once per (model, crop size, split) and cached in --cache (default ../outputs/feature_cache).
     The cache name includes hashes of the manifest and the split file, so a changed dataset makes a new file.
  2. The development pool is train + val. Models are scored by block-wise cross-validation on that pool: folds are
     whole 100 m map blocks, and training slices within --cv-gap-m (30 m) of a held-out fold are dropped, the same
     idea as the gap in the train/val/test split.
  3. For every model and crop size, these feature sets are tried:
       image                     the crop only
       concat:<meta>             crop features + metadata columns in one ridge
       residual:<meta>           a metadata ridge first, then an image ridge on what is left over
     with <meta> = depth | depth+side | depth+side+uv.
     Baselines use the same folds: constant median / mean, grouped medians, and metadata-only ridges.
  4. The ridge penalty (alpha) of each configuration is the one with the lowest pooled cross-validated weighted MAE.
     That score therefore uses the same folds that chose alpha, a small optimism that is the same for every model.
  5. Differences against the metadata ridge get 95% intervals from a cluster bootstrap (--cluster block|photo).
  6. With --evaluate-test, every configuration is refit on the whole development pool (--final-fit dev) or on train
     only (--final-fit train, the protocol of train_hog.py / train_baseline.py) and scored on test. Only the choices
     made by cross-validation are put in the tables.

Files written to --out:
  cv_results.csv       one row per configuration: cross-validated scores, alpha, in-sample score, holdout val score
  oof_predictions.csv  out-of-fold prediction of every development slice for the baselines and the chosen configs
  table_main.md/.csv/.tex    baselines vs best models: CV (and test) score, difference from the metadata ridge
  breakdown_cv.csv     scores by drive, depth bin and side (and breakdown_test.csv with --evaluate-test)
  01_crop_size.png  02_extra_info.png  03_by_depth.png  04_by_drive.png
  settings.json        every setting and hash used
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import models.hog as H
from dataset.loading import load_dataset

HERE = Path(__file__).resolve().parents[1]

ALPHAS_DEFAULT = [1, 10, 100, 300, 500, 1000, 2000, 3000, 10000, 30000]
META_ALPHAS = [0.01, 0.1, 1, 10, 100, 1000, 10000]
DEPTH_EDGES = [6.0, 8.0, 10.0, 12.0]
MIN_CELL_N = 10

META_SETS = {
    "depth": ["depth"],
    "depth+side": ["depth", "side"],
    "depth+side+uv": ["depth", "side", "u", "v"],
}
MAIN_META = "depth+side+uv"          # the metadata ridge used as the comparator everywhere
REF = "metadata_ridge"

# palette: blue / orange / green are series; greys are the no-input baselines
C_HOG, C_RES, C_META, C_GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
FAMILY_COLOR = {"hog": C_HOG, "resnet": C_RES}
FAMILY_LABEL = {"hog": "HOG + ridge", "resnet": "ResNet-18 + ridge"}


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log(*a):
    print(*a, flush=True)


def wmae(err, w):
    return float(np.average(np.abs(err), weights=w))


def weighted_median(y, w):
    o = np.argsort(y, kind="stable")
    cum = np.cumsum(w[o])
    return float(y[o][min(np.searchsorted(cum, 0.5 * cum[-1]), len(y) - 1)])


def depth_bin(d):
    return int(np.searchsorted(DEPTH_EDGES, d, side="right"))


def depth_bin_labels():
    e = DEPTH_EDGES
    return [f"<{e[0]:g} m"] + [f"{e[i]:g}-{e[i + 1]:g} m" for i in range(len(e) - 1)] + [f">={e[-1]:g} m"]


# ----------------------------------------------------------------------------------------------
# ridge in dual form, all alphas at once (same maths as StandardScaler + Ridge with sample weights)
# ----------------------------------------------------------------------------------------------
class RidgePath:
    """Weighted ridge with intercept on weight-standardised columns. Fit once, predict for many alphas.
    Gives the same predictions as StandardScaler + Ridge with sample_weight passed to both (as train_hog.py does)."""

    def __init__(self, X, y, w):
        X = np.asarray(X, float)
        w = np.asarray(w, float) / np.mean(w)
        # the scaler is weighted too, as in train_hog.py (standardscaler__sample_weight=weight)
        self.mu = np.average(X, axis=0, weights=w)
        sd = np.sqrt(np.average((X - self.mu) ** 2, axis=0, weights=w))
        self.sd = np.where(sd == 0, 1.0, sd)
        Xs = (X - self.mu) / self.sd
        self.xm = np.average(Xs, axis=0, weights=w)
        self.ym = float(np.average(y, weights=w))
        sw = np.sqrt(w)
        self.Z = sw[:, None] * (Xs - self.xm)
        t = sw * (np.asarray(y, float) - self.ym)
        s, U = np.linalg.eigh(self.Z @ self.Z.T)
        self.s = np.clip(s, 0.0, None)
        self.U = U
        self.Ut = U.T @ t

    def predict(self, Xnew, alphas):
        """Predictions of shape (len(Xnew), len(alphas))."""
        alphas = np.asarray(alphas, float)
        Xs = (np.asarray(Xnew, float) - self.mu) / self.sd - self.xm
        coef = self.Ut[:, None] / (self.s[:, None] + alphas[None, :])
        return (Xs @ self.Z.T) @ (self.U @ coef) + self.ym


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def build_table(rows):
    """Arrays describing rows (a list of manifest dicts)."""
    seqs = sorted({r["seq"] for r in rows})
    seq_idx = np.array([seqs.index(r["seq"]) for r in rows])
    t = SimpleNamespace(
        rows=rows,
        n=len(rows),
        ids=[f'{r["run_id"]}|{r["sample_id"]}' for r in rows],
        y=np.array([float(r["height_cm"]) for r in rows]),
        w=np.array([float(r["dedup_weight"]) for r in rows]),
        seq=np.array([r["seq"] for r in rows]),
        depth=np.array([float(r["camera_depth_m"]) for r in rows]),
        side=np.array([1.0 if r["camera_side"] == "left" else 0.0 for r in rows]),
        u=np.array([float(r["u"]) for r in rows]),
        v=np.array([float(r["v"]) for r in rows]),
        xy=np.array([(float(r["x"]), float(r["y"])) for r in rows]),
        cam=np.array([(float(r["cam_x"]), float(r["cam_y"])) for r in rows]),
        photo=np.array([f'{r["seq"]}:{r["frame"]}' for r in rows]),
    )
    cx = np.floor(t.cam[:, 0] / 100.0).astype(int)
    cy = np.floor(t.cam[:, 1] / 100.0).astype(int)
    t.block = np.array([f"{s}:{a}_{b}" for s, a, b in zip(t.seq, cx, cy)])
    t.seq_offset = seq_idx * 1e7                 # keeps different drives far apart in the distance test
    return t


def meta_matrix(t, cols):
    return np.stack([getattr(t, c) for c in cols], axis=1)


def make_folds(t, n_folds, seed, gap_m):
    """Block-wise folds. Training slices within gap_m of a held-out slice or camera are dropped."""
    blocks = sorted(set(t.block))
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)
    size = {b: int(np.sum(t.block == b)) for b in blocks}
    fold_of, load = {}, np.zeros(n_folds)
    for b in sorted(blocks, key=lambda b: -size[b]):
        k = int(np.argmin(load))
        fold_of[b] = k
        load[k] += size[b]
    which = np.array([fold_of[b] for b in t.block])
    pts = np.vstack([t.xy + np.c_[t.seq_offset, np.zeros(t.n)], t.cam + np.c_[t.seq_offset, np.zeros(t.n)]])
    owner = np.concatenate([np.arange(t.n), np.arange(t.n)])
    folds = []
    for k in range(n_folds):
        test = np.flatnonzero(which == k)
        if not len(test):
            continue
        tree = cKDTree(pts[np.isin(owner, test)])
        near = tree.query(pts, k=1)[0] < gap_m
        near_row = np.zeros(t.n, bool)
        near_row[owner[near]] = True
        train = np.flatnonzero((which != k) & ~near_row)
        folds.append((train, test))
    return folds, which


# ----------------------------------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------------------------------
def baseline_fit_predict(name, t, tr, tt, te):
    """Fit on rows tr of table t, predict rows te of table tt."""
    y, w = t.y[tr], t.w[tr]
    if name == "constant_median":
        return np.full(len(te), weighted_median(y, w))
    if name == "constant_mean":
        return np.full(len(te), float(np.average(y, weights=w)))
    overall = weighted_median(y, w)
    side_med = {}
    for s in (0.0, 1.0):
        m = t.side[tr] == s
        side_med[s] = weighted_median(y[m], w[m]) if m.any() else overall
    if name == "median_by_side":
        return np.array([side_med[s] for s in tt.side[te]])
    bins_tr = np.array([depth_bin(d) for d in t.depth[tr]])
    bins_te = np.array([depth_bin(d) for d in tt.depth[te]])
    if name == "median_by_depth":
        med = {b: weighted_median(y[bins_tr == b], w[bins_tr == b]) for b in set(bins_tr)}
        return np.array([med.get(b, overall) for b in bins_te])
    if name == "median_by_side_depth":
        cell = {}
        for s in (0.0, 1.0):
            for b in range(len(DEPTH_EDGES) + 1):
                m = (t.side[tr] == s) & (bins_tr == b)
                cell[(s, b)] = weighted_median(y[m], w[m]) if m.sum() >= MIN_CELL_N else side_med[s]
        return np.array([cell[(s, b)] for s, b in zip(tt.side[te], bins_te)])
    raise KeyError(name)


SIMPLE_BASELINES = ["constant_median", "constant_mean", "median_by_side", "median_by_depth", "median_by_side_depth"]
META_BASELINE_NAME = {"depth": "metadata_depth", "depth+side": "metadata_depth_side", MAIN_META: REF}


def pick_alpha(pred_matrix, y, w, alphas):
    """pred_matrix (N, A) -> (index, per-alpha weighted MAE)."""
    errs = np.array([wmae(pred_matrix[:, a] - y, w) for a in range(len(alphas))])
    return int(np.argmin(errs)), errs


# ----------------------------------------------------------------------------------------------
# feature cache and extraction
# ----------------------------------------------------------------------------------------------
_RESNET = {}


def extract_features(family, crop, t, root, args):
    ns = SimpleNamespace(root=root, crop_px=crop, crop_m=None, use_depth=False, batch_size=args.batch_size)
    if family == "hog":
        out = []
        for i, r in enumerate(t.rows):
            out.append(H.features(r, ns))
            if i % 200 == 0 or i == t.n - 1:
                print(f"\r    {i + 1}/{t.n}", end="", flush=True)
        print()
        return np.stack(out)
    if "mod" not in _RESNET:
        import models.resnet as R
        dev = R.choose_device(args.device)
        log("    ResNet device:", dev)
        _RESNET["mod"], _RESNET["dev"] = R, dev
        _RESNET["bb"], _RESNET["pre"] = R.build_backbone(dev)
    R = _RESNET["mod"]
    X, _, _ = R.extract(t.rows, ns, _RESNET["bb"], _RESNET["pre"], _RESNET["dev"])
    return X


def get_features(family, crop, split_name, t, root, args, tag):
    path = args.cache / f"{family}_{crop}_{split_name}_{tag}.npz"
    if path.is_file():
        z = np.load(path, allow_pickle=False)
        if list(z["ids"]) == t.ids:
            return z["X"]
        log(f"    cache {path.name} does not match these rows; extracting again")
    log(f"  extracting {family} crop={crop} for {split_name} ({t.n} slices)")
    t0 = time.time()
    X = extract_features(family, crop, t, root, args)
    args.cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X, ids=np.array(t.ids))
    log(f"    done in {time.time() - t0:.0f} s, cached as {path.name}")
    return X


# ----------------------------------------------------------------------------------------------
# bootstrap
# ----------------------------------------------------------------------------------------------
def cluster_bootstrap(abs_err, w, clusters, ref, B, seed):
    """abs_err: {name: |error| array}. Returns {name: dict(mae, lo, hi, d, d_lo, d_hi)} (d = name - ref)."""
    names = list(abs_err)
    uniq, inv = np.unique(clusters, return_inverse=True)
    C = len(uniq)
    num = np.zeros((C, len(names)))
    den = np.zeros(C)
    for j, n in enumerate(names):
        np.add.at(num[:, j], inv, w * abs_err[n])
    np.add.at(den, inv, w)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, C, size=(B, C))
    bn = num[idx].sum(1)                        # (B, M)
    bd = den[idx].sum(1)[:, None]
    boot = bn / bd
    full = num.sum(0) / den.sum()
    out = {}
    r = names.index(ref) if ref in names else None
    for j, n in enumerate(names):
        lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
        rec = dict(mae=float(full[j]), lo=float(lo), hi=float(hi), clusters=C)
        if r is not None:
            d = boot[:, j] - boot[:, r]
            rec.update(d=float(full[j] - full[r]), d_lo=float(np.percentile(d, 2.5)), d_hi=float(np.percentile(d, 97.5)))
        out[n] = rec
    return out


def fmt_ci(v, lo, hi, plus=False):
    s = f"{v:+.3f}" if plus else f"{v:.3f}"
    return f"{s} [{lo:+.2f}, {hi:+.2f}]" if plus else f"{s} [{lo:.2f}, {hi:.2f}]"


# ----------------------------------------------------------------------------------------------
# configuration list
# ----------------------------------------------------------------------------------------------
def feature_sets(chosen):
    sets = [("image", None, None)]
    for m in ("depth", "depth+side", MAIN_META):
        if "concat" in chosen:
            sets.append((f"concat:{m}", "concat", m))
    for m in ("depth", "depth+side", MAIN_META):
        if "residual" in chosen:
            sets.append((f"residual:{m}", "residual", m))
    return sets


def pretty_features(fs):
    if fs == "image":
        return "image only"
    mode, meta = fs.split(":")
    return f"image + {meta} ({mode})"


def config_name(family, crop, fs):
    return f"{family}_{crop}_{fs}"


def image_block(Xi, t, mode, meta):
    """Design matrix of an image configuration (residual mode uses the image only)."""
    if mode == "concat":
        return np.hstack([Xi, meta_matrix(t, META_SETS[meta])])
    return Xi


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", type=Path, default=HERE.parent / "KITTI-360")
    ap.add_argument("--models", nargs="+", choices=["hog", "resnet"], default=["hog", "resnet"])
    ap.add_argument("--crop-px", type=int, nargs="+", default=[32, 64, 96, 128, 192])
    ap.add_argument("--extra", nargs="*", choices=["concat", "residual"], default=["concat", "residual"],
                    help="ways of adding metadata to the image features (use --extra with nothing for image only)")
    ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS_DEFAULT)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cv-gap-m", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--cluster", choices=["block", "photo"], default="block",
                    help="what the bootstrap resamples (block is the more honest, photo the narrower)")
    ap.add_argument("--evaluate-test", action="store_true")
    ap.add_argument("--final-fit", choices=["dev", "train"], default="dev",
                    help="refit on train+val (dev) or on train only before scoring test")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cache", type=Path, default=HERE.parent / "outputs" / "feature_cache")
    ap.add_argument("--out", type=Path, default=HERE.parent / "outputs" / "compare")
    args = ap.parse_args()
    if args.folds < 2:
        ap.error("--folds must be at least 2")
    alphas = np.array(sorted(args.alphas), float)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    manifest = args.dataset / "manifest.csv"
    splits = args.dataset / "splits" / args.split / "splits.csv"
    data = load_dataset(manifest, splits)
    log("Split counts:", {s: len(r) for s, r in data.items()})
    tag = f"{sha(manifest)[:10]}_{sha(splits)[:10]}"

    dev_rows = data["train"] + data["val"]
    dev = build_table(dev_rows)
    is_train = np.array([r["split"] == "train" for r in dev_rows])
    test = build_table(data["test"]) if args.evaluate_test else None
    if args.evaluate_test and not data["test"]:
        ap.error("test split is empty")
    drives = sorted(set(dev.seq))
    log(f"Development pool: {dev.n} slices, {len(set(dev.photo))} photos, {len(set(dev.block))} blocks, drives {[str(d) for d in drives]}")

    folds, fold_of = make_folds(dev, args.folds, args.seed, args.cv_gap_m)
    log("Folds (train kept / held out): " + ", ".join(f"{len(a)}/{len(b)}" for a, b in folds))
    tr_all = np.arange(dev.n)
    tr_only = np.flatnonzero(is_train)
    val_only = np.flatnonzero(~is_train)
    final_tr = tr_all if args.final_fit == "dev" else tr_only

    # ---------------- baselines ----------------
    oof = {}                 # name -> (N,) out-of-fold prediction
    test_pred = {}           # name -> prediction on test (if requested)
    log("Baselines...")
    for name in SIMPLE_BASELINES:
        p = np.full(dev.n, np.nan)
        for tr, te in folds:
            p[te] = baseline_fit_predict(name, dev, tr, dev, te)
        oof[name] = p
        if test is not None:
            test_pred[name] = baseline_fit_predict(name, dev, final_tr, test, np.arange(test.n))

    meta_alpha = {}
    meta_oof_alpha = {}
    for m, cols in META_SETS.items():
        X = meta_matrix(dev, cols)
        P = np.full((dev.n, len(META_ALPHAS)), np.nan)
        for tr, te in folds:
            P[te] = RidgePath(X[tr], dev.y[tr], dev.w[tr]).predict(X[te], META_ALPHAS)
        a, _ = pick_alpha(P, dev.y, dev.w, META_ALPHAS)
        meta_alpha[m] = float(META_ALPHAS[a])
        meta_oof_alpha[m] = P[:, a]
        oof[META_BASELINE_NAME[m]] = P[:, a]
        if test is not None:
            fit = RidgePath(X[final_tr], dev.y[final_tr], dev.w[final_tr])
            test_pred[META_BASELINE_NAME[m]] = fit.predict(meta_matrix(test, cols), [meta_alpha[m]])[:, 0]
    log("  metadata ridge alphas:", meta_alpha)

    # per-fold metadata predictions at the chosen alpha, used by the residual models
    def meta_in_fold(m, tr, te):
        cols = META_SETS[m]
        X = meta_matrix(dev, cols)
        fit = RidgePath(X[tr], dev.y[tr], dev.w[tr])
        return (fit.predict(X[tr], [meta_alpha[m]])[:, 0], fit.predict(X[te], [meta_alpha[m]])[:, 0])

    fold_meta = {}
    for m in META_SETS:
        fold_meta[m] = [meta_in_fold(m, tr, te) for tr, te in folds]

    # ---------------- image configurations ----------------
    results = []             # one dict per configuration
    cfg_oof, cfg_test = {}, {}
    sets = feature_sets(args.extra or [])
    for family in args.models:
        for crop in args.crop_px:
            Xd = get_features(family, crop, "dev", dev, args.root, args, tag)
            Xt = get_features(family, crop, "test", test, args.root, args, tag) if test is not None else None
            for fs, mode, meta in sets:
                name = config_name(family, crop, fs)
                A = image_block(Xd, dev, mode, meta)
                P = np.full((dev.n, len(alphas)), np.nan)
                for k, (tr, te) in enumerate(folds):
                    if mode == "residual":
                        m_tr, m_te = fold_meta[meta][k]
                        P[te] = RidgePath(A[tr], dev.y[tr] - m_tr, dev.w[tr]).predict(A[te], alphas) + m_te[:, None]
                    else:
                        P[te] = RidgePath(A[tr], dev.y[tr], dev.w[tr]).predict(A[te], alphas)
                ia, errs = pick_alpha(P, dev.y, dev.w, alphas)
                cfg_oof[name] = P[:, ia]

                def fit_predict(tr_idx, Xtest_block, test_table):
                    """Fit on dev rows tr_idx, predict (train rows in-sample, test rows) at the chosen alpha."""
                    if mode == "residual":
                        mfit = RidgePath(meta_matrix(dev, META_SETS[meta])[tr_idx], dev.y[tr_idx], dev.w[tr_idx])
                        ma = [meta_alpha[meta]]
                        m_tr = mfit.predict(meta_matrix(dev, META_SETS[meta])[tr_idx], ma)[:, 0]
                        fit = RidgePath(A[tr_idx], dev.y[tr_idx] - m_tr, dev.w[tr_idx])
                        ins = fit.predict(A[tr_idx], [alphas[ia]])[:, 0] + m_tr
                        if Xtest_block is None:
                            return ins, None
                        m_te = mfit.predict(meta_matrix(test_table, META_SETS[meta]), ma)[:, 0]
                        return ins, fit.predict(Xtest_block, [alphas[ia]])[:, 0] + m_te
                    fit = RidgePath(A[tr_idx], dev.y[tr_idx], dev.w[tr_idx])
                    ins = fit.predict(A[tr_idx], [alphas[ia]])[:, 0]
                    if Xtest_block is None:
                        return ins, None
                    return ins, fit.predict(Xtest_block, [alphas[ia]])[:, 0]

                Xt_block = image_block(Xt, test, mode, meta) if Xt is not None else None
                ins, tp = fit_predict(final_tr, Xt_block, test)
                if tp is not None:
                    cfg_test[name] = tp
                # train-only fit scored on val: reproduces train_hog.py / train_resnet.py when alpha is the same
                hold_pred_all = None
                if mode == "residual":
                    mfit = RidgePath(meta_matrix(dev, META_SETS[meta])[tr_only], dev.y[tr_only], dev.w[tr_only])
                    m_tr = mfit.predict(meta_matrix(dev, META_SETS[meta])[tr_only], [meta_alpha[meta]])[:, 0]
                    m_va = mfit.predict(meta_matrix(dev, META_SETS[meta])[val_only], [meta_alpha[meta]])[:, 0]
                    hold_pred_all = RidgePath(A[tr_only], dev.y[tr_only] - m_tr, dev.w[tr_only]).predict(
                        A[val_only], alphas) + m_va[:, None]
                else:
                    hold_pred_all = RidgePath(A[tr_only], dev.y[tr_only], dev.w[tr_only]).predict(A[val_only], alphas)
                hold = np.array([wmae(hold_pred_all[:, a] - dev.y[val_only], dev.w[val_only]) for a in range(len(alphas))])
                e = cfg_oof[name] - dev.y
                results.append(dict(
                    config=name, family=family, crop_px=crop, features=fs, n_features=A.shape[1],
                    alpha=float(alphas[ia]),
                    cv_wmae=wmae(e, dev.w), cv_mae=float(np.mean(np.abs(e))),
                    cv_wrmse=float(np.sqrt(np.average(e ** 2, weights=dev.w))),
                    cv_bias=float(np.average(e, weights=dev.w)),
                    cv_within2=float(np.average(np.abs(e) <= 2, weights=dev.w)),
                    cv_within3=float(np.average(np.abs(e) <= 3, weights=dev.w)),
                    insample_wmae=wmae(ins - dev.y[final_tr], dev.w[final_tr]),
                    holdout_val_wmae_at_cv_alpha=float(hold[ia]),
                    holdout_val_wmae_best_alpha=float(hold.min()),
                    holdout_best_alpha=float(alphas[int(np.argmin(hold))]),
                ))
            log(f"  {family} crop={crop}: best image-only cv wMAE "
                f"{[r['cv_wmae'] for r in results if r['family'] == family and r['crop_px'] == crop and r['features'] == 'image'][0]:.3f}")

    # ---------------- choose what to report (cross-validation only) ----------------
    def best(family, only_image=False):
        c = [r for r in results if r["family"] == family and (r["features"] == "image" or not only_image)]
        return min(c, key=lambda r: r["cv_wmae"]) if c else None

    shown = []        # (label, key in prediction dicts, family or None)
    for n in SIMPLE_BASELINES + ["metadata_depth", "metadata_depth_side", REF]:
        shown.append((n.replace("_", " "), n, None))
    for family in args.models:
        for only_image, suffix in ((True, "image only"), (False, "best features")):
            b = best(family, only_image)
            if b is None:
                continue
            if not only_image and b["features"] == "image":
                continue
            shown.append((f"{FAMILY_LABEL[family]}, {b['crop_px']} px, {pretty_features(b['features'])}",
                          b["config"], family))

    # ---------------- bootstrap tables ----------------
    cluster_cv = dev.block if args.cluster == "block" else dev.photo
    abs_cv = {k: np.abs((oof[k] if k in oof else cfg_oof[k]) - dev.y) for _, k, _ in shown}
    boot_cv = cluster_bootstrap(abs_cv, dev.w, cluster_cv, REF, args.boot, args.seed)
    boot_test = None
    if test is not None:
        cluster_t = test.block if args.cluster == "block" else test.photo
        abs_t = {k: np.abs((test_pred[k] if k in test_pred else cfg_test[k]) - test.y) for _, k, _ in shown}
        boot_test = cluster_bootstrap(abs_t, test.w, cluster_t, REF, args.boot, args.seed)

    rows_out = []
    for label, k, fam in shown:
        row = dict(model=label, key=k, cv_wmae=boot_cv[k]["mae"], cv_lo=boot_cv[k]["lo"], cv_hi=boot_cv[k]["hi"],
                   cv_diff=boot_cv[k]["d"], cv_diff_lo=boot_cv[k]["d_lo"], cv_diff_hi=boot_cv[k]["d_hi"])
        if boot_test is not None:
            row.update(test_wmae=boot_test[k]["mae"], test_lo=boot_test[k]["lo"], test_hi=boot_test[k]["hi"],
                       test_diff=boot_test[k]["d"], test_diff_lo=boot_test[k]["d_lo"], test_diff_hi=boot_test[k]["d_hi"])
        rows_out.append(row)
    write_table(out, rows_out, boot_test is not None, args, dev, test)

    # ---------------- breakdowns ----------------
    keys_for_breakdown = [k for _, k, _ in shown]
    label_of = {k: l for l, k, _ in shown}
    bd = breakdowns(dev, {k: (oof[k] if k in oof else cfg_oof[k]) for k in keys_for_breakdown}, label_of)
    write_csv(out / "breakdown_cv.csv", bd)
    bd_test = None
    if test is not None:
        bd_test = breakdowns(test, {k: (test_pred[k] if k in test_pred else cfg_test[k]) for k in keys_for_breakdown},
                             label_of)
        write_csv(out / "breakdown_test.csv", bd_test)

    # ---------------- files ----------------
    write_csv(out / "cv_results.csv", results)
    pred_rows = []
    for k in keys_for_breakdown:
        p = oof[k] if k in oof else cfg_oof[k]
        for i in range(dev.n):
            pred_rows.append(dict(model=k, run_sample=dev.ids[i], seq=dev.seq[i], fold=int(fold_of[i]),
                                  depth_m=dev.depth[i], weight=dev.w[i], reference_cm=dev.y[i],
                                  prediction_cm=float(p[i])))
    write_csv(out / "oof_predictions.csv", pred_rows)
    (out / "settings.json").write_text(json.dumps(dict(
        dataset=str(args.dataset), split=args.split, manifest_sha256=sha(manifest), splits_sha256=sha(splits),
        models=args.models, crop_px=args.crop_px, extra=args.extra, alphas=list(map(float, alphas)),
        meta_alphas=META_ALPHAS, metadata_ridge_alpha_by_set=meta_alpha, folds=args.folds, cv_gap_m=args.cv_gap_m,
        seed=args.seed, bootstrap=args.boot, cluster=args.cluster, final_fit=args.final_fit,
        evaluate_test=args.evaluate_test, n_dev=dev.n, n_test=(test.n if test else None),
        depth_edges=DEPTH_EDGES, min_cell_n=MIN_CELL_N), indent=2) + "\n")

    # ---------------- plots ----------------
    plot_crop_size(out, results, args, boot_cv, dev, cfg_oof, oof, cluster_cv)
    plot_extra_info(out, results, args, dev, cfg_oof, oof, cluster_cv)
    best_cfgs = [k for (_, k, fam) in shown if fam is not None and "image only" not in label_of[k]] or \
        [k for (_, k, fam) in shown if fam is not None]
    best_cfgs = best_cfgs[:2]
    plot_block_gain(out, dev, oof, cfg_oof, best_cfgs, label_of)
    head_to_head(out, dev, shown, oof, cfg_oof, cluster_cv, args)
    plot_breakdowns(out, bd, "depth", "03_by_depth.png", "Error by camera depth (cross-validated)")
    plot_breakdowns(out, bd, "drive", "04_by_drive.png", "Error by drive (cross-validated)")
    log(f"\nWrote results to {out}")


# ----------------------------------------------------------------------------------------------
# output helpers
# ----------------------------------------------------------------------------------------------
def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def breakdowns(t, preds, labels):
    rows = []
    groups = {
        "drive": t.seq,
        "depth": np.array([depth_bin_labels()[depth_bin(d)] for d in t.depth]),
        "side": np.where(t.side == 1.0, "left", "right"),
        "all": np.array(["all"] * t.n),
    }
    for gtype, vals in groups.items():
        for g in sorted(set(vals), key=lambda s: (depth_bin_labels().index(s) if gtype == "depth" else s)):
            m = vals == g
            for k, p in preds.items():
                e = p[m] - t.y[m]
                rows.append(dict(group_type=gtype, group=g, model_key=k, model=labels[k], n=int(m.sum()),
                                 wmae=wmae(e, t.w[m]), bias=float(np.average(e, weights=t.w[m]))))
    return rows


def write_table(out, rows, has_test, args, dev, test):
    cols = ["Model", "CV wMAE [95% CI]", "diff vs metadata ridge"]
    if has_test:
        cols += ["Test wMAE [95% CI]", "test diff vs metadata ridge"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    tex = [r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]
    for r in rows:
        cells = [r["model"], fmt_ci(r["cv_wmae"], r["cv_lo"], r["cv_hi"]),
                 "-" if r["key"] == REF else fmt_ci(r["cv_diff"], r["cv_diff_lo"], r["cv_diff_hi"], True)]
        if has_test:
            cells += [fmt_ci(r["test_wmae"], r["test_lo"], r["test_hi"]),
                      "-" if r["key"] == REF else fmt_ci(r["test_diff"], r["test_diff_lo"], r["test_diff_hi"], True)]
        md.append("| " + " | ".join(cells) + " |")
        tex.append(" & ".join(c.replace("_", r"\_").replace("%", r"\%") for c in cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    note = (f"\nCV = {args.folds}-fold block-wise cross-validation on train+val ({dev.n} slices); intervals from a "
            f"cluster bootstrap by {args.cluster} ({args.boot} resamples). Diff = model minus metadata ridge "
            f"(negative = better). Weighted MAE in cm.")
    if has_test:
        note += f" Test = {test.n} slices, fitted on {'train+val' if args.final_fit == 'dev' else 'train only'}."
    (out / "table_main.md").write_text("\n".join(md) + "\n" + note + "\n")
    (out / "table_main.tex").write_text("\n".join(tex) + "\n")
    write_csv(out / "table_main.csv", rows)
    log("\n" + "\n".join(md) + note)


# ----------------------------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------------------------
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.7)
    ax.set_axisbelow(True)


def plot_crop_size(out, results, args, boot_cv, dev, cfg_oof, oof, cluster):
    fam_here = [f for f in args.models if any(r["family"] == f for r in results)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ref_abs = np.abs(oof[REF] - dev.y)
    const_diff = wmae(oof["constant_median"] - dev.y, dev.w) - wmae(oof[REF] - dev.y, dev.w)
    ax.axhline(0, color=C_META, lw=2)
    ax.text(1.0, 0, " metadata ridge", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color="#555555")
    ax.axhline(const_diff, color=C_GREY, ls="--", lw=1.4)
    ax.text(1.0, const_diff, " constant median", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
            color="#555555")
    sets = (("image", "-", "o", "image only"), ("residual:depth+side+uv", ":", "s", "+ metadata (residual)"))
    jitter = {"hog": -0.035, "resnet": 0.035}
    for fam in fam_here:
        for fs, ls, mk, lab in sets:
            rs = sorted([r for r in results if r["family"] == fam and r["features"] == fs], key=lambda r: r["crop_px"])
            if not rs:
                continue
            absd = {r["config"]: np.abs(cfg_oof[r["config"]] - dev.y) for r in rs}
            absd[REF] = ref_abs
            ci = cluster_bootstrap(absd, dev.w, cluster, REF, 800, args.seed)
            xs = np.array([r["crop_px"] for r in rs], float) * (2 ** jitter[fam])
            d = np.array([ci[r["config"]]["d"] for r in rs])
            lo = np.array([ci[r["config"]]["d_lo"] for r in rs])
            hi = np.array([ci[r["config"]]["d_hi"] for r in rs])
            ax.errorbar(xs, d, yerr=[d - lo, hi - d], color=FAMILY_COLOR[fam], ls=ls, marker=mk, lw=1.8, ms=6,
                        capsize=3, label=f"{FAMILY_LABEL[fam]}, {lab}")
    ax.set_xlabel("crop size (pixels on the photo)")
    ax.set_ylabel("error minus metadata-ridge error (cm); below 0 = better")
    ax.set_xscale("log", base=2)
    ax.set_xticks(args.crop_px)
    ax.set_xticklabels(args.crop_px)
    ax.minorticks_off()
    ax.set_title("Gain over the metadata ridge by crop size (paired 95% intervals)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    style(ax)
    ax = axes[1]
    for fam in fam_here:
        rs = sorted([r for r in results if r["family"] == fam and r["features"] == "image"], key=lambda r: r["crop_px"])
        xs = [r["crop_px"] for r in rs]
        ax.plot(xs, [r["insample_wmae"] for r in rs], color=FAMILY_COLOR[fam], ls="--", marker="^", lw=1.5,
                label=f"{FAMILY_LABEL[fam]}: fit to training data")
        ax.plot(xs, [r["cv_wmae"] for r in rs], color=FAMILY_COLOR[fam], ls="-", marker="o", lw=1.8,
                label=f"{FAMILY_LABEL[fam]}: held-out blocks")
    ax.set_xscale("log", base=2)
    ax.set_xticks(args.crop_px)
    ax.set_xticklabels(args.crop_px)
    ax.minorticks_off()
    ax.set_xlabel("crop size (pixels)")
    ax.set_ylabel("weighted MAE (cm), image only")
    ax.set_title("Gap between training and held-out error", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "01_crop_size.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def block_gains(dev, oof, cfg_oof, cfg):
    """Per-block change in weighted MAE against the metadata ridge, and the overall change."""
    e = np.abs(cfg_oof[cfg] - dev.y)
    ref_e = np.abs(oof[REF] - dev.y)
    blocks = sorted(set(dev.block))
    gain, n, cen, seq = [], [], [], []
    for b in blocks:
        m = dev.block == b
        gain.append(np.average(e[m], weights=dev.w[m]) - np.average(ref_e[m], weights=dev.w[m]))
        n.append(int(m.sum()))
        cen.append(dev.xy[m].mean(0))
        seq.append(dev.seq[m][0])
    overall = np.average(e, weights=dev.w) - np.average(ref_e, weights=dev.w)
    return np.array(gain), np.array(n), np.array(cen), np.array(seq), float(overall)


def plot_block_gain(out, dev, oof, cfg_oof, best_cfgs, labels):
    """05: ranked change in error per map block (one panel per model). 06: the same numbers on the map."""
    from matplotlib.colors import LinearSegmentedColormap
    G = {c: block_gains(dev, oof, cfg_oof, c) for c in best_cfgs}
    lim = max(0.5, max(np.abs(g[0]).max() for g in G.values()) * 1.08)
    fig, axes = plt.subplots(1, len(best_cfgs), figsize=(6.4 * len(best_cfgs), 6.2), sharex=True, squeeze=False)
    for ax, cfg in zip(axes[0], best_cfgs):
        gain, n, _, _, overall = G[cfg]
        order = np.argsort(gain)
        small = n < 20
        ax.axvline(0, color="#333333", lw=1)
        for rank, o in enumerate(order):
            col = C_META if gain[o] < 0 else "#f2a600"
            ax.plot([0, gain[o]], [rank, rank], color=col, lw=1.1, alpha=0.35 if small[o] else 0.9)
            ax.plot(gain[o], rank, "o", ms=6, color=col, alpha=0.35 if small[o] else 1.0, mew=0)
        ax.axvline(overall, color="#191919", ls="--", lw=1.2)
        ax.text(overall, len(order) + 0.2, f" overall {overall:+.2f}", fontsize=8.5, ha="left" if overall > 0 else "right",
                color="#191919")
        better = int((gain < 0).sum())
        ax.set_ylim(-1, len(order) + 1.5)
        ax.set_xlim(-lim, lim)
        ax.set_yticks([])
        ax.set_xlabel("block error minus metadata-ridge error (cm)\n<- model better      model worse ->")
        ax.set_title(f"{labels[cfg]}\nbetter in {better} of {len(gain)} blocks; "
                     f"{int((gain[~small] < 0).sum())} of {int((~small).sum())} blocks with n >= 20", loc="left", fontsize=9.5)
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#eeeeee")
    fig.text(0.01, 0.005, "each dot is one 100 m map block, ranked; faint dots are small blocks (n < 20, noisy)",
             fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "05_per_block_gain.png", dpi=150, facecolor="white")
    plt.close(fig)

    seqs = sorted(set(dev.seq))
    cmap = LinearSegmentedColormap.from_list("gain", [C_META, "#e6e6e6", "#f2a600"])
    fig, axes = plt.subplots(len(seqs), len(best_cfgs), figsize=(6.4 * len(best_cfgs), 3.6 * len(seqs)), squeeze=False)
    for j, cfg in enumerate(best_cfgs):
        gain, n, cen, seq, _ = G[cfg]
        for i, sq in enumerate(seqs):
            ax = axes[i][j]
            m = seq == sq
            sc = ax.scatter(cen[m, 0], cen[m, 1], c=gain[m], cmap=cmap, vmin=-lim, vmax=lim,
                            s=60 + 300 * np.sqrt(n[m] / n.max()), edgecolor="#555555", linewidth=0.6)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_title((labels[cfg] if i == 0 else "") + f"\n{str(sq).replace('2013_05_28_', '').replace('_sync', '')}",
                         loc="left", fontsize=9)
            ax.tick_params(labelsize=7)
            for sp_ in ("top", "right"):
                ax.spines[sp_].set_visible(False)
    cb = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cb.set_label("change vs metadata ridge (cm): green = model better, amber = worse", fontsize=8)
    fig.savefig(out / "06_gain_map.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def head_to_head(out, dev, shown, oof, cfg_oof, cluster, args):
    """Paired comparisons between the chosen models of different families (and image-only vs image + metadata)."""
    cands = [(l, k) for l, k, fam in shown if fam is not None]
    if len(cands) < 2:
        return
    lines = ["| A | B | A minus B, weighted MAE (cm) [95% CI] |", "|---|---|---|"]
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            (la, ka), (lb, kb) = cands[i], cands[j]
            ab = {ka: np.abs(cfg_oof[ka] - dev.y), kb: np.abs(cfg_oof[kb] - dev.y)}
            r = cluster_bootstrap(ab, dev.w, cluster, kb, args.boot, args.seed)[ka]
            lines.append(f"| {la} | {lb} | {fmt_ci(r['d'], r['d_lo'], r['d_hi'], True)} |")
    text = "\n".join(lines) + "\n\nNegative = A is better. Cross-validated, cluster bootstrap by " + args.cluster + ".\n"
    (out / "head_to_head.md").write_text(text)
    log("\n" + text)


def plot_extra_info(out, results, args, dev, cfg_oof, oof, cluster):
    fams = [f for f in args.models if any(r["family"] == f for r in results)]
    if not fams:
        return
    fig, axes = plt.subplots(1, len(fams), figsize=(6.5 * len(fams), 5), squeeze=False, sharex=True)
    ref = wmae(oof[REF] - dev.y, dev.w)
    const = wmae(oof["constant_median"] - dev.y, dev.w)
    order = ["image"] + [f"{m}:{s}" for m in ("concat", "residual") for s in META_SETS]
    pretty = {"image": "image only"}
    for m in ("concat", "residual"):
        for s in META_SETS:
            pretty[f"{m}:{s}"] = f"{m} + {s}"
    for ax, fam in zip(axes[0], fams):
        b = min([r for r in results if r["family"] == fam and r["features"] == "image"], key=lambda r: r["cv_wmae"])
        crop = b["crop_px"]
        rs = {r["features"]: r for r in results if r["family"] == fam and r["crop_px"] == crop}
        feats = [f for f in order if f in rs]
        ci = cluster_bootstrap({rs[f]["config"]: np.abs(cfg_oof[rs[f]["config"]] - dev.y) for f in feats}, dev.w, cluster,
                               None, 500, args.seed)
        for i, f in enumerate(feats):
            r = rs[f]
            c = ci[r["config"]]
            col = FAMILY_COLOR[fam]
            ax.plot([c["lo"], c["hi"]], [i, i], color=col, lw=2)
            ax.plot(r["cv_wmae"], i, marker="o" if f == "image" or f.startswith("concat") else "s", color=col,
                    mfc=col if f.startswith("residual") or f == "image" else "white", ms=8, mew=1.8)
            ax.text(c["hi"], i - 0.32, f"{r['cv_wmae']:.3f}", va="center", ha="right", fontsize=8.5, color="#333333",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
        ax.axvline(ref, color=C_META, lw=1.6, zorder=0)
        ax.text(ref, -0.9, "metadata ridge ", color=C_META, fontsize=8.5, ha="right")
        ax.axvline(const, color=C_GREY, ls="--", lw=1.3, zorder=0)
        ax.text(const, -0.9, " constant", color="#666666", fontsize=8.5, ha="left")
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels([pretty[f] for f in feats])
        ax.invert_yaxis()
        ax.set_ylim(len(feats) - 0.4, -1.3)
        ax.set_xlabel("cross-validated weighted MAE (cm)")
        ax.set_title(f"{FAMILY_LABEL[fam]}, {crop} px: what extra information adds", loc="left", fontsize=10.5)
        style(ax)
        ax.grid(axis="x", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(out / "02_extra_info.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_breakdowns(out, rows, gtype, fname, title):
    sub = [r for r in rows if r["group_type"] == gtype]
    if not sub:
        return
    groups = list(dict.fromkeys(r["group"] for r in sub))
    models = list(dict.fromkeys(r["model_key"] for r in sub))
    keep = [m for m in models if m in ("constant_median", REF) or "_" in m and m.split("_")[0] in FAMILY_COLOR]
    def color(m, label):
        if m == "constant_median":
            return C_GREY
        if m == REF:
            return C_META
        return FAMILY_COLOR[m.split("_")[0]]
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(groups) + 4), 4.8))
    nm = len(keep)
    width = 0.8 / nm
    labels = {r["model_key"]: r["model"] for r in sub}
    for j, m in enumerate(keep):
        xs, ys, hollow = [], [], []
        for i, g in enumerate(groups):
            r = next((r for r in sub if r["group"] == g and r["model_key"] == m), None)
            if r:
                xs.append(i + (j - (nm - 1) / 2) * width)
                ys.append(r["wmae"])
                hollow.append(r["n"] < 20)
        uses_meta = ("residual" in m) or ("concat" in m)
        face = [("white" if h else color(m, labels[m])) for h in hollow]
        # the hatch takes the edge colour: white lines on a coloured bar, coloured lines on a hollow one
        edge = [(color(m, labels[m]) if (h or not uses_meta) else "white") for h in hollow]
        ax.bar(xs, ys, width=width * 0.9, color=face, edgecolor=edge, linewidth=1.4,
               label=labels[m], hatch="///" if uses_meta else None)
    for i, g in enumerate(groups):
        n = next(r["n"] for r in sub if r["group"] == g)
        ax.text(i, -0.02, f"n={n}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#555555")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g.replace("2013_05_28_", "").replace("_sync", "") for g in groups])
    ax.tick_params(axis="x", pad=14)
    ax.set_ylabel("weighted MAE (cm)")
    ax.set_title(title + "; hollow bars have n < 20", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()