"""
Sanity checks for the updated analyze_boundary.py and results_io.py on real KITTI-360 frames.

Run from src/ (next to data_loader.py, analyze_boundary.py, results_io.py):

    python check_pipeline.py --frames 250 325 1000
"""
import argparse
import sys
import traceback
from pathlib import Path

import numpy as np

import analyze_boundary
import results_io
import slice_pipeline as sp
from slice_pipeline import load_frame, run_slices

try:
    import analyze_boundary_old
except ImportError:
    analyze_boundary_old = None


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.fails, self.warns = 0, 0

    def ok(self, cond, msg, warn_only=False):
        tag = "PASS" if cond else ("WARN" if warn_only else "FAIL")
        if not cond:
            if warn_only:
                self.warns += 1
            else:
                self.fails += 1
        print(f"  [{tag}] {msg}")
        return cond


def check_frame(fr, road_id, sidewalk_id, out_dir, n=10, candidate_num=None, seed=0,
                make_png=True, **fit_kwargs):
    rep = Report()
    cloud = fr["cloud"]
    print(f"\n=== frame {fr['frame']} ({len(cloud['xyz']):,} pts, {len(fr['idx']):,} visible) ===")

    results = run_slices(fr, road_id, sidewalk_id, n, candidate_num, seed, **fit_kwargs)
    good = [r for r in results if r["result"] is not None]
    if fit_kwargs.get("refine_curb"):
        report_path = sp.save_candidate_report(fr, results, out_dir, fit_config=fit_kwargs)
        print(f"  candidate report: {report_path}")
        if make_png:
            save_rgb_evidence_overlay(fr, results, Path(out_dir) / f"check_frame{fr['frame']}_rgb.png")
    for i, r in enumerate(results, 1):
        print(f"  #{i:02d} depth={r['depth']:5.1f} m  height={r['height_cm']:6.1f} cm  side={r['side']}")
        if r["result"] is not None:
            edge = r["result"].get("refinement", {}).get("rgb_edge")
            if edge:
                print(f"      RGB {edge['status']}: {edge['reason']} "
                      f"(top adjustment {edge['delta_height_m'] * 100:+.2f} cm)")
    if not rep.ok(len(good) > 0, f"{len(good)}/{len(results)} bands produced a fit", warn_only=True):
        retired = sp.retire_stale_frame_output(out_dir, fr["seq"], fr["cam_id"], fr["frame"])
        if retired is not None:
            print(f"  preserved previous result outside the viewer's file pattern: {retired}")
        sp.retire_stale_output(Path(out_dir) / f"check_frame{fr['frame']}.png")
        print("  nothing to check further for this frame")
        return rep

    # 1. new estimator outputs are internally consistent
    for k, r in enumerate(good):
        res, fit = r["result"], r["result"]["fit"]
        xyz = cloud["xyz"][r["cloud_idx"]]
        tag = f"slice {k} (depth {r['depth']:.1f} m)"
        good_pts = (len(res["point_idx"]) == len(res["pts"]) == len(res["z"]) == len(res["lab"]))
        rep.ok(good_pts, f"{tag}: point_idx length matches pts/z/lab ({len(res['pts'])})")
        rep.ok(np.allclose(xyz[:, 2], res["z"]), f"{tag}: cloud z at cloud_idx == res['z']")
        rep.ok(np.allclose((xyz[:, :2] - res["mean"]) @ res["normal"], res["pts"]),
               f"{tag}: (xy - mean)·normal == res['pts']")
        rep.ok(np.array_equal(cloud["semantic"][r["cloud_idx"]], res["lab"]),
               f"{tag}: labels at cloud_idx == res['lab']")
        rep.ok(np.isclose(fit["beta"][2] * 100, res["step_cm"]) and np.isclose(fit["c"], res["s_step"])
               and np.isclose(fit["width"] * 100, res["ramp_width_cm"]),
               f"{tag}: fit dict agrees with step_cm / s_step / ramp_width_cm")
        cx, cz = res["fit_curve"]
        rep.ok(np.allclose(analyze_boundary.design_matrix(cx, fit["c"], fit["width"]) @ fit["beta"], cz),
               f"{tag}: beta reproduces fit_curve")
        if fit_kwargs.get("refine_curb"):
            quality = res.get("refinement", {}).get("candidate_quality", {})
            edge = res.get("refinement", {}).get("rgb_edge", {})
            mode = fit_kwargs.get("validation_mode", "balanced")
            rep.ok(quality.get("accepted") is True and sp._supported_rgb_evidence(edge, mode),
                   f"{tag}: surface quality and {mode} RGB boundary checks passed")

    # 2. Informative comparison only: the updated estimator intentionally changes the fit.
    if analyze_boundary_old is not None:
        print("  [info] original-estimator comparison uses the same anchors and its old defaults; "
              "slice thickness and vertical-step changes mean numerical equality is not required")
        height_changes, width_changes = [], []
        for r in good:
            band = r["band"]
            depth_cloud = {k: val[fr["idx"][band]] for k, val in cloud.items()}
            try:
                old = analyze_boundary_old.boundary_estimator(depth_cloud, r["anchor"], road_id, sidewalk_id)
                if old is None:
                    print(f"    original estimator gave no fit at depth {r['depth']:.1f} m")
                    continue
                height_change = r["result"]["step_cm"] - old["step_cm"]
                width_change = r["result"]["ramp_width_cm"] - old["ramp_width_cm"]
                if not np.isfinite([height_change, width_change]).all():
                    print(f"    original comparison was non-finite at depth {r['depth']:.1f} m")
                    continue
            except Exception as e:
                print(f"    original comparison unavailable at depth {r['depth']:.1f} m "
                      f"({type(e).__name__}: {e})")
                continue
            height_changes.append(height_change)
            width_changes.append(width_change)
        if height_changes:
            abs_heights = np.abs(height_changes)
            print(f"  [info] compared {len(height_changes)}/{len(good)} fits: "
                  f"median absolute height change {np.median(abs_heights):.2f} cm "
                  f"(max {np.max(abs_heights):.2f} cm); "
                  f"median absolute width change {np.median(np.abs(width_changes)):.2f} cm")
        else:
            print("  [info] no comparable original fits; diagnostic does not affect pass/fail")
    else:
        print("  [skip] no analyze_boundary_old.py found, original-estimator diagnostic skipped")

    # 3. same seed -> same results
    again = run_slices(fr, road_id, sidewalk_id, n, candidate_num, seed, **fit_kwargs)
    rep.ok(all(np.array_equal(a["height_cm"], b["height_cm"], equal_nan=True) for a, b in zip(results, again)),
           f"seed={seed} gives identical heights on a second run")

    # 4. curb sides
    sides = [r["side"] for r in good]
    counts = {s: sides.count(s) for s in set(sides)}
    rep.ok(len(counts) == 1 and None not in counts,
           f"all slices on one curb side {counts}" + ("" if len(counts) == 1 else
           " -> slices from different curbs; group by side before interpolating"), warn_only=True)

    # 5. save -> load round trip
    try:
        npz = sp.save_frame(fr, results, out_dir, road_id, sidewalk_id)
        meta, slices = results_io.load_frame_results(npz)
        rep.ok(len(slices) == len(good), f"reloaded {len(slices)} slices (allow_pickle=False)")
        rt = True
        for sl, r in zip(slices, good):
            res = r["result"]
            rt &= np.array_equal(sl["cloud_idx"], r["cloud_idx"])
            rt &= np.allclose(sl["s"], res["pts"]) and np.allclose(sl["z"], res["z"])
            rt &= np.array_equal(sl["lab"], res["lab"])
            rt &= np.allclose(sl["fit"]["beta"], res["fit"]["beta"])
            rt &= np.isclose(sl["fit"]["c"], res["fit"]["c"]) and np.isclose(sl["fit"]["width"], res["fit"]["width"])
            rt &= np.isclose(sl["step_cm"], res["step_cm"]) and sl["side"] == (r["side"] or "unknown")
            rt &= np.allclose(sl["mean"], res["mean"]) and np.allclose(sl["normal"], res["normal"])
            rt &= sl["refinement"] == res.get("refinement", {})
            # the saved curve must lie on the fitted profile
            s_curve = (sl["curve_xyz"][:, :2] - sl["mean"]) @ sl["normal"]
            z_model = analyze_boundary.design_matrix(s_curve, sl["fit"]["c"], sl["fit"]["width"]) @ sl["fit"]["beta"]
            rt &= np.allclose(sl["curve_xyz"][:, 2], z_model)
        rep.ok(bool(rt), "saved arrays match the in-memory results exactly")
        rep.ok(np.allclose(meta["all_heights_cm"], [r["height_cm"] for r in results], equal_nan=True),
               "failed bands kept as NaN in all_heights_cm")
        uv = meta["anchors_uv"]
        inside = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < fr["W"]) & (uv[:, 1] >= 0) & (uv[:, 1] < fr["H"])
        rep.ok(inside.all(), f"{inside.sum()}/{len(uv)} curb anchors project inside the image", warn_only=True)
        print(f"  file: {npz} ({npz.stat().st_size / 1e6:.1f} MB)")
    except Exception:
        traceback.print_exc()
        rep.ok(False, "save/load raised an exception")
        return rep

    if make_png:
        save_overlay(fr, meta, slices, road_id, Path(out_dir) / f"check_frame{fr['frame']}.png")
    return rep


def save_rgb_evidence_overlay(fr, results, path):
    """Raw image and Sobel magnitude with tested candidates, including failures.

    The displayed heatmap is a diagnostic of all luminance gradients. Acceptance
    uses each candidate's normal profile, geometry and visibility checks, not
    this magnitude image alone. Labels identify band and attempt in the JSON.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import curb_rgb_edges

    with Image.open(fr["img_path"]) as image:
        rgb = np.asarray(image.convert("RGB"))
    context = curb_rgb_edges.prepare_rgb_context(fr["img_path"])
    magnitude = np.hypot(context["gx"], context["gy"])
    upper = max(float(np.percentile(magnitude, 99)), 0.02)
    fig, axes = plt.subplots(2, 1, figsize=(15, 8))
    axes[0].imshow(rgb)
    axes[1].imshow(magnitude, cmap="gray", vmin=0, vmax=upper)
    colours = {"raised_curb": "#31dd69", "boundary_height": "#00e6f5",
               "rejected": "#ff5050", "unverified": "#ffb72b"}
    for band_index, row in enumerate(results, start=1):
        for attempt in row.get("candidate_attempts", []):
            edge = attempt.get("rgb_edge", {})
            uv = np.asarray(edge.get("image_support_uv", edge.get("projected_top_uv", [])), float)
            centre = None
            if uv.ndim == 2 and uv.shape[1] == 2 and len(uv) >= 2 and np.isfinite(uv).all():
                centre = uv[len(uv) // 2]
            elif "fitted_anchor_xyz" in attempt:
                centre = results_io._to_image(np.asarray([attempt["fitted_anchor_xyz"]]),
                                             fr["cam_to_world"], fr["proj_matrix"])[0]
            if centre is None or not np.isfinite(centre).all():
                continue
            state = (attempt.get("evidence_tier", "unverified") if attempt["decision"] == "accepted"
                     else attempt["decision"])
            colour = colours.get(state, colours["unverified"])
            for axis in axes:
                if uv.ndim == 2 and uv.shape[1] == 2 and len(uv) >= 2 and np.isfinite(uv).all():
                    axis.plot(uv[:, 0], uv[:, 1], color=colour, lw=0.75,
                              linestyle="--" if edge.get("rgb_support_extended") else "-")
                else:
                    axis.scatter(*centre, marker="x", color=colour, s=10, linewidths=0.6)
                axis.text(centre[0] + 3, centre[1] - 3,
                          f"{band_index}.{attempt['candidate_index']}", color=colour, fontsize=7,
                          bbox=dict(facecolor="black", alpha=0.4, pad=1, edgecolor="none"))
    axes[0].set_title("Green = raised curb; cyan = boundary height; red = rejected; amber = unverified")
    axes[1].set_title("Image gradients; dashed = extended image support; labels match the JSON report")
    for axis in axes:
        axis.set_xlim(0, fr["W"])
        axis.set_ylim(fr["H"], 0)
        axis.axis("off")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  RGB evidence: {path}")


def save_overlay(fr, meta, slices, road_id, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    try:
        img = np.asarray(Image.open(fr["img_path"]))
    except Exception:
        img = np.zeros((fr["H"], fr["W"], 3), np.uint8)
    fig, ax = plt.subplots(figsize=(16, 5.5))
    ax.imshow(img)
    colors = plt.cm.turbo(np.linspace(0.1, 0.9, len(slices)))
    for k, (sl, col) in enumerate(zip(slices, colors)):
        uv = results_io._to_image(sl["xyz"], fr["cam_to_world"], fr["proj_matrix"])
        ax.scatter(uv[:, 0], uv[:, 1], s=0.18, color=col, alpha=0.25, linewidths=0)
        cuv = results_io._to_image(sl["curve_xyz"], fr["cam_to_world"], fr["proj_matrix"])
        ax.plot(cuv[:, 0], cuv[:, 1], color="white", lw=1.0)
        ax.plot(cuv[:, 0], cuv[:, 1], color=col, lw=0.55)
        a = meta["anchors_uv"][k]
        ax.scatter(*a, s=12, color=col, edgecolor="black", linewidths=0.35, zorder=5)
        ax.text(a[0] + 5, a[1] - 5, f"{k}: {sl['step_cm']:.1f}cm {sl['side'][0].upper()}",
                color="white", fontsize=8,
                bbox=dict(facecolor="black", alpha=0.6, pad=1, linewidth=0.3))
    ax.set_xlim(0, fr["W"]); ax.set_ylim(fr["H"], 0); ax.axis("off")
    ax.set_title(f"frame {fr['frame']}: slice points (faint), fitted profiles (lines), "
                 f"curb centre (dot) | label: slice, height, side L/R")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  overlay: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd().parent / "KITTI-360")
    ap.add_argument("--seq", default=sp.DEFAULT_SEQ)
    ap.add_argument("--split", default=sp.DEFAULT_SPLIT)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--frames", type=int, nargs="+", default=[250, 325])
    ap.add_argument("--n", type=int, default=10, help="number of depth bands")
    ap.add_argument("--candidates", type=int, default=None,
                    help="candidate budget per band (default: 12 with balanced refinement, otherwise 5)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--road-id", type=int, default=sp.ROAD_ID)
    ap.add_argument("--sidewalk-id", type=int, default=sp.SIDEWALK_ID)
    ap.add_argument("--out", type=Path, default=Path.cwd().parent / "outputs" / "checks")
    sp.add_fitting_arguments(ap)
    args = ap.parse_args()
    try:
        fit_kwargs = sp.fitting_kwargs(args)
        sp.candidate_budget(args.candidates, args.refine_curb, args.validation_mode)
    except ValueError as exc:
        ap.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for frame in args.frames:
        fr = dict(seq=args.seq, cam_id=args.cam, frame=frame)
        try:
            fr = load_frame(args.root, args.seq, args.split, args.cam, frame)
            rep = check_frame(fr, args.road_id, args.sidewalk_id, args.out,
                              args.n, args.candidates, args.seed, **fit_kwargs)
        except Exception as e:
            print(f"\n=== frame {frame}: check failed ({type(e).__name__}: {e}) ===")
            sp.retire_stale_frame_output(args.out, args.seq, args.cam, frame)
            sp.retire_stale_output(args.out / f"check_frame{frame}.png")
            sp.retire_stale_output(args.out / f"check_frame{frame}_rgb.png")
            if args.refine_curb:
                sp.save_candidate_report(fr, [], args.out,
                                         error=f"{type(e).__name__}: {e}", fit_config=fit_kwargs)
            summary[frame] = "1 fail (frame could not be checked)"
            continue
        summary[frame] = f"{rep.fails} fail, {rep.warns} warn"

    print("\n=== summary ===")
    for f, s in summary.items():
        print(f"  frame {f}: {s}")
    sys.exit(1 if any("fail" in s and not s.startswith("0 fail") for s in summary.values()) else 0)


if __name__ == "__main__":
    main()
