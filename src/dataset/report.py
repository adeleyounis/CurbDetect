"""
Checks you can read at a glance: a text summary and a few plots of a manifest, always saved next to it.

    text = manifest_text(rows)                # counts per run / drive / tier, height and depth percentiles
    manifest_plots(rows, folder)              # heights_depth.png, slice_map.png
    text = candidates_text(run_folder)        # why candidates were rejected (from the *_candidates.json reports)

`rows` are manifest rows (dicts; values may be strings, as read back from the csv).
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

TIER_COLORS = {"raised_curb": "#1a9850", "boundary_height": "#f28e2b", "geometry_only": "#777777"}


def _f(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _pct(values, qs=(0, 5, 50, 95, 100)):
    values = np.asarray([v for v in values if np.isfinite(v)], float)
    return "-" if not len(values) else "  ".join(f"p{q}={np.percentile(values, q):.1f}" for q in qs)


def manifest_text(rows):
    lines = [f"{len(rows)} slices, {len({(r['seq'], r['frame']) for r in rows})} photos, "
             f"{len({r['seq'] for r in rows})} drive(s): {sorted({r['seq'] for r in rows})}"]
    for run in sorted({r["run_id"] for r in rows}):
        sub = [r for r in rows if r["run_id"] == run]
        lines.append(f"\n  run {run}: {len(sub)} slices, {len({r['frame'] for r in sub})} photos, "
                     f"drive {sorted({r['seq'] for r in sub})}")
        lines.append(f"    tiers  {dict(Counter(r['evidence_tier'] for r in sub))}   "
                     f"sides {dict(Counter(r['side'] for r in sub))}")
        for tier in sorted({r["evidence_tier"] for r in sub}):
            t = [r for r in sub if r["evidence_tier"] == tier]
            lines.append(f"    {tier}: n={len(t)}")
            lines.append(f"      height_cm      {_pct([_f(r, 'height_cm') for r in t])}")
            lines.append(f"      camera_depth_m {_pct([_f(r, 'camera_depth_m') for r in t])}")
            lines.append(f"      fit_mse        median {np.nanmedian([_f(r, 'fit_mse') for r in t]):.5f}   "
                         f"max {np.nanmax([_f(r, 'fit_mse') for r in t]):.5f}")
    ids = Counter((r["seq"], r["sample_id"]) for r in rows)
    repeated = sum(1 for n in ids.values() if n > 1)
    if repeated:
        lines.append(f"\n  note: {repeated} sample_id(s) appear in more than one run; the same curb point would be "
                     "counted twice if you train on both")
    missing = sum(1 for r in rows if str(r.get("image_exists")) != "True")
    if missing:
        lines.append(f"\n  WARNING: {missing} row(s) point at an image that isn't on this machine")
    return "\n".join(lines)


def manifest_plots(rows, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tiers = sorted({r["evidence_tier"] for r in rows})
    color = lambda t: TIER_COLORS.get(t, "#555555")
    by = {t: [r for r in rows if r["evidence_tier"] == t] for t in tiers}

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for t in tiers:
        h = np.array([_f(r, "height_cm") for r in by[t]])
        d = np.array([_f(r, "camera_depth_m") for r in by[t]])
        m = np.array([_f(r, "fit_mse") for r in by[t]])
        ax[0, 0].hist(h[np.isfinite(h)], bins=50, alpha=.6, color=color(t), label=f"{t} ({len(h)})")
        ax[0, 1].hist(d[np.isfinite(d)], bins=40, alpha=.6, color=color(t), label=t)
        ax[1, 0].scatter(d, h, s=4, alpha=.35, color=color(t), label=t)
        ax[1, 1].hist(np.log10(m[np.isfinite(m) & (m > 0)]), bins=40, alpha=.6, color=color(t), label=t)
    ax[0, 0].set(title="height (cm)", xlabel="cm")
    ax[0, 1].set(title="camera depth (m)", xlabel="m")
    ax[1, 0].set(title="height vs depth", xlabel="camera depth (m)", ylabel="height (cm)")
    ax[1, 1].set(title="fit error (log10 mse)", xlabel="log10 mse")
    ax[0, 0].legend()
    fig.tight_layout()
    fig.savefig(folder / "heights_depth.png", dpi=130)
    plt.close(fig)

    seqs = sorted({r["seq"] for r in rows})
    fig, axes = plt.subplots(1, len(seqs), figsize=(9 * len(seqs), 9), squeeze=False)
    for axis, seq in zip(axes[0], seqs):
        for t in tiers:
            sub = [r for r in by[t] if r["seq"] == seq]
            axis.scatter([_f(r, "x") for r in sub], [_f(r, "y") for r in sub], s=6, color=color(t),
                         label=f"{t} ({len(sub)})")
        axis.set_aspect("equal")
        axis.set_title(f"{seq}: where the slices are")
        axis.set_xlabel("world x (m)")
        axis.set_ylabel("world y (m)")
        axis.legend(markerscale=2)
    fig.savefig(folder / "slice_map.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def candidates_text(run_dir, top=8):
    """Totals over the run's *_candidates.json reports: what was tried and why it was rejected."""
    decisions, reasons, tiers, n_files = Counter(), Counter(), Counter(), 0
    for path in sorted(Path(run_dir).glob("*_candidates.json")):
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        n_files += 1
        decisions.update(report.get("decisions", {}))
        reasons.update(report.get("rejection_reasons", {}))
        tiers.update(report.get("accepted_tiers", {}))
    if not n_files:
        return "no candidates reports in this run (it was not run with --refine-curb)"
    lines = [f"candidate reports from {n_files} photos: {dict(decisions)}", f"accepted tiers: {dict(tiers)}",
             "most common rejection / unresolved reasons:"]
    lines += [f"    {n:6d}  {reason}" for reason, n in reasons.most_common(top)]
    return "\n".join(lines)
