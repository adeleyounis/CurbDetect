"""Plotly figures and text read-outs: the photo overlay, cross-section, heights, RGB evidence."""

import numpy as np
import plotly.graph_objects as go

import analyze_boundary
from viewer.data import (PICK, ROAD_RGB, SELECTED, SIDE_COLOR, SIDE_RGB, STEP_COLOR, _depth_description,
                         _evidence_tier, _has_actual_depth, hexc, label_colors)


# ----------------------------------------------------------------------------- photo
# The photo is a plotly figure in its own floating panel: scroll = zoom, drag = pan, double-click = reset.
PHOTO_LAYERS = ("Ribbons", "Profiles", "Curb edges", "Anchors", "Slice points", "RGB support", "Step marker")
PHOTO_LAYERS_ON = set(PHOTO_LAYERS)          # all on by default


def _ok(uv):
    return uv[np.isfinite(uv).all(1)]


def rgba(rgb, a):
    return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{a})"


def _lines(uvs, color, width):
    """Several pixel polylines as one plotly trace (None-separated)."""
    xs, ys = [], []
    for uv in uvs:
        uv = _ok(np.asarray(uv, float))
        if len(uv) > 1:
            xs += uv[:, 0].tolist() + [None]
            ys += uv[:, 1].tolist() + [None]
    return go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                      line=dict(color=color, width=width))


def slice_view_box(fr, k, pad=40):
    """Pixel window (x0, x1, y0, y1) around slice k's points and ribbon."""
    s = fr.slices[k]
    pts = np.vstack([_ok(s["uv_pts"]), _ok(s["uv_ribbon"])])
    if not len(pts):
        return 0, fr.W, 0, fr.H
    lo = np.maximum(pts.min(0) - pad, 0)
    hi = np.minimum(pts.max(0) + pad, [fr.W, fr.H])
    return lo[0], hi[0], lo[1], hi[1]


def photo_figure(fr, sel, visible, layers, view, pick=None):
    """layers: names from PHOTO_LAYERS to draw (empty = the clean photo).
    view: (x0, x1, y0, y1, rev) pixel window; bumping rev makes plotly apply it (axis uirevision),
    so the user's own zoom/pan survives re-renders (e.g. stepping through slices)."""
    fig = go.Figure(go.Image(source=fr.image_b64(dim=bool(layers)), hoverinfo="skip"))
    s = fr.slices[sel]
    order = [k for k in visible if k != sel] + [sel]          # selected drawn last, on top
    color = lambda k: SELECTED if k == sel else SIDE_COLOR[fr.slices[k]["side"]]

    if "Ribbons" in layers:
        for k in order:
            poly = _ok(np.asarray(fr.slices[k]["uv_ribbon"], float))
            if len(poly) >= 3:
                fig.add_trace(go.Scatter(x=poly[:, 0], y=poly[:, 1], mode="lines", fill="toself",
                                         fillcolor=rgba(color(k), 0.25 if k == sel else 0.14),
                                         line=dict(width=0), hoverinfo="skip", showlegend=False))
    if "Slice points" in layers:
        uv = np.asarray(s["uv_pts"], float)
        ok = np.isfinite(uv).all(1)
        cols = label_colors(s["lab"][ok], fr.road_id)
        fig.add_trace(go.Scattergl(x=uv[ok, 0], y=uv[ok, 1], mode="markers", hoverinfo="skip", showlegend=False,
                                   marker=dict(size=2, color=[hexc(c) for c in cols], opacity=0.8)))
    for name, width, sel_width in (("Profiles", 1.5, 3), ("Curb edges", 1.5, 3)):
        if name not in layers:
            continue
        get = (lambda k: [fr.slices[k]["uv_curve"]]) if name == "Profiles" else (lambda k: fr.slices[k]["uv_edges"])
        for side in SIDE_COLOR:
            ks = [k for k in order if k != sel and fr.slices[k]["side"] == side]
            if ks:
                fig.add_trace(_lines([u for k in ks for u in get(k)], hexc(SIDE_COLOR[side]), width))
        fig.add_trace(_lines(get(sel), hexc(SELECTED), sel_width))
    if "RGB support" in layers:
        # the actual image samples, separate from the across-curb profile; not a metric top-edge measurement
        evidence = s.get("refinement", {}).get("rgb_edge", {})
        support = np.asarray(evidence.get("image_support_uv", evidence.get("projected_top_uv", [])), float)
        tier = _evidence_tier(fr, s)
        if tier != "unverified" and support.ndim == 2 and support.shape[1] == 2 and len(support) >= 2:
            fig.add_trace(_lines([support], hexc((45, 245, 100) if tier == "raised_curb" else (0, 230, 245)), 2))
    if "Anchors" in layers:
        ks = [k for k in order if np.isfinite(fr.slices[k]["uv_anchor"]).all()]
        a = np.array([fr.slices[k]["uv_anchor"] for k in ks]).reshape(-1, 2)
        fig.add_trace(go.Scatter(
            x=a[:, 0], y=a[:, 1], mode="markers", showlegend=False, hoverinfo="text",
            text=[fr.describe(k) for k in ks],
            marker=dict(size=[12 if k == sel else 8 for k in ks], line=dict(color="black", width=1),
                        color=[hexc(color(k)) for k in ks])))
    if "Step marker" in layers:          # selected slice only; the other slices' heights are in their hover text
        uv = np.asarray(s["uv_step"], float)
        if np.isfinite(uv).all():
            fig.add_trace(_lines([uv], hexc(STEP_COLOR), 3))
            fig.add_trace(go.Scatter(x=uv[:, 0], y=uv[:, 1], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(size=5, color=hexc(STEP_COLOR))))
            top = uv[np.argmin(uv[:, 1])]                      # the sidewalk end is higher in the photo
            fig.add_annotation(x=top[0], y=top[1], text=f"step {s['step_cm']:.1f} cm", showarrow=True,
                               arrowhead=0, arrowcolor=hexc(STEP_COLOR), ax=0, ay=-34,
                               bgcolor=rgba(STEP_COLOR, 0.9), font=dict(color="white", size=13))
    if pick is not None:
        p = fr.to_uv(pick["xyz"][None])[0]
        if np.isfinite(p).all():
            fig.add_trace(go.Scatter(x=[p[0]], y=[p[1]], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(symbol="cross-thin-open", size=18, color=hexc(PICK),
                                                 line=dict(width=2, color=hexc(PICK)))))

    x0, x1, y0, y1, rev = view
    axis = dict(autorange=False, uirevision=f"view{rev}", showgrid=False, zeroline=False,
                showticklabels=False, constrain="domain")
    fig.update_xaxes(range=[x0, x1], **axis)
    fig.update_yaxes(range=[y1, y0], scaleanchor="x", **axis)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), dragmode="pan", plot_bgcolor="#222",
                      hovermode="closest", showlegend=False)
    return fig


# ----------------------------------------------------------------------------- plots / text
def cross_section_figure(fr, k):
    s = fr.slices[k]
    fit = s["fit"]
    road = s["lab"] == fr.road_id
    fig = go.Figure()
    for mask, name, rgb in ((road, "road", ROAD_RGB), (~road, "sidewalk", SIDE_RGB)):
        fig.add_trace(go.Scattergl(x=s["s"][mask] * 100, y=s["z"][mask] * 100, mode="markers", name=name,
                                   marker=dict(size=2, color=hexc(rgb), opacity=0.35)))
    refinement = s.get("refinement", {})
    for surface, rgb in (("road", ROAD_RGB), ("sidewalk", SIDE_RGB)):
        support = np.asarray(refinement.get(f"{surface}_support_indices", []), dtype=int)
        if len(support):
            fig.add_trace(go.Scattergl(
                x=s["s"][support] * 100, y=s["z"][support] * 100, mode="markers",
                name=f"{surface} fit support", marker=dict(size=3, color=hexc(rgb), opacity=0.75)))
    fig.add_trace(go.Scatter(x=s["bins"][:, 0] * 100, y=s["bins"][:, 1] * 100, mode="lines",
                             name="bin median", line=dict(color="black", width=0.8)))
    plot_s, plot_z = s["fit_sz"][:, 0], s["fit_sz"][:, 1]
    if fit["width"] == 0:
        # Show both one-sided surface limits even for older uniformly sampled files.
        plot_s = np.unique(np.r_[plot_s, np.nextafter(fit["c"], -np.inf), fit["c"]])
        plot_z = analyze_boundary.design_matrix(plot_s, fit["c"], 0.0) @ fit["beta"]
    fig.add_trace(go.Scatter(x=plot_s * 100, y=plot_z * 100, mode="lines",
                             name="fit", line=dict(color=hexc(SELECTED), width=1.25)))
    c, w = fit["c"] * 100, fit["width"] * 100
    fig.add_vrect(x0=c - w / 2, x1=c + w / 2, fillcolor=hexc(SELECTED), opacity=0.12, line_width=0)
    fig.update_layout(
        title=dict(text=f"slice {k} · {s['side']} curb · step {s['step_cm']:.1f} cm", font=dict(size=13)),
        xaxis_title="across curb s (cm), road → sidewalk", yaxis_title="world z (cm)",
        margin=dict(l=50, r=10, t=35, b=40), legend=dict(orientation="h", y=-0.25, font=dict(size=10)),
        plot_bgcolor="white",
    )
    # explicit range (the browser keeps a previous "reversed" state otherwise);
    # left curbs are flipped so the plot reads like the image
    lo, hi = s["s"].min() * 100 - 5, s["s"].max() * 100 + 5
    fig.update_xaxes(range=[hi, lo] if s["side"] == "left" else [lo, hi], autorange=False, gridcolor="#eee")
    fig.update_yaxes(gridcolor="#eee")
    return fig


def heights_figure(fr, sel, visible):
    fig = go.Figure()
    visible = list(visible)
    for side in ("left", "right", "unknown"):
        ks = sorted((k for k in visible if fr.slices[k]["side"] == side
                     and _has_actual_depth(fr.slices[k])),
                    key=lambda k: (fr.slices[k]["depth"], k))
        if not ks:
            continue
        fig.add_trace(go.Scatter(
            x=[fr.slices[k]["depth"] for k in ks], y=[fr.slices[k]["step_cm"] for k in ks],
            mode="markers+lines+text", name=side, text=[str(k) for k in ks], textposition="top center",
            hovertemplate="slice %{text}<br>fitted camera depth: %{x:.2f} m<br>height: %{y:.2f} cm<extra>%{fullData.name}</extra>",
            marker=dict(size=5, color=hexc(SIDE_COLOR[side])), line=dict(width=0.75, dash="dot")))
    s = fr.slices[sel]
    if _has_actual_depth(s):
        fig.add_trace(go.Scatter(x=[s["depth"]], y=[s["step_cm"]], mode="markers", name="selected",
                                 marker=dict(size=9, color="rgba(0,0,0,0)", line=dict(color=hexc(SELECTED), width=1))))
    omitted = sum(not _has_actual_depth(fr.slices[k]) for k in visible)
    if omitted:
        fig.add_annotation(text=f"{omitted} slice(s) omitted: actual depth unavailable; see band targets in details.",
                           x=0.5, y=1.08, xref="paper", yref="paper", showarrow=False, font=dict(size=10))
    fig.update_layout(xaxis_title="fitted curb camera depth (m)", yaxis_title="step height (cm)", height=260,
                      margin=dict(l=50, r=10, t=30 if omitted else 10, b=40), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.35, font=dict(size=10)))
    fig.update_xaxes(gridcolor="#eee")
    fig.update_yaxes(gridcolor="#eee")
    return fig


def rgb_evidence_figure(fr, k):
    """Show the measured gradient profile, including the predicted top at zero."""
    edge = fr.slices[k].get("refinement", {}).get("rgb_edge", {})
    offsets = edge.get("profile_offsets_px", [])
    gradients = edge.get("profile_median_gradients", [])
    fig = go.Figure()
    if offsets and len(offsets) == len(gradients):
        fig.add_trace(go.Scatter(x=offsets, y=gradients, mode="lines+markers",
                                name="normal gradient", line=dict(color="#137849", width=1),
                                marker=dict(size=3)))
        fig.add_vline(x=0, line_dash="dash", line_color="#b10095", line_width=0.75)
        if "peak_offset_px" in edge:
            fig.add_trace(go.Scatter(x=[edge["peak_offset_px"]], y=[edge["peak_gradient"]],
                                    mode="markers", name="edge peak", marker=dict(size=5, color="#b10095")))
    else:
        fig.add_annotation(text="No RGB validation profile saved; recompute with --refine-curb",
                           showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
    fig.update_layout(title=dict(text="RGB evidence at the proposed boundary", font=dict(size=13)),
                      xaxis_title="offset normal to the edge (pixels; 0 = projected boundary)",
                      yaxis_title="median normal gradient", height=250, plot_bgcolor="white",
                      margin=dict(l=50, r=10, t=35, b=45), showlegend=False)
    return fig


def readout(fr, k):
    s = fr.slices[k]
    b = s["fit"]["beta"]  # [b, m_r, h, m_s, q]
    n_road = int((s["lab"] == fr.road_id).sum())
    refinement = s.get("refinement", {})
    edge = refinement.get("rgb_edge", {})
    tier = _evidence_tier(fr, s)
    mse_basis = "all points" if refinement.get("mse_basis") == "all_finite_input_points" else "bins"
    state_text = {
        "raised_curb": "**Raised curb supported by geometry and a resolved RGB top.** Green marks the RGB support.",
        "boundary_height": ("**Image-supported boundary height.** A raised step is not confirmed. "
                            "Cyan marks the RGB support; the signed height is retained."),
        "unverified": "**Unverified saved fit.** Recompute with `--refine-curb` to check image support.",
    }[tier]
    if refinement.get("selection", {}).get("negative_height_unresolved"):
        state_text += " The negative estimate is within the surface-fit tolerance and does not establish a downward step."
    text = (
        f"**Slice {k}** · {s['side']} candidate · {_depth_description(s)}\n\n"
        f"{state_text}\n\n"
        f"| | |\n|---|---|\n"
        f"| height (sidewalk − road) | **{s['step_cm']:.1f} cm** |\n"
        f"| ramp width (across curb) | {s['fit']['width'] * 100:.0f} cm |\n"
        f"| road slope / curvature | {b[1] * 100:.1f} % / {b[4]:.3f} m⁻¹ |\n"
        f"| sidewalk slope | {b[3] * 100:.1f} % |\n"
        f"| fit RMSE ({mse_basis}) | {np.sqrt(s['fit']['mse']) * 100:.2f} cm |\n"
        f"| points (road / sidewalk) | {n_road} / {len(s['lab']) - n_road} |\n"
    )
    camera_side = s.get("camera_side")
    camera_side_text = (f"{camera_side} of optical centre" if camera_side in ("left", "right")
                        else "unavailable")
    text += f"| Camera side | {camera_side_text} |\n"
    text += f"| road→sidewalk direction | {s['side']} in the image |\n"
    target_depth = s.get("target_depth", np.nan)
    if np.isfinite(target_depth):
        text += f"| depth-band target | {target_depth:.2f} m |\n"
    depth_source = {
        "saved_fitted_anchor": "saved fitted centre",
        "reconstructed_fitted_anchor": "reconstructed from fitted centre and calibration",
        "band_target_fallback": "band target only; actual depth unavailable",
        "unavailable": "unavailable",
    }.get(s.get("depth_source"), "unavailable")
    text += f"| camera depth source | {depth_source} |\n"
    if "slice_along" in s:
        a0, a1 = s["slice_along"]
        source = s.get("slice_width_source", "observed point extent")
        text += f"| slice width (along curb) | **{(a1 - a0) * 100:.1f} cm** · {source} |\n"
    if "ribbon_along" in s:
        a0, a1 = s["ribbon_along"]
        text += (f"| displayed ribbon width | {(a1 - a0) * 100:.1f} cm · "
                 f"{s.get('ribbon_width_source', 'custom display width')} |\n")
    if refinement.get("method") == "interior_surface_lines":
        text += (
            f"| surface reference | interior road / sidewalk |\n"
            f"| interior support (road / sidewalk) | {refinement['road_support_count']} / "
            f"{refinement['sidewalk_support_count']} |\n"
            f"| road support RMSE | {refinement['road_residual_rmse_m'] * 100:.2f} cm |\n"
            f"| sidewalk support RMSE | {refinement['sidewalk_residual_rmse_m'] * 100:.2f} cm |\n"
            f"| near-edge road points excluded | {refinement['road_near_edge_rejected_count']} |\n"
        )
        if "initial_height_cm" in refinement:
            text += f"| initial height | {refinement['initial_height_cm']:.2f} cm |\n"
        if "geometry_height_cm" in refinement:
            text += f"| interior fit height | {refinement['geometry_height_cm']:.2f} cm |\n"
    if edge:
        state = {"raised_curb": "resolved top", "boundary_height": "boundary supported",
                 "unverified": "unverified"}[tier]
        text += (
            f"| RGB evidence | {state}: {edge.get('reason', 'not recorded').replace('_', ' ')} |\n"
            f"| RGB top adjustment | {edge.get('delta_height_m', 0.0) * 100:+.2f} cm |\n"
        )
        if "peak_contrast" in edge:
            text += f"| RGB peak contrast | {edge['peak_contrast']:.3f} |\n"
        if "coherent_fraction" in edge:
            text += f"| RGB edge support | {edge['coherent_fraction'] * 100:.0f}% of samples |\n"
        if "distinct_pixel_count" in edge:
            text += f"| distinct RGB support pixels | {edge['distinct_pixel_count']} |\n"
        if edge.get("rgb_support_extended"):
            text += ("| RGB support region | extended image neighborhood; boundary evidence only |\n"
                     "| depth visibility check | station and physical slice; extension depth unverified |\n")
    return text


