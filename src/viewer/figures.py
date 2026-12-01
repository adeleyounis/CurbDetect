"""
Colours and the 2D figures of the curb viewer (plotly) + the slice readout (markdown).
All functions take a viewer_data.Frame and a slice index; none of them touch the GUI.

    photo_figure          camera image with the overlay layers (PHOTO_LAYERS)
    slice_view_box        pixel window around a slice, for "zoom to slice"
    cross_section_figure  the slice's points across the curb, bin medians, fit and ramp
    heights_figure        step height per slice vs distance, per curb side
    readout               the numbers table for the selected slice
"""
import matplotlib
import numpy as np
import plotly.graph_objects as go
from slice_computation import quality

# ----------------------------------------------------------------------------- colours
ROAD_RGB = np.array([70, 110, 200])          # road points
SIDE_RGB = np.array([215, 90, 80])           # sidewalk points
SIDE_COLOR = {"left": (0, 160, 255), "right": (255, 120, 0), "unknown": (160, 160, 160)}
SELECTED = (235, 0, 210)                     # selected slice (magenta)
STEP_COLOR = (230, 30, 30)                   # model step (red)
RAMP_COLOR = (0, 165, 80)                    # ramp width (green)
EXT_COLOR = (90, 90, 90)                     # fits extended to the curb centre (grey)

HEIGHT_RANGE = (-0.03, 0.22)                 # m, colour scale for "height above road"
HEIGHT_CMAP = matplotlib.colormaps["viridis"]

PHOTO_LAYERS = ("Profiles", "Curb edges", "Slice points", "Centres", "Height / ramp markers")
PHOTO_LAYERS_ON = {"Profiles", "Curb edges", "Slice points", "Height / ramp markers"}   # defaults


def hexc(rgb):
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb)


def rgba(rgb, a):
    return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{a})"


def label_colors(lab, road_id, scale=1.0):
    c = np.where((lab == road_id)[:, None], ROAD_RGB, SIDE_RGB) * scale
    return np.clip(c, 0, 255).astype(np.uint8)


def height_colors(h):
    t = (np.clip(h, *HEIGHT_RANGE) - HEIGHT_RANGE[0]) / (HEIGHT_RANGE[1] - HEIGHT_RANGE[0])
    return (HEIGHT_CMAP(t)[:, :3] * 255).astype(np.uint8)


# ----------------------------------------------------------------------------- photo
def _ok(uv):
    return uv[np.isfinite(uv).all(1)]


def _lines(uvs, color, width, dash=None):
    """Several pixel polylines as one plotly trace (None-separated)."""
    xs, ys = [], []
    for uv in uvs:
        uv = _ok(uv)
        if len(uv) > 1:
            xs += uv[:, 0].tolist() + [None]
            ys += uv[:, 1].tolist() + [None]
    return go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                      line=dict(color=color, width=width, dash=dash))


def _label(fig, uv, text, color, ax, ay):
    if np.isfinite(uv).all():
        fig.add_annotation(x=uv[0], y=uv[1], text=text, showarrow=True, arrowhead=0, ax=ax, ay=ay,
                           font=dict(color="white", size=12), bgcolor=rgba(color, 0.88))


def photo_figure(fr, sel, visible, layers, view):
    """layers: names from PHOTO_LAYERS to draw (empty = clean image).
    view: (x0, x1, y0, y1, rev) pixel window; bumping rev makes plotly apply it (axis uirevision)."""
    fig = go.Figure(go.Image(source=fr.image_b64(), hoverinfo="x+y"))
    s = fr.slices[sel]
    others = {side: [k for k in visible if k != sel and fr.slices[k]["side"] == side] for side in SIDE_COLOR}

    if "Slice points" in layers:
        uv = s["uv_pts"]
        ok = np.isfinite(uv).all(1)
        cols = label_colors(s["lab"][ok], fr.road_id)
        fig.add_trace(go.Scattergl(x=uv[ok, 0], y=uv[ok, 1], mode="markers", hoverinfo="skip", showlegend=False,
                                   marker=dict(size=2, color=[hexc(c) for c in cols], opacity=0.7)))
    for name, key, width, sel_width in (("Profiles", "uv_curve", 2, 3), ("Curb edges", "uv_edges", 3, 4)):
        if name not in layers:
            continue
        for side, ks in others.items():
            if ks:
                uvs = [fr.slices[k][key] for k in ks] if key == "uv_curve" else \
                      [e for k in ks for e in fr.slices[k][key]]
                fig.add_trace(_lines(uvs, hexc(SIDE_COLOR[side]), width))
        fig.add_trace(_lines([s[key]] if key == "uv_curve" else s[key], hexc(SELECTED), sel_width))
    if "Height / ramp markers" in layers:
        fig.add_trace(_lines(s["uv_dim_ext"], hexc(EXT_COLOR), 1.5, dash="dot"))
        fig.add_trace(_lines([s["uv_dim_ramp"]], hexc(RAMP_COLOR), 3))
        fig.add_trace(_lines([s["uv_dim_step"]], hexc(STEP_COLOR), 3))
        _label(fig, s["uv_dim_step"][1], f"step {s['step_cm']:.1f} cm", STEP_COLOR, 0, -28)
        ramp = _ok(s["uv_dim_ramp"])
        if len(ramp) == 2:
            _label(fig, ramp.mean(0), f"ramp {s['ramp_width_cm']:.0f} cm", RAMP_COLOR, 0, 28)
    if "Centres" in layers:
        ks = [k for k in visible if np.isfinite(fr.slices[k]["uv_center"]).all()]
        a = np.array([fr.slices[k]["uv_center"] for k in ks]).reshape(-1, 2)
        fig.add_trace(go.Scatter(
            x=a[:, 0], y=a[:, 1], mode="markers", showlegend=False, hoverinfo="text",
            text=[fr.describe(k) for k in ks],
            marker=dict(size=[12 if k == sel else 8 for k in ks], line=dict(color="black", width=1),
                        color=[hexc(SELECTED if k == sel else SIDE_COLOR[fr.slices[k]["side"]]) for k in ks])))

    x0, x1, y0, y1, rev = view
    axis = dict(autorange=False, uirevision=f"view{rev}", showgrid=False, zeroline=False,
                showticklabels=False, constrain="domain")
    fig.update_xaxes(range=[x0, x1], **axis)
    fig.update_yaxes(range=[y1, y0], scaleanchor="x", **axis)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), dragmode="pan", plot_bgcolor="#222",
                      hovermode="closest", showlegend=False)
    return fig


def slice_view_box(fr, k, pad=40):
    """Pixel window (x0, x1, y0, y1) around slice k's points and curb edges."""
    s = fr.slices[k]
    pts = np.vstack([_ok(s["uv_pts"])] + [_ok(e) for e in s["uv_edges"]])
    if not len(pts):
        return 0, fr.W, 0, fr.H
    lo = np.maximum(pts.min(0) - pad, 0)
    hi = np.minimum(pts.max(0) + pad, [fr.W, fr.H])
    return lo[0], hi[0], lo[1], hi[1]


# ----------------------------------------------------------------------------- side panel
def cross_section_figure(fr, k):
    s = fr.slices[k]
    road = s["lab"] == fr.road_id
    fig = go.Figure()
    for mask, name, rgb in ((road, "road", ROAD_RGB), (~road, "sidewalk", SIDE_RGB)):
        fig.add_trace(go.Scattergl(x=s["s"][mask] * 100, y=s["z"][mask] * 100, mode="markers", name=name,
                                   marker=dict(size=3, color=hexc(rgb), opacity=0.35)))
    fig.add_trace(go.Scatter(x=s["bins"][:, 0] * 100, y=s["bins"][:, 1] * 100, mode="lines",
                             name="bin median", line=dict(color="black", width=2)))
    fig.add_trace(go.Scatter(x=s["curve_s"] * 100, y=s["curve_xyz"][:, 2] * 100, mode="lines",
                             name="fit", line=dict(color=hexc(SELECTED), width=3)))
    c, w = s["fit"]["c"] * 100, s["fit"]["width"] * 100
    fig.add_vrect(x0=c - w / 2, x1=c + w / 2, fillcolor=hexc(SELECTED), opacity=0.12, line_width=0)

    fig.update_layout(
        title=dict(text=f"slice {k} · {s['side']} curb · step {s['step_cm']:.1f} cm · ramp {s['ramp_width_cm']:.0f} cm",
                   font=dict(size=13)),
        xaxis_title="across curb s (cm), road → sidewalk", yaxis_title="world z (cm)",
        margin=dict(l=50, r=10, t=35, b=40), legend=dict(orientation="h", y=-0.25, font=dict(size=10)),
        plot_bgcolor="white")
    # explicit x range every time: the browser otherwise keeps a previous "reversed" state.
    # Left curbs are flipped so the plot reads like the photo.
    lo, hi = s["s"].min() * 100 - 5, s["s"].max() * 100 + 5
    fig.update_xaxes(range=[hi, lo] if s["side"] == "left" else [lo, hi], autorange=False, gridcolor="#eee")
    fig.update_yaxes(gridcolor="#eee")
    return fig


def heights_figure(fr, sel, visible):
    fig = go.Figure()
    for side in ("left", "right", "unknown"):
        ks = [k for k in fr.order[side] if k in visible]
        if not ks:
            continue
        fig.add_trace(go.Scatter(x=[fr.slices[k]["cam_depth"] for k in ks], y=[fr.slices[k]["step_cm"] for k in ks],
                                 mode="markers+lines+text", name=side, text=[str(k) for k in ks],
                                 textposition="top center", line=dict(width=1.5),
                                 marker=dict(size=9, color=hexc(SIDE_COLOR[side]))))
    s = fr.slices[sel]
    fig.add_trace(go.Scatter(x=[s["cam_depth"]], y=[s["step_cm"]], mode="markers", name="selected",
                             marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color=hexc(SELECTED), width=3))))
    fig.update_layout(xaxis_title="distance from camera (m)", yaxis_title="step height (cm)",
                      margin=dict(l=50, r=10, t=10, b=40), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.35, font=dict(size=10)))
    fig.update_xaxes(gridcolor="#eee")
    fig.update_yaxes(gridcolor="#eee")
    return fig


def readout(fr, k):
    s = fr.slices[k]
    n_road = int((s["lab"] == fr.road_id).sum())
    return (
        f"**Slice {k}** · {s['side']} curb · {s['cam_depth']:.1f} m from the camera\n\n"
        f"| | |\n|---|---|\n"
        f"| **step height** | **{s['step_cm']:.1f} cm** |\n"
        f"| ramp width (across curb) | {s['ramp_width_cm']:.0f} cm |\n"
        f"| road slope / curvature | {s['road_slope'] * 100:.1f} % / {s['road_curvature']:.3f} m⁻¹ |\n"
        f"| sidewalk slope | {s['sidewalk_slope'] * 100:.1f} % |\n"
        f"| fit RMSE (bins) | {s['fit_rmse_cm']:.2f} cm |\n"
        f"| points (road / sidewalk) | {n_road} / {len(s['lab']) - n_road} |\n"
        f"| points (road / sidewalk) | {n_road} / {len(s['lab']) - n_road} |\n"
        f"| quality flags | {', '.join(quality.flags(s)) or 'none'} |\n"
    )