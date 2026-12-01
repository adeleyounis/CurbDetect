"""
Interactive viewer for one frame's curb slices (the .npz written by results_io.save_frame_results).

    pip install viser plotly
    python curb_viewer.py ../outputs/slices                      # every frame in the folder
    python curb_viewer.py ../outputs/slices/<file>.npz [more.npz]  # specific files
    -> open http://localhost:8080   (with several files, pick one in the "Frame" dropdown)

Controls (click the 3D view first so the page has focus; press ? in the viewer for this list)
  → / ←                    nearer / farther slice on this curb (wraps around at the ends)
  shift + ← / →, [ / ]     previous / next frame (the view follows the car, or stays fixed if locked)
  L                        lock / unlock the camera between frames
  Tab                      jump to the other curb (same distance from the camera)
  O / Z                    photo: overlay on-off / zoom to the selected slice and back to the full image
  F / C / Home             focus selected slice / view from camera / re-centre on this frame
  Esc                      clear the picked point (or close the help window)
  click an orb or ribbon   select that slice
  shift + click            pick any LiDAR point in 3D -> marked in 3D and in the photo, with its height above road
  mouse / WASD / QE / ↑↓   move the 3D camera (viser defaults)

3D view
  * points are coloured by height above the local road surface (or by road/sidewalk label),
  * each slice has a "curb ribbon": its fitted profile extruded along the curb, with the bottom
    and top edges drawn as thin lines. Its default width matches that slice's saved fitting
    width; older files fall back to their observed point extent. "Curb ribbons" also offers
    point coverage or a custom display width,
  * the same ribbons and edges are drawn on the photo, so you can match 3D and image.

The side panel is docked on the right (drag its edge to resize; --panel-width sets the start width).

Coordinates: the 3D scene is world XYZ shifted by a local origin (the slices' mean), in metres.
"Vertical exaggeration" only scales the 3D view; numbers in the panels are always true values.
"""
import argparse
import base64
import errno
import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import matplotlib
import numpy as np
import plotly.graph_objects as go
import viser
import viser.transforms as vtf
from PIL import Image
from scipy.spatial import cKDTree

import analyze_boundary
import results_io

# ----------------------------------------------------------------------------- colours
ROAD_RGB = np.array([70, 110, 200])
SIDE_RGB = np.array([215, 90, 80])
SIDE_COLOR = {"left": (0, 160, 255), "right": (255, 120, 0), "unknown": (160, 160, 160)}
SELECTED = (235, 0, 210)      # magenta
PICK = (60, 255, 60)          # picked point
SIDE_ORDER = ("left", "right", "unknown")   # curb order in the slice list; Tab walks through the non-empty ones
STEP_COLOR = (230, 30, 30)    # the step: road fit -> sidewalk fit at the curb centre (red)

HEIGHT_RANGE = (-0.03, 0.22)  # m, colour scale for "height above road"
HEIGHT_CMAP = matplotlib.colormaps["viridis"]

RIBBON_LENGTH = 1.0           # m along the curb, used only for the optional custom display
RIBBON_MARGIN = 0.4           # m of road / sidewalk shown each side of the ramp (adjustable)
RIBBON_MODES = {"Fitted slice": "slice", "Point coverage": "points", "Custom width": "custom"}
PROFILE_THICKNESS = 2         # screen pixels, independent of 3D point size
SELECTED_PROFILE_THICKNESS = 3
EDGE_THICKNESS = 2
SELECTED_EDGE_THICKNESS = 3
ORB_FACTOR = 0.65             # curb-centre orb radius = ORB_FACTOR x point size
ORB_MIN_RADIUS = 0.01         # m; the ribbon is also clickable
LIFT = np.array([0, 0, 0.02])  # 3D only: draw ribbons/lines 2 cm above the points so they aren't hidden


def hexc(rgb):
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb)


def label_colors(lab, road_id, scale=1.0):
    c = np.where((lab == road_id)[:, None], ROAD_RGB, SIDE_RGB) * scale
    return np.clip(c, 0, 255).astype(np.uint8)


def height_colors(h):
    t = (np.clip(h, *HEIGHT_RANGE) - HEIGHT_RANGE[0]) / (HEIGHT_RANGE[1] - HEIGHT_RANGE[0])
    return (HEIGHT_CMAP(t)[:, :3] * 255).astype(np.uint8)


def _point_along_extent(s):
    """Full observed support along the curb, relative to the saved fit station."""
    nrm = np.asarray(s["normal"], float)
    tangent = np.array([-nrm[1], nrm[0]])
    along = (np.asarray(s["xyz"], float)[:, :2] - np.asarray(s["mean"], float)) @ tangent
    along = along[np.isfinite(along)]
    return (float(along.min()), float(along.max())) if len(along) else (0.0, 0.0)


def _slice_along_extent(s, fit_config):
    """Prefer per-slice fitting width; legacy files reveal only observed coverage."""
    for config in (s.get("refinement", {}), s.get("fit_config", {}), fit_config):
        if not isinstance(config, dict):
            continue
        try:
            half_width = float(config.get("slice_half_width_m"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(half_width) and half_width > 0:
            return (-half_width, half_width), "saved fitting width"
    return _point_along_extent(s), "observed point extent"


def _has_actual_depth(s):
    return (s.get("depth_source") in ("saved_fitted_anchor", "reconstructed_fitted_anchor")
            and np.isfinite(s.get("depth", np.nan)))


def _depth_description(s, *, compact=False):
    depth = s.get("depth", np.nan)
    if _has_actual_depth(s):
        return f"actual {depth:.1f} m" if compact else f"fitted camera depth {depth:.1f} m"
    if s.get("depth_source") == "band_target_fallback" and np.isfinite(depth):
        return (f"target {depth:.1f} m" if compact else
                f"band target {depth:.1f} m (actual camera depth unavailable)")
    return "depth unavailable"


# ----------------------------------------------------------------------------- data
class Frame:
    """Everything the viewer needs, pre-computed once."""

    def __init__(self, npz_path):
        self.path = Path(npz_path)
        self.meta, self.slices = results_io.load_frame_results(self.path)
        m = self.meta
        try:
            self.fit_config = json.loads(str(m.get("fit_config_json", "{}")))
        except (TypeError, ValueError):
            self.fit_config = {}
        self.road_id = int(m["road_id"])
        self.c2w = np.asarray(m["cam_to_world"], float)
        self.P = np.asarray(m["proj_matrix"], float)
        self.K = len(self.slices)
        if self.K == 0:
            raise SystemExit("No slices in this file.")

        img_path = Path(str(m["image_path"]))
        if img_path.exists():
            self.img = np.asarray(Image.open(img_path).convert("RGB"))
        else:
            print(f"WARNING: image not found at {img_path}; using a blank image")
            self.img = np.full((376, 1408, 3), 40, np.uint8)
        self.H, self.W = self.img.shape[:2]
        self._img_b64 = {}

        anchors = np.array([s["anchor_3d"] for s in self.slices])
        self.center = np.r_[anchors[:, :2].mean(0), np.median(anchors[:, 2])]  # middle of this frame's slices
        # 3D coordinates are world - origin. The viewer replaces this with one origin shared by all
        # frames of the same drive, so the camera does not jump when switching frames.
        self.origin = self.center.copy()

        self.ribbon_length, self.ribbon_margin = RIBBON_LENGTH, RIBBON_MARGIN
        self.ribbon_mode = "slice"

        self.ctx_xyz = np.asarray(m["context_xyz"], float)
        self.ctx_lab = np.asarray(m["context_lab"])
        self._build_road_level()
        self.ctx_h = self.height_above_road(self.ctx_xyz)

        for s in self.slices:
            s["h"] = self.height_above_road(s["xyz"])
            s["uv_pts"] = self.to_uv(s["xyz"])
            s["uv_curve"] = self.to_uv(s["curve_xyz"])
            s["uv_anchor"] = self.to_uv(s["anchor_3d"][None])[0]
            self._build_step_marker(s)
            self._build_ribbon(s)

        # Stepping order: the slices of each curb, nearest to the camera first (fitted depth; ties by index).
        # `sequence` is the same order for all curbs together: left, then right, then unknown.
        def depth_key(k):
            d = self.slices[k].get("depth", np.nan)
            return (d if np.isfinite(d) else np.inf, k)
        self.order = {side: sorted((k for k, s in enumerate(self.slices) if s["side"] == side), key=depth_key)
                      for side in SIDE_ORDER}
        self.sequence = [k for side in SIDE_ORDER for k in self.order[side]]

    # --- geometry helpers
    def local(self, xyz):
        return np.asarray(xyz, float) - self.origin

    def to_uv(self, xyz):
        return results_io._to_image(np.asarray(xyz, float), self.c2w, self.P)

    def _build_road_level(self, cell=1.0, k=6):
        """Road surface height: median z of road points per 1 m cell, IDW-interpolated."""
        road = self.ctx_xyz[self.ctx_lab == self.road_id]
        if len(road) < 10:  # fall back to all context points
            road = self.ctx_xyz
        ij = np.floor(road[:, :2] / cell).astype(np.int64)
        cells, inv = np.unique(ij, axis=0, return_inverse=True)
        inv = inv.ravel()
        order = np.argsort(inv)
        splits = np.split(road[order, 2], np.cumsum(np.bincount(inv))[:-1])
        keep = np.array([len(z) >= 3 for z in splits])
        self._cell_xy = (cells[keep] + 0.5) * cell
        self._cell_z = np.array([np.median(z) for z, ok in zip(splits, keep) if ok])
        self._cell_tree = cKDTree(self._cell_xy)
        self._k = min(k, len(self._cell_xy))

    def road_level(self, xy):
        d, i = self._cell_tree.query(np.atleast_2d(xy), k=self._k)
        d, i = np.atleast_2d(d).reshape(len(xy), -1), np.atleast_2d(i).reshape(len(xy), -1)
        w = 1.0 / np.maximum(d, 0.05) ** 2
        return (w * self._cell_z[i]).sum(1) / w.sum(1)

    def height_above_road(self, xyz):
        xyz = np.atleast_2d(xyz)
        return xyz[:, 2] - self.road_level(xyz[:, :2])

    def set_ribbon_params(self, length=None, margin=None, data_extent=None, *, mode=None):
        if length is not None:
            self.ribbon_length = float(length)
        if margin is not None:
            self.ribbon_margin = float(margin)
        # Retain the old Python override while the GUI defaults to saved fit support.
        if data_extent is not None:
            self.ribbon_mode = "points" if data_extent else "custom"
        if mode is not None:
            if mode not in RIBBON_MODES.values():
                raise ValueError("ribbon mode must be slice, points or custom")
            self.ribbon_mode = mode
        for s in self.slices:
            self._build_ribbon(s)

    def _build_step_marker(self, s):
        """The step as a vertical segment at the curb centre c: from the road fit (b) up to the sidewalk
        fit (b + h). Its length is the reported height. beta = [b, road slope, h, sidewalk slope, curvature]."""
        c, (b, _, h, _, _) = s["fit"]["c"], s["fit"]["beta"]
        nrm = np.asarray(s["normal"], float)
        xy = np.asarray(s["mean"], float) + c * nrm
        s["step_xyz"] = np.array([np.r_[xy, b], np.r_[xy, b + h]])
        s["uv_step"] = self.to_uv(s["step_xyz"])

    def _build_ribbon(self, s, n=40):
        """Fitted profile extruded along the curb.

        Across the curb: the fitted ramp (c +- w/2) plus `ribbon_margin` of road/sidewalk.
        Along the curb: the saved fitting strip by default, the full observed point
        coverage, or an optional custom display width. All use the saved fit station.
        """
        fit = s["fit"]
        c, w, beta = fit["c"], fit["width"], fit["beta"]
        lo = max(c - w / 2 - self.ribbon_margin, s["s"].min())
        hi = min(c + w / 2 + self.ribbon_margin, s["s"].max())
        # Include both transition limits so the ribbon preserves its corners. For a vertical
        # step, evaluate just below c for the road and at c for the sidewalk.
        kinks = (np.array([np.nextafter(c, -np.inf), c]) if w == 0
                 else np.array([c - w / 2, c + w / 2]))
        ss = np.unique(np.r_[np.linspace(lo, hi, n), kinks[(kinks > lo) & (kinks < hi)]])
        n = len(ss)
        zz = analyze_boundary.design_matrix(ss, c, w) @ beta
        nrm = np.asarray(s["normal"], float)
        tan = np.array([-nrm[1], nrm[0]])
        support, source = _slice_along_extent(s, self.fit_config)
        s["slice_along"], s["slice_width_source"] = support, source
        if self.ribbon_mode == "slice":
            (a0, a1), display_source = support, source
        elif self.ribbon_mode == "points":
            (a0, a1), display_source = _point_along_extent(s), "observed point extent"
        else:
            a0, a1 = -self.ribbon_length / 2, self.ribbon_length / 2
            display_source = "custom display width"
        s["ribbon_along"] = (a0, a1)
        s["ribbon_width_source"] = display_source
        base = np.asarray(s["mean"], float) + ss[:, None] * nrm
        A = np.column_stack((base + a0 * tan, zz))
        B = np.column_stack((base + a1 * tan, zz))
        s["ribbon_verts"] = np.vstack((A, B))
        f = [(i, i + 1, n + i) for i in range(n - 1)] + [(i + 1, n + i + 1, n + i) for i in range(n - 1)]
        s["ribbon_faces"] = np.array(f, np.uint32)
        # curb edges (bottom and top of the ramp), as 3D segments along the curb
        edges = []
        for se in kinks:
            z = analyze_boundary.design_matrix(np.array([se]), c, w) @ beta
            p = np.asarray(s["mean"]) + se * nrm
            edges.append(np.array([np.r_[p + a0 * tan, z], np.r_[p + a1 * tan, z]]))
        s["edges_xyz"] = np.array(edges)                             # (2, 2, 3)
        s["uv_ribbon"] = self.to_uv(np.vstack((A, B[::-1])))         # outline polygon
        s["uv_edges"] = [self.to_uv(e) for e in edges]
        s["curb_zone"] = np.abs(s["s"] - c) <= w / 2 + 0.15

    def image_b64(self, dim=False):
        """The photo as a JPEG data URI for plotly. dim=True darkens it slightly so overlays stand out."""
        if dim not in self._img_b64:
            img = (self.img * 0.85).astype(np.uint8) if dim else self.img
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=92)
            self._img_b64[dim] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        return self._img_b64[dim]

    def describe(self, k):
        s = self.slices[k]
        kind = {"raised_curb": "raised", "boundary_height": "boundary", "unverified": "unverified"}
        return (f"{k}  ·  {s['side'][0].upper()}  ·  {s['step_cm']:5.1f} cm  ·  "
                f"{_depth_description(s, compact=True)}  ·  {kind[_evidence_tier(self, s)]}")


def _evidence_tier(fr, s):
    """Interpret recorded evidence without promoting boundary support to a step."""
    refinement = s.get("refinement", {})
    quality = refinement.get("candidate_quality", {})
    edge = refinement.get("rgb_edge", {})
    if quality.get("accepted") is not True:
        return "unverified"
    policy = str(fr.meta.get("acceptance_policy", ""))
    raised_rgb = (edge.get("validated") is True and edge.get("decision") == "accepted"
                  and edge.get("status") == "accepted")
    if policy == "geometry_and_rgb_v2":
        return ("raised_curb" if raised_rgb
                and edge.get("validation_method") == "normal_gradient_profile_v1" else "unverified")
    if (policy != "geometry_and_rgb_balanced_v3"
            or edge.get("validation_method") != "normal_gradient_profile_balanced_v1"
            or edge.get("image_boundary_supported") is not True):
        return "unverified"
    boundary_rgb = (edge.get("decision") == "boundary_supported"
                    and edge.get("status") == "boundary_supported"
                    and edge.get("evidence_tier") == "boundary_only")
    selection = refinement.get("selection", {}).get("evidence_tier")
    if selection == "raised_curb" and raised_rgb and quality.get("step_evidence") is True:
        return "raised_curb"
    if selection == "boundary_height" and (raised_rgb or boundary_rgb):
        return "boundary_height"
    return "unverified"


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


# ----------------------------------------------------------------------------- arrow keys
# viser has no keyboard API and uses the arrow keys for its camera. This snippet (run via an
# <img onerror> in a GUI html element) grabs ←/→ before viser sees them and pings a tiny
# local HTTP endpoint, which steps the selection on the Python side.
KEY_JS = (
    "window.__curbKeyUrl='http://'+location.hostname+':{port}/key?a=';"
    "if(!window.__curbKeys){{window.__curbKeys=1;"
    "const send=a=>fetch(window.__curbKeyUrl+encodeURIComponent(a),{{mode:'no-cors'}}).catch(()=>{{}});"
    "const act=e=>{{"
    "if(e.metaKey||e.ctrlKey||e.altKey)return null;"            # leave browser shortcuts alone (Cmd+[ = back)
    "const k=e.key;"
    "if(k==='ArrowLeft')return e.shiftKey?'frame_prev':'slice_prev';"
    "if(k==='ArrowRight')return e.shiftKey?'frame_next':'slice_next';"
    "if(k==='[')return 'frame_prev';if(k===']')return 'frame_next';"
    "if(k==='Tab'&&!e.shiftKey)return 'side';"
    "if(k==='f'||k==='F')return 'focus';if(k==='c'||k==='C')return 'camera';"
    "if(k==='l'||k==='L')return 'lock';"
    "if(k==='o'||k==='O')return 'overlay';if(k==='z'||k==='Z')return 'zoom';"
    "if(k==='Escape')return 'escape';if(k==='?')return 'help';if(k==='Home')return 'recenter';"
    "return null;}};"
    "const h=e=>{{const t=e.target;"
    "if(t&&(t.tagName==='INPUT'||t.tagName==='TEXTAREA'||t.tagName==='SELECT'||t.isContentEditable))return;"
    "const a=act(e);if(!a)return;"
    "e.stopImmediatePropagation();e.preventDefault();"          # viser never sees these keys
    "if(e.type==='keydown'&&!e.repeat)send(a);}};"
    "window.addEventListener('keydown',h,true);window.addEventListener('keyup',h,true);}}"
)

KEY_HELP = """
| Key | Action |
|---|---|
| **→ / ←** | nearer / farther slice on this curb (loops at the ends) |
| **Shift + ← / →**, **[ / ]** | previous / next frame |
| **L** | lock / unlock the camera between frames (off = follow the car) |
| **Tab** | other curb, at the most similar distance |
| **O** | photo: overlay on / off (off = clean camera image) |
| **Z** | photo: zoom to the selected slice / back to the full image |
| **F** | focus on the selected slice (3D) |
| **C** | view from the car's camera |
| **Home** | re-centre the view on this frame |
| **Esc** | clear the picked point (or close this window) |
| **?** | show / hide this window |
| **Shift + click** | pick a point in 3D (shown in the photo) |
| W A S D / Q E / ↑ ↓ | move / raise / tilt the 3D camera |
| mouse | left-drag orbit · right-drag pan · scroll zoom |
"""


def start_key_server(port, on_action):
    """Bind the keyboard endpoint; port 0 reserves an available port atomically."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            q = parse_qs(urlparse(self.path).query)
            try:
                on_action(q.get("a", [""])[0])
            except Exception as e:  # never let a bad request kill the server
                print("key handler error:", e)
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

        def log_message(self, *args):
            pass

    try:
        srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(
                f"Keyboard-shortcut port {port} is already in use. "
                "Omit --key-port to choose an available port automatically, "
                "or set --key-port to a different port."
            ) from None
        raise
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ----------------------------------------------------------------------------- viewer
class CurbViewer:
    def __init__(self, paths, port=8080, key_port=None, panel_width=520):
        self.paths = [Path(p) for p in paths]
        self._frames = {}                      # cache: index -> Frame (loaded on first view)
        self._origins = {}                     # seq -> shared 3D origin (world coords differ per drive)
        self.frame_i = 0
        self.fr = self._load(0)
        self.help_modal = None
        self.lock = threading.RLock()
        self.key_server = None
        self._closed = False
        self.server = viser.ViserServer(port=port, label="curb viewer")
        try:
            self.server.gui.configure_theme(show_share_button=False)
            # side panel docked on the right; the 3D view fills the rest. Drag its edge to resize.
            self.server.gui.main_panel.dock_right()
            self.server.gui.main_panel.set_width(panel_width)
            self.server.scene.set_up_direction("+z")
            # Viser can move away from the requested port. Reserve an independent
            # free keyboard port instead of guessing a free adjacent port.
            self.key_server = start_key_server(0 if key_port is None else key_port, self.on_key)
            self.key_port = int(self.key_server.server_address[1])
            self.sel = 0
            self.exag = 1.0
            self.pick = None
            self.handles = {}
            self._build_gui()
            self._build_scene()
            self._register_scene_callbacks()
            self.select(self._first_slice())
        except BaseException:
            self.close()
            raise

    # ---------------- frames
    def _load(self, i):
        if i not in self._frames:
            fr = Frame(self.paths[i])
            seq = str(fr.meta["seq"])
            fr.origin = self._origins.setdefault(seq, fr.center)  # first frame of a drive sets its origin
            self._frames[i] = fr
        return self._frames[i]

    def _header(self):
        fr = self.fr
        return (f"**{fr.meta['seq']}** · frame **{int(fr.meta['frame'])}** · {fr.K} slices "
                f"({int(np.isnan(fr.meta['all_heights_cm']).sum())} failed bands)")

    def switch_frame(self, i):
        """Replace the whole scene and all panels with another .npz from the list."""
        with self.lock:
            if i == self.frame_i:
                return
            old = self.fr
            prev = old.slices[self.sel] if 0 <= self.sel < old.K else None
            # remove the old frame's 3D nodes (children first, then the parent frame)
            for key, h in self.handles.items():
                for node in (h.values() if isinstance(h, dict) else [h]):
                    if hasattr(node, "remove"):
                        node.remove()
            self.world.remove()
            self.handles = {}
            self.frame_i = i
            self.fr = self._load(i)
            self.fr.set_ribbon_params(self.rib_len.value, self.rib_margin.value / 100,
                                      mode=RIBBON_MODES[self.rib_mode.value])
            self._build_scene()
            self._set_photo_box(False)         # new photo: show it whole (select() zooms if auto-zoom is on)
            self._fill_slice_dropdown()
            self.header.content = self._header()
            if hasattr(self, "frame_dd") and self.frame_dd.value != self.frame_dd.options[i]:
                self.frame_dd.value = self.frame_dd.options[i]
            same_drive = str(old.meta["seq"]) == str(self.fr.meta["seq"])
            locked = self.lock_cam.value and same_drive
            self.sel = -1
            self.select(self._follow_selection(prev, locked))
            self._set_pick(self.pick)          # picked point is a world position: keep it, re-project it
            clients = self.server.get_clients().values()
            if not same_drive:                 # other drive = other world coordinates: re-centre
                for client in clients:
                    self._reset_camera(client)
            elif not locked:                   # follow the car: move the view by the car's displacement
                delta = (self.fr.c2w[:3, 3] - old.c2w[:3, 3]) * [1, 1, self.exag]
                for client in clients:
                    # read both first: in viser, setting position also shifts look_at
                    pos, look = np.array(client.camera.position), np.array(client.camera.look_at)
                    with client.atomic():
                        client.camera.position = pos + delta
                        client.camera.look_at = look + delta
            # locked: same origin, camera untouched -> the world stays still on screen

    def _follow_selection(self, prev, locked):
        """Which slice to select after a frame change (within the current curb-side filter).

        locked camera  -> the slice closest in world XY to the previous one (same piece of curb)
        following car  -> same curb side, closest camera depth (same place relative to the car)
        """
        vis = self.visible()
        if prev is None:
            return self._first_slice()
        if locked:
            d = [np.linalg.norm(self.fr.slices[k]["anchor_3d"][:2] - prev["anchor_3d"][:2]) for k in vis]
            return vis[int(np.argmin(d))]
        same_side = [k for k in vis if self.fr.slices[k]["side"] == prev["side"]] or vis
        d = [abs(self.fr.slices[k]["depth"] - prev["depth"]) for k in same_side]
        return same_side[int(np.argmin(d))]

    def step_frame(self, d):
        if len(self.paths) > 1:
            self.switch_frame((self.frame_i + d) % len(self.paths))

    # ---------------- slice order: one curb at a time, nearest to farthest
    def _first_slice(self):
        """The nearest slice on the first curb (left, then right) that has any."""
        vis = set(self.visible())
        return next((k for k in self.fr.sequence if k in vis), 0)

    def _fill_slice_dropdown(self):
        """Dropdown entries in stepping order: left curb nearest-first, then right curb nearest-first."""
        self._dd = {self.fr.describe(k): k for k in self.fr.sequence}
        self._switching = True             # ignore the dropdown's on_update while we refill it
        self.slice_dd.options = list(self._dd)
        self._switching = False

    def _on_slice_dropdown(self):
        k = self._dd.get(self.slice_dd.value)
        if self._switching or k is None or k == self.sel:
            return
        if k not in self.visible():        # picked a slice the curb-side filter hides: show both curbs
            self.side_filter.value = "Both"
        self.select(k)

    def step(self, d):
        """+1 / -1: the farther / nearer slice on the same curb, by fitted distance from the camera.
        Loops: past the farthest goes to the nearest, past the nearest to the farthest. (→ is -1, ← is +1.)"""
        vis = set(self.visible())
        seq = [k for k in self.fr.order[self.fr.slices[self.sel]["side"]] if k in vis]
        if self.sel in seq:
            self.select(seq[(seq.index(self.sel) + d) % len(seq)])
        elif seq:
            self.select(seq[0])

    def other_side(self):
        """Tab: the slice on the other curb at the most similar distance. Cycles through the curbs that
        have slices (left -> right -> left); does nothing, and says so, if there is no other curb."""
        fr, here = self.fr, self.fr.slices[self.sel]
        sides = [side for side in SIDE_ORDER if fr.order[side]]
        others = [side for side in sides[sides.index(here["side"]) + 1:] + sides[:sides.index(here["side"])]]
        if not others:
            self.side_note.content = f"*No slices on another curb in this frame (all {here['side']}).*"
            return
        depth = lambda k: fr.slices[k]["depth"]
        target = min(fr.order[others[0]], key=lambda k: (abs(depth(k) - depth(self.sel)), k))
        if self.side_filter.value != "Both":
            self.side_filter.value = "Both"   # otherwise the other curb would stay hidden
        self.select(target)

    def toggle_help(self, force_close=False):
        if self.help_modal is not None and not self.help_modal.closed:
            self.help_modal.close()
            self.help_modal = None
            return True
        if force_close:
            return False
        with self.server.gui.add_modal("Keyboard shortcuts") as modal:
            self.server.gui.add_markdown(KEY_HELP)
            self.server.gui.add_button("Close").on_click(lambda _: self.toggle_help(force_close=True))
        self.help_modal = modal
        return True

    def on_key(self, action):
        """Actions sent by the in-page key listener (see KEY_JS)."""
        clients = list(self.server.get_clients().values())
        if action in ("slice_prev", "slice_next"):
            # list order is nearest first (step(+1) = farther): → walks toward the camera, ← away from it
            self.step(1 if action == "slice_prev" else -1)
        elif action in ("frame_prev", "frame_next"):
            self.step_frame(-1 if action == "frame_prev" else 1)
        elif action == "side":
            self.other_side()
        elif action == "focus":
            for c in clients:
                self._focus(c)
        elif action == "camera":
            for c in clients:
                self._view_from_camera(c)
        elif action == "recenter":
            for c in clients:
                self._reset_camera(c)
        elif action == "escape":
            if not self.toggle_help(force_close=True):
                self._set_pick(None)
        elif action == "help":
            self.toggle_help()
        elif action == "lock":
            self.lock_cam.value = not self.lock_cam.value
        elif action == "overlay":
            self.photo_overlay.value = not self.photo_overlay.value      # its on_update re-renders the photo
        elif action == "zoom":
            self.set_photo_view(not self.photo_zoomed)

    def visible(self):
        f = self.side_filter.value.lower()
        ks = [k for k, s in enumerate(self.fr.slices) if f == "both" or s["side"] == f]
        return ks or list(range(self.fr.K))

    # ---------------- GUI
    def _build_gui(self):
        g, fr = self.server.gui, self.fr
        self._switching = False

        # top of the side panel: which slice (curb side + slice), then its cross-section (title = slice · curb ·
        # step), then the fit statistics. Everything else follows.
        with g.add_folder("Slice"):
            self.side_filter = g.add_dropdown("Curb side", ["Both", "Left", "Right"])
            self._dd = {fr.describe(k): k for k in fr.sequence}
            self.slice_dd = g.add_dropdown("Slice", list(self._dd),
                                           hint="left curb then right curb, each nearest first: slice · side · height · "
                                                "actual camera depth (target-only fallback is labelled)")
            g.add_html(
                '<div style="font-size:12px;opacity:.7;padding:2px 0 4px">'
                '<b>→ / ←</b> nearer / farther slice · <b>Tab</b> other curb · <b>shift+← / →</b> frame · <b>L</b> lock camera · <b>O</b> photo overlay · <b>Z</b> photo zoom · '
                '<b>?</b> all shortcuts (click the 3D view first)</div>'
                f'<img src="/__curb_keys_{self.key_port}.png" style="display:none" '
                f'onerror="{KEY_JS.format(port=self.key_port)}">'
            )
            self.side_note = g.add_markdown("")
            self.pick_info = g.add_markdown("")

        self.xsec = g.add_plotly(go.Figure(), aspect=0.65)      # height / width, as in the PR 2 viewer
        with g.add_folder("Fit statistics", expand_by_default=False):
            self.info = g.add_markdown("")

        if len(self.paths) > 1:
            self.frame_dd = g.add_dropdown("Frame", [frame_label(p) for p in self.paths],
                                           hint=f"{len(self.paths)} files; each is loaded the first time you open it")
            self.frame_dd.on_update(lambda _: self.switch_frame(self.frame_dd.options.index(self.frame_dd.value)))
            # (switch_frame returns early when the index is already current, so setting it from keys is safe)
        self.header = g.add_markdown(self._header())

        self._build_photo_panel()

        with g.add_folder("RGB edge evidence", expand_by_default=False):
            self.rgb_plot = g.add_plotly(go.Figure(), aspect=2.0)

        with g.add_folder("Heights by fitted depth", expand_by_default=False):
            self.hplot = g.add_plotly(go.Figure(), aspect=2.0)

        with g.add_folder("3D display"):
            self.color_mode = g.add_dropdown("Colour points by", ["Height above road", "Road / sidewalk"])
            g.add_markdown(f"<small>height colours: dark purple ≤ {HEIGHT_RANGE[0] * 100:.0f} cm → "
                           f"green → yellow ≥ {HEIGHT_RANGE[1] * 100:.0f} cm</small>")
            self.exag_slider = g.add_slider("Vertical exaggeration", 1.0, 10.0, 0.5, 3.0,
                                            hint="Scales heights in the 3D view only")
            self.pt_size = g.add_slider("Point size (cm)", 0.5, 4.0, 0.5, 1.0)
            self.show_ctx = g.add_checkbox("LiDAR context", True)
            self.show_all_pts = g.add_checkbox("Points of all slices", False)
            self.show_labels = g.add_checkbox("Height labels", True)
            self.show_step = g.add_checkbox("Step marker", True, hint="Red vertical line: the selected slice's step")
            self.show_cam = g.add_checkbox("Camera position", True)
            self.lock_cam = g.add_checkbox("Lock camera between frames", False,
                                           hint="Off: the view follows the car when you change frame. "
                                                "On: the view stays fixed in the world, to compare one piece "
                                                "of curb across frames. Key: L")
            self.btn_focus = g.add_button("Focus on selected slice")
            self.btn_cam = g.add_button("View from camera", hint="Looks through the camera (resets exaggeration to 1)")
            self.btn_clear = g.add_button("Clear picked point")
            self.btn_recenter = g.add_button("Re-centre on this frame")
            self.btn_help = g.add_button("Keyboard shortcuts (?)")

        with g.add_folder("Curb ribbons"):
            self.show_ribbons = g.add_checkbox("Show ribbons", True)
            self.rib_mode = g.add_dropdown("Along-curb extent", list(RIBBON_MODES),
                                           hint="Fitted slice uses each slice's saved width; older files use "
                                                "observed point coverage. Custom width changes only the display.")
            self.rib_len = g.add_slider("Custom width (m)", 0.2, 6.0, 0.1, RIBBON_LENGTH)
            self.rib_len.disabled = True
            self.rib_margin = g.add_slider("Road/sidewalk margin (cm)", 0, 150, 5, RIBBON_MARGIN * 100,
                                           hint="How much flat road and sidewalk to show each side of the ramp")

        self.side_filter.on_update(lambda _: self.select(self.sel if self.sel in self.visible() else self._first_slice()))
        self.slice_dd.on_update(lambda _: self._on_slice_dropdown())
        self.exag_slider.on_update(lambda _: self._set_exag(self.exag_slider.value))
        self.color_mode.on_update(lambda _: self._recolor())
        self.pt_size.on_update(lambda _: self._refresh_scene())
        self.show_step.on_update(lambda _: self._update_step_marker())
        for cb in (self.show_ctx, self.show_all_pts, self.show_ribbons, self.show_labels, self.show_cam):
            cb.on_update(lambda _: self._refresh_scene())
        for ctl in (self.rib_len, self.rib_margin, self.rib_mode):
            ctl.on_update(lambda _: self._rebuild_ribbons())
        self.btn_focus.on_click(lambda ev: self._focus(ev.client))
        self.btn_cam.on_click(lambda ev: self._view_from_camera(ev.client))
        self.btn_clear.on_click(lambda _: self._set_pick(None))
        self.btn_recenter.on_click(lambda ev: self._reset_camera(ev.client))
        self.btn_help.on_click(lambda _: self.toggle_help())

    # ---------------- 3D scene
    def _colors(self, which):
        fr = self.fr
        by_h = self.color_mode.value.startswith("Height")
        if which == "ctx":
            return height_colors(fr.ctx_h) if by_h else label_colors(fr.ctx_lab, fr.road_id, 0.8)
        s = fr.slices[which]
        return height_colors(s["h"]) if by_h else label_colors(s["lab"], fr.road_id, 1.1)

    def _build_scene(self):
        sc, fr = self.server.scene, self.fr
        self.world = sc.add_frame("/world", show_axes=False)
        ps = self.pt_size.value / 100
        pc_kw = dict(point_shape="circle", point_shading="gradient", precision="float32")

        self.handles["ctx"] = sc.add_point_cloud("/world/context", fr.local(fr.ctx_xyz), self._colors("ctx"),
                                                 point_size=ps * 0.8, **pc_kw)
        for k, s in enumerate(fr.slices):
            col = SIDE_COLOR[s["side"]]
            pts = sc.add_point_cloud(f"/world/slice_{k}/points", fr.local(s["xyz"]), self._colors(k),
                                     point_size=ps, visible=False, **pc_kw)
            curve = fr.local(s["curve_xyz"]) + LIFT
            prof = sc.add_line_segments(f"/world/slice_{k}/profile", np.stack([curve[:-1], curve[1:]], 1),
                                        col, thickness=PROFILE_THICKNESS, thickness_units="screen")
            anchor = sc.add_icosphere(f"/world/slice_{k}/anchor", radius=1.0, color=col,
                                      position=fr.local(s["anchor_3d"]))  # scaled in _refresh_scene
            anchor.on_click(lambda _, k=k: self.select(k))
            lab = sc.add_label(f"/world/slice_{k}/label", f"{k}: {s['step_cm']:.1f} cm",
                               position=fr.local(s["anchor_3d"]) + [0, 0, 0.3], anchor="bottom-center")
            self.handles[k] = dict(points=pts, profile=prof, anchor=anchor, label=lab, n_seg=len(curve) - 1)
            self._add_ribbon(k)

        self.handles["pick"] = sc.add_icosphere("/world/pick", radius=1.0, color=PICK, visible=False)

        # camera position only (wireframe frustum, no image)
        self.cam_fov = 2 * np.arctan2(fr.H / 2, fr.P[1, 1])
        self.cam_wxyz = vtf.SO3.from_matrix(fr.c2w[:3, :3]).wxyz
        self.cam_pos = fr.local(fr.c2w[:3, 3])
        self.handles["cam"] = sc.add_camera_frustum(
            "/camera", fov=self.cam_fov, aspect=fr.W / fr.H, scale=0.4, wxyz=self.cam_wxyz,
            position=self.cam_pos, color=(30, 30, 30), thickness=1, thickness_units="screen")

        self._set_exag(self.exag_slider.value)

    def _register_scene_callbacks(self):
        """Registered once; they always act on the current frame (self.fr)."""
        @self.server.scene.on_click(modifier="shift")
        def _(ev):
            self._pick_from_ray(np.asarray(ev.ray_origin), np.asarray(ev.ray_direction))

        self.server.on_client_connect(self._reset_camera)

    def _reset_camera(self, client):
        """Start view: behind and above the car, looking at the slices."""
        back = self.fr.c2w[:3, 2].copy()
        back[2] = 0
        back /= np.linalg.norm(back) + 1e-9
        target = self.fr.local(self.fr.center) * [1, 1, self.exag]
        with client.atomic():
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.position = self.cam_pos * [1, 1, self.exag] - 6 * back + np.array([0, 0, 6.0])
            client.camera.look_at = target

    def _update_step_marker(self):
        """Red vertical line for the selected slice's step (recreated on each selection; a dict so that
        switch_frame's cleanup removes it with the other handles)."""
        for node in self.handles.pop("step", {}).values():
            node.remove()
        if not self.show_step.value:
            return
        p = self.fr.local(self.fr.slices[self.sel]["step_xyz"]) + LIFT
        self.handles["step"] = dict(line=self.server.scene.add_line_segments(
            "/world/step", p[None], STEP_COLOR, thickness=7, thickness_units="screen"))

    def _set_exag(self, e):
        with self.lock:
            self.exag = float(e)
            self.world.scale = (1.0, 1.0, self.exag)
            self.handles["cam"].position = self.cam_pos * [1, 1, self.exag]
            self._scale_orbs()

    def _orb_scale(self, factor=1.0):
        r = max(ORB_FACTOR * self.pt_size.value / 100, ORB_MIN_RADIUS) * factor
        return (r, r, r / self.exag)  # undo the vertical exaggeration so orbs stay round

    def _scale_orbs(self):
        for k in range(self.fr.K):
            self.handles[k]["anchor"].scale = self._orb_scale()
        self.handles["pick"].scale = self._orb_scale(1.2)

    def _add_ribbon(self, k):
        """(Re)create slice k's ribbon mesh and curb-edge lines from the Frame's current geometry."""
        sc, s, h = self.server.scene, self.fr.slices[k], self.handles[k]
        for key in ("ribbon", "edges"):
            if key in h:
                h[key].remove()
        col = SIDE_COLOR[s["side"]]
        h["ribbon"] = sc.add_mesh_simple(f"/world/slice_{k}/ribbon", self.fr.local(s["ribbon_verts"]) + LIFT,
                                         s["ribbon_faces"], color=col, opacity=0.35, side="double")
        h["ribbon"].on_click(lambda _, k=k: self.select(k))
        h["edges"] = sc.add_line_segments(f"/world/slice_{k}/edges", self.fr.local(s["edges_xyz"]) + LIFT, col,
                                          thickness=EDGE_THICKNESS, thickness_units="screen")

    def _rebuild_ribbons(self):
        with self.lock:
            self.rib_len.disabled = self.rib_mode.value != "Custom width"
            self.fr.set_ribbon_params(self.rib_len.value, self.rib_margin.value / 100,
                                      mode=RIBBON_MODES[self.rib_mode.value])
            for k in range(self.fr.K):
                self._add_ribbon(k)
            self._refresh_scene()
            self._render_photo()
            self.info.content = readout(self.fr, self.sel)

    def _recolor(self):
        with self.lock:
            self.handles["ctx"].colors = self._colors("ctx")
            for k in range(self.fr.K):
                self.handles[k]["points"].colors = self._colors(k)

    def _refresh_scene(self):
        with self.lock:
            ps = self.pt_size.value / 100
            vis = set(self.visible())
            self.handles["ctx"].visible = self.show_ctx.value
            self.handles["ctx"].point_size = ps * 0.8
            self.handles["cam"].visible = self.show_cam.value
            self.handles["pick"].scale = self._orb_scale(1.2)
            for k, s in enumerate(self.fr.slices):
                h = self.handles[k]
                on, selected = k in vis, k == self.sel
                color = np.array(SELECTED if selected else SIDE_COLOR[s["side"]], np.uint8)
                h["points"].visible = on and (selected or self.show_all_pts.value)
                h["points"].point_size = ps
                h["profile"].visible = on
                h["profile"].colors = color  # single colour: switching to per-vertex arrays turns lines grey in viser
                h["profile"].thickness = SELECTED_PROFILE_THICKNESS if selected else PROFILE_THICKNESS
                h["ribbon"].visible = on and self.show_ribbons.value
                h["ribbon"].color = tuple(int(c) for c in color)
                h["edges"].visible = on and self.show_ribbons.value
                h["edges"].colors = color
                h["edges"].thickness = SELECTED_EDGE_THICKNESS if selected else EDGE_THICKNESS
                h["anchor"].visible = on
                h["anchor"].color = tuple(int(c) for c in color)
                h["anchor"].scale = self._orb_scale(1.3 if selected else 1.0)
                h["label"].visible = on and (self.show_labels.value or selected)

    # ---------------- picking
    def _pick_from_ray(self, o, d):
        fr = self.fr
        pools = [fr.ctx_xyz] + [s["xyz"] for s in fr.slices]
        xyz = np.vstack(pools)
        scene = fr.local(xyz) * [1, 1, self.exag]
        d = d / np.linalg.norm(d)
        t = (scene - o) @ d
        perp = np.linalg.norm(scene - o - t[:, None] * d, axis=1)
        ok = (t > 0) & (perp < np.maximum(0.08, 0.008 * t))
        if not ok.any():
            return
        cand = np.flatnonzero(ok)
        best = cand[np.argmin(t[cand] + 5 * perp[cand])]  # front-most, closest to the ray
        p = xyz[best]
        lab = np.concatenate([fr.ctx_lab] + [s["lab"] for s in fr.slices])[best]
        self._set_pick(dict(xyz=p, lab=int(lab), h=float(fr.height_above_road(p[None])[0])))

    def _set_pick(self, pick):
        with self.lock:
            self.pick = pick
            hp = self.handles["pick"]
            if pick is None:
                hp.visible = False
                self.pick_info.content = ""
            else:
                hp.position = self.fr.local(pick["xyz"])
                hp.visible = True
                name = "road" if pick["lab"] == self.fr.road_id else "sidewalk"
                self.pick_info.content = (f"**Picked point** ({name}): height above road "
                                          f"**{pick['h'] * 100:.1f} cm** · green cross in the photo")
            self._render_photo()

    # ---------------- selection
    def select(self, k):
        with self.lock:
            k = int(k)
            self.sel = k
            fr, vis = self.fr, self.visible()
            if self.slice_dd.value != fr.describe(k):
                self.slice_dd.value = fr.describe(k)  # on_update sees k == self.sel and does nothing
            self.info.content = readout(fr, k)
            self.side_note.content = ""
            if self.photo_autozoom.value:
                self._set_photo_box(True)
            self._render_photo()
            self.xsec.figure = cross_section_figure(fr, k)
            self.rgb_plot.figure = rgb_evidence_figure(fr, k)
            self.hplot.figure = heights_figure(fr, k, vis)
            self._update_step_marker()
            self._refresh_scene()

    # ---------------- photo panel
    def _build_photo_panel(self):
        """The photo in its own floating window at the top left of the 3D view (move / resize by its
        header). Scroll = zoom, drag = pan, double-click = back to the current window."""
        g = self.server.gui
        self.photo_view_box, self.photo_view_rev, self.photo_zoomed = (0, self.fr.W, 0, self.fr.H), 0, False
        floating = hasattr(g, "add_panel")            # older viser: fall back to a side-panel folder
        panel = g.add_panel() if floating else None
        with (panel.add_tab("Photo") if floating else g.add_folder("Photo")):
            self.photo = g.add_plotly(go.Figure(), aspect=0.3,
                                      config=dict(scrollZoom=True, displaylogo=False, doubleClick="reset"))
            view = g.add_button_group("View", ["Zoom to slice", "Full image"])
            self.photo_autozoom = g.add_checkbox("Zoom to each selected slice", False)
            self.photo_overlay = g.add_checkbox("Overlay", True, hint="Off = the clean camera image")
            with g.add_folder("Layers", expand_by_default=False):
                self.photo_layers = {n: g.add_checkbox(n, n in PHOTO_LAYERS_ON) for n in PHOTO_LAYERS}
        if floating:
            panel.float(x=12, y=12, width=760)

        view.on_click(lambda _: self.set_photo_view(slice_zoom=view.value.startswith("Zoom")))
        self.photo_autozoom.on_update(lambda _: self.photo_autozoom.value and self.set_photo_view(True))
        for cb in [self.photo_overlay, *self.photo_layers.values()]:
            cb.on_update(lambda _: self._render_photo())

    def _set_photo_box(self, slice_zoom):
        fr = self.fr
        self.photo_zoomed = bool(slice_zoom)
        self.photo_view_box = slice_view_box(fr, self.sel) if slice_zoom else (0, fr.W, 0, fr.H)
        self.photo_view_rev += 1          # new axis uirevision -> plotly applies this window

    def set_photo_view(self, slice_zoom):
        with self.lock:
            self._set_photo_box(slice_zoom)
            self._render_photo()

    def _render_photo(self):
        layers = {n for n, cb in self.photo_layers.items() if cb.value} if self.photo_overlay.value else set()
        self.photo.figure = photo_figure(self.fr, self.sel, self.visible(), layers,
                                         (*self.photo_view_box, self.photo_view_rev), self.pick)

    def _focus(self, client):
        if client is None:
            return
        s = self.fr.slices[self.sel]
        a = self.fr.local(s["anchor_3d"]) * [1, 1, self.exag]
        n = np.r_[s["normal"], 0]
        along = np.cross([0, 0, 1], n)
        with client.atomic():
            client.camera.position = a - 2.0 * n + 1.5 * along + np.array([0, 0, 2.5])
            client.camera.look_at = a

    def _view_from_camera(self, client):
        if client is None:
            return
        self.exag_slider.value = 1.0
        self._set_exag(1.0)
        with client.atomic():
            client.camera.fov = float(self.cam_fov)
            client.camera.position = self.cam_pos
            client.camera.wxyz = self.cam_wxyz

    def close(self):
        """Release both servers, including after a partially completed startup."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.key_server is not None:
                try:
                    self.key_server.shutdown()
                finally:
                    self.key_server.server_close()
        finally:
            self.server.stop()

    def run(self):
        print(f"\n  curb viewer running -> http://localhost:{self.server.get_port()}   (Ctrl+C to stop)"
              f"\n  (arrow keys use port {self.key_port})\n")
        try:
            self.server.sleep_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.close()


def frame_label(path):
    """'..._drive_0000_sync_cam0_frame000325_slices.npz' -> 'drive_0000 · frame 325'."""
    name = Path(path).name
    drive, frame = re.search(r"drive_\d+", name), re.search(r"frame(\d+)", name)
    if not frame:
        return Path(path).stem
    return (f"{drive.group(0)} · " if drive else "") + f"frame {int(frame.group(1))}"


def collect_npz(inputs):
    """Files and/or folders -> sorted list of *_slices.npz paths (sorted by drive, then frame)."""
    paths = []
    for p in map(Path, inputs):
        paths += sorted(p.glob("*_slices.npz")) if p.is_dir() else [p]
    def key(p):
        drive, frame = re.search(r"drive_\d+", p.name), re.search(r"frame(\d+)", p.name)
        return (drive.group(0) if drive else "", int(frame.group(1)) if frame else 0, p.name)
    paths = sorted(dict.fromkeys(paths), key=key)
    if not paths:
        raise SystemExit(f"No *_slices.npz files found in {inputs}")
    return paths


def main():
    ap = argparse.ArgumentParser(description="Interactive viewer for curb slice results (.npz).")
    ap.add_argument("npz", nargs="+", type=Path,
                    help="one or more .npz files and/or folders of them (e.g. ../outputs/slices)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--key-port", type=int, default=None,
                    help="port for keyboard events (default: automatically choose a free port; 0 = automatic)")
    ap.add_argument("--panel-width", type=int, default=520, help="initial side panel width in px (drag to resize)")
    args = ap.parse_args()
    CurbViewer(collect_npz(args.npz), port=args.port, key_port=args.key_port, panel_width=args.panel_width).run()


if __name__ == "__main__":
    main()