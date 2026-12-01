"""Loading a frame's slices and everything derived from them (no GUI, no plotting)."""

import base64
import io
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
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


