"""
Data side of the curb viewer: load one frame's .npz and precompute everything the viewer draws.
    from data import Frame
    fr = Frame("../outputs/slices/<file>.npz")
    fr.slices[0]["rise_cm"], fr.order["left"]

Per slice, on top of what results_io.load_frame_results gives:
    rise, rise_cm   local rise (analyze_boundary.local_rise)
    cam_depth       distance of the curb centre in front of the camera (m), used to order slices
    h               height above road of each of its points (for colouring)
    uv_*            pixel positions of points, profile, centre, curb edges and markers
    edges_xyz       bottom and top curb edge, as 3D segments along the curb
    pad_xyz         4 corners of the slice's invisible click pad (curb +- PAD_MARGIN, edge length)
    dim_*           marker geometry: step (model), ext (fits extended), ramp (width), rise (bands)

Coordinates: world XYZ in metres. `local()` subtracts `origin`, which the viewer sets to one
shared point per drive so the 3D view stays put when switching frames.
"""
import base64
import io
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import analyze_boundary
import results_io

DEFAULT_EDGE_LENGTH = 1.0   # m, curb edge lines when the file doesn't record an along-curb length
PAD_MARGIN = 0.5            # m of road / sidewalk each side of the ramp covered by the (invisible) click pad


class Frame:
    def __init__(self, npz_path):
        self.path = Path(npz_path)
        self.meta, self.slices = results_io.load_frame_results(self.path)
        m = self.meta
        self.seq = str(m["seq"])
        self.frame = int(m["frame"])
        self.road_id = int(m["road_id"])
        self.c2w = np.asarray(m["cam_to_world"], float)
        self.P = np.asarray(m["proj_matrix"], float)
        self.K = len(self.slices)
        if self.K == 0:
            raise ValueError(f"no slices in {self.path.name}")

        img_path = Path(str(m["image_path"]))
        if img_path.exists():
            self.img = np.asarray(Image.open(img_path).convert("RGB"))
        else:
            print(f"WARNING: image not found at {img_path}; using a blank image")
            self.img = np.full((376, 1408, 3), 40, np.uint8)
        self.H, self.W = self.img.shape[:2]

        L = float(m["along_length_m"]) if "along_length_m" in m else np.nan
        self.along_length = None if np.isnan(L) else L

        anchors = np.array([s["anchor_3d"] for s in self.slices])
        self.center = np.r_[anchors[:, :2].mean(0), np.median(anchors[:, 2])]
        self.origin = self.center.copy()         # replaced by the viewer with a shared per-drive origin

        self.ctx_xyz = np.asarray(m["context_xyz"], float)
        self.ctx_lab = np.asarray(m["context_lab"])
        self._build_road_level()
        self.ctx_h = self.height_above_road(self.ctx_xyz)

        cam_pos, cam_fwd = self.c2w[:3, 3], self.c2w[:3, 2]
        for s in self.slices:
            s["cam_depth"] = float((s["anchor_3d"] - cam_pos) @ cam_fwd)
            s["h"] = self.height_above_road(s["xyz"])
            s["uv_pts"] = self.to_uv(s["xyz"])
            s["uv_curve"] = self.to_uv(s["curve_xyz"])
            s["uv_anchor"] = self.to_uv(s["anchor_3d"][None])[0]
            self._build_edges(s)
            self._build_dims(s)

        # slices of each curb, nearest first: what arrow keys step through
        self.order = {side: sorted((k for k, s in enumerate(self.slices) if s["side"] == side),
                                   key=lambda k: self.slices[k]["cam_depth"])
                      for side in ("left", "right", "unknown")}

    # ------------------------------------------------------------------ helpers
    def local(self, xyz):
        return np.asarray(xyz, float) - self.origin

    def to_uv(self, xyz):
        return results_io._to_image(np.asarray(xyz, float), self.c2w, self.P)

    def describe(self, k):
        s = self.slices[k]
        return (f"{k}  ·  {s['side'][0].upper()}  ·  rise {s['rise_cm']:5.1f}  ·  step {s['step_cm']:5.1f} cm"
                f"  ·  {s['cam_depth']:4.1f} m")

    def image_b64(self):
        """The camera image as a JPEG data URL (cached), for the plotly photo."""
        if not hasattr(self, "_img_b64"):
            buf = io.BytesIO()
            Image.fromarray(self.img).save(buf, format="JPEG", quality=90)
            self._img_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        return self._img_b64

    # ------------------------------------------------------------------ height above road (colouring)
    def _build_road_level(self, cell=1.0, k=6):
        """Road surface height: median z of road points per 1 m cell, inverse-distance interpolated."""
        road = self.ctx_xyz[self.ctx_lab == self.road_id]
        if len(road) < 10:
            road = self.ctx_xyz
        ij = np.floor(road[:, :2] / cell).astype(np.int64)
        cells, inv = np.unique(ij, axis=0, return_inverse=True)
        inv = inv.ravel()
        splits = np.split(road[np.argsort(inv), 2], np.cumsum(np.bincount(inv))[:-1])
        keep = np.array([len(z) >= 3 for z in splits])
        self._cell_xy = (cells[keep] + 0.5) * cell
        self._cell_z = np.array([np.median(z) for z, ok in zip(splits, keep) if ok])
        self._cell_tree = cKDTree(self._cell_xy)
        self._k = min(k, len(self._cell_xy))

    def height_above_road(self, xyz):
        xyz = np.atleast_2d(xyz)
        d, i = self._cell_tree.query(xyz[:, :2], k=self._k)
        d, i = d.reshape(len(xyz), -1), i.reshape(len(xyz), -1)
        w = 1.0 / np.maximum(d, 0.05) ** 2
        return xyz[:, 2] - (w * self._cell_z[i]).sum(1) / w.sum(1)

    # ------------------------------------------------------------------ geometry per slice
    def _axes(self, s):
        nrm = np.asarray(s["normal"], float)
        return np.asarray(s["mean"], float), nrm, np.array([-nrm[1], nrm[0]])   # origin, across, along

    def _build_edges(self, s):
        """Bottom and top curb edge (c -/+ w/2) as 3D segments along the curb, as long as the strip the
        slice used (or DEFAULT_EDGE_LENGTH)."""
        fit = s["fit"]
        c, w, beta = fit["c"], fit["width"], fit["beta"]
        mean, nrm, tan = self._axes(s)
        half = (self.along_length or DEFAULT_EDGE_LENGTH) / 2
        edges = []
        for se in (c - w / 2, c + w / 2):
            z = (analyze_boundary.design_matrix(np.array([se]), c, w) @ beta)[0]
            p = mean + se * nrm
            edges.append(np.array([np.r_[p - half * tan, z], np.r_[p + half * tan, z]]))
        s["edges_xyz"] = np.array(edges)                     # (2, 2, 3)
        s["uv_edges"] = [self.to_uv(e) for e in edges]
        # click pad: a flat quad over the slice, from PAD_MARGIN before the bottom edge to PAD_MARGIN
        # after the top edge, at the profile's height there (viser can only click meshes, not lines)
        lo, hi = c - w / 2 - PAD_MARGIN, c + w / 2 + PAD_MARGIN
        z_lo, z_hi = analyze_boundary.design_matrix(np.array([lo, hi]), c, w) @ beta
        p_lo, p_hi = mean + lo * nrm, mean + hi * nrm
        s["pad_xyz"] = np.array([np.r_[p_lo - half * tan, z_lo], np.r_[p_lo + half * tan, z_lo],
                                 np.r_[p_hi + half * tan, z_hi], np.r_[p_hi - half * tan, z_hi]])

    def _build_dims(self, s):
        """Marker geometry on the slice line (world XYZ + pixel uv).

        step (red)   vertical at the curb centre c, road fit (b) to sidewalk fit (b + h): model step
        ext  (grey)  road fit from the bottom edge to c, sidewalk fit from the top edge back to c
        ramp (green) horizontal, bottom edge to top edge: ramp width
        rise (teal)  each band's fitted line up to its edge, and the vertical between the two levels
        """
        fit = s["fit"]
        c, w = fit["c"], fit["width"]
        b, m_r, h, m_s, q = fit["beta"]
        mean, nrm, _ = self._axes(s)
        P = lambda si, zi: np.r_[mean + si * nrm, zi]

        s["dim_step"] = np.array([P(c, b), P(c, b + h)])
        d_road, d_side = np.linspace(-w / 2, 0, 8), np.linspace(0, w / 2, 8)
        s["dim_ext"] = [np.column_stack((mean + (c + d_road)[:, None] * nrm, b + m_r * d_road + q * d_road ** 2)),
                        np.column_stack((mean + (c + d_side)[:, None] * nrm, b + h + m_s * d_side))]

        rise = analyze_boundary.local_rise(s["s"], s["z"], c, w)
        s["rise"], s["rise_cm"] = rise, rise["rise_cm"]
        z_ramp = rise["road_z"] if np.isfinite(rise["road_z"]) else b
        s["dim_ramp"] = np.array([P(c - w / 2, z_ramp), P(c + w / 2, z_ramp)])
        s["dim_rise"] = []
        if np.isfinite(rise["rise_cm"]):
            bot, top = rise["bottom"], rise["top"]
            r0, s1 = rise["road_band"][0], rise["side_band"][1]
            zr = lambda si: rise["road_z"] + rise["road_slope"] * (si - bot)
            zs = lambda si: rise["side_z"] + rise["side_slope"] * (si - top)
            s["dim_rise"] = [np.array([P(r0, zr(r0)), P(bot, zr(bot)), P(top, zr(bot))]),
                             np.array([P(top, zs(top)), P(s1, zs(s1))]),
                             np.array([P(top, zr(bot)), P(top, zs(top))])]

        s["uv_dim_step"] = self.to_uv(s["dim_step"])
        s["uv_dim_ext"] = [self.to_uv(e) for e in s["dim_ext"]]
        s["uv_dim_ramp"] = self.to_uv(s["dim_ramp"])
        s["uv_dim_rise"] = [self.to_uv(e) for e in s["dim_rise"]]


# ---------------------------------------------------------------------- finding files
_DRIVE, _FRAME = re.compile(r"drive_\d+"), re.compile(r"frame(\d+)")


def frame_label(path):
    """'..._drive_0000_sync_cam0_frame000325_slices.npz' -> 'drive_0000 · frame 325'."""
    name = Path(path).name
    drive, frame = _DRIVE.search(name), _FRAME.search(name)
    if not frame:
        return Path(path).stem
    return (f"{drive.group(0)} · " if drive else "") + f"frame {int(frame.group(1))}"


def frame_labels(paths):
    """Labels for the frame dropdown; files with the same label get their folder name added."""
    labels = [frame_label(p) for p in paths]
    return [f"{lab} ({Path(p).parent.name})" if labels.count(lab) > 1 else lab for lab, p in zip(labels, paths)]


def collect_npz(inputs):
    """Files and/or folders -> *_slices.npz paths, sorted by drive, then frame."""
    paths = []
    for p in map(Path, inputs):
        paths += sorted(p.glob("*_slices.npz")) if p.is_dir() else [p]

    def key(p):
        drive, frame = _DRIVE.search(p.name), _FRAME.search(p.name)
        return (drive.group(0) if drive else "", int(frame.group(1)) if frame else 0, p.name)

    paths = sorted(dict.fromkeys(paths), key=key)
    if not paths:
        raise SystemExit(f"No *_slices.npz files found in {inputs}")
    return paths