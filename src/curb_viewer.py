"""
Curb viewer: browse the curb slices of one or more frames in 3D, on the photo, and as cross-sections.

    pip install viser plotly
    python curb_viewer.py ../outputs/slices                        # every frame in the folder
    python curb_viewer.py ../outputs/slices/<file>.npz [more.npz]  # specific files
    -> open http://localhost:8080          (press ? in the viewer for the keyboard shortcuts)

Files
  viewer_data.py     loads a frame (.npz) and computes everything drawn (no GUI)
  viewer_figures.py  colours, the photo / cross-section / heights figures, the readout
  viewer_keys.py     keyboard shortcuts (viser has no keyboard API)
  curb_viewer.py     this file: the GUI panels and the 3D scene, and what happens on selection

Layout
  3D view (left)        LiDAR context + each slice's profile, curb edges and centre (click to select);
                        the selected slice's points and its height / ramp markers; the camera
  Photo window          camera image with the same overlays; scroll = zoom, drag = pan
  Side panel (right)    frame, slice selection and readout, cross-section, heights by distance,
                        3D display options

Coordinates: world XYZ minus one origin per drive, in metres. "Vertical exaggeration" scales the
3D view only; every number shown is a true value.
"""
import argparse
import threading
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import viser
import viser.transforms as vtf

import viewer.figures as vf
from viewer.data import Frame, collect_npz, frame_labels
from viewer.keys import KEY_HELP, key_html, start_key_server

LIFT = np.array([0, 0, 0.02])   # draw lines 2 cm above the points so the point spheres don't hide them
ORB_MIN_RADIUS = 0.015          # m; curb-centre orbs = point size, but never smaller (still clickable)


class CurbViewer:
    def __init__(self, paths, port=8080, key_port=None, panel_width=520):
        self.paths = [Path(p) for p in paths]
        self._frames = {}       # index -> Frame, loaded the first time it is shown
        self._origins = {}      # drive -> shared 3D origin (world coordinates differ per drive)
        self.frame_i = 0
        self.fr = self._load(0)
        self.sel = 0
        self.exag = 1.0
        self.handles = {}       # 3D nodes of the current frame
        self.help_modal = None
        self.lock = threading.RLock()

        self.server = viser.ViserServer(port=port, label="curb viewer")
        self.server.gui.configure_theme(show_share_button=False)
        self.server.gui.main_panel.dock_right()          # side panel docked right; drag its edge to resize
        self.server.gui.main_panel.set_width(panel_width)
        self.server.scene.set_up_direction("+z")
        self.key_port = key_port or port + 1
        start_key_server(self.key_port, self.on_key)

        self._build_gui()
        self._build_scene()
        self.server.on_client_connect(self._reset_camera)
        self.select(self._first_slice())

    # ================================================================== frames
    def _load(self, i):
        if i not in self._frames:
            fr = Frame(self.paths[i])
            fr.origin = self._origins.setdefault(fr.seq, fr.center)   # first frame of a drive sets it
            self._frames[i] = fr
        return self._frames[i]

    def _header(self):
        fr = self.fr
        along = f"{fr.along_length:g} m" if fr.along_length else "no limit (~4 m)"
        failed = int(np.isnan(fr.meta["all_heights_cm"]).sum())
        return (f"**{fr.seq}** · frame **{fr.frame}** · {fr.K} slices ({failed} failed bands) · "
                f"along-curb length: {along}")

    def switch_frame(self, i):
        """Show another file: rebuild the scene, keep the camera (follow the car or stay locked) and
        select the slice that best matches the previous selection."""
        with self.lock:
            if i == self.frame_i:
                return
            old, prev = self.fr, self.fr.slices[self.sel]
            self._clear_scene()
            self.frame_i, self.fr = i, self._load(i)
            self._build_scene()
            self._fill_slice_dropdown()
            self.header.content = self._header()
            if hasattr(self, "frame_dd") and self.frame_dd.value != self.frame_dd.options[i]:
                self.frame_dd.value = self.frame_dd.options[i]

            same_drive = old.seq == self.fr.seq
            locked = self.lock_cam.value and same_drive
            self.sel = -1
            self.select(self._matching_slice(prev, locked))

            clients = self.server.get_clients().values()
            if not same_drive:              # another drive = other world coordinates: re-centre
                for client in clients:
                    self._reset_camera(client)
            elif not locked:                # follow the car: shift the view by how far the car moved
                delta = (self.fr.c2w[:3, 3] - old.c2w[:3, 3]) * [1, 1, self.exag]
                for client in clients:
                    pos, look = np.array(client.camera.position), np.array(client.camera.look_at)
                    with client.atomic():   # viser: setting position also moves look_at, so set both
                        client.camera.position = pos + delta
                        client.camera.look_at = look + delta

    def _matching_slice(self, prev, locked):
        """After a frame change: locked camera -> the slice nearest in the world (same piece of curb);
        following the car -> same curb side, most similar distance from the camera."""
        vis = self.visible()
        if locked:
            d = [np.linalg.norm(self.fr.slices[k]["anchor_3d"][:2] - prev["anchor_3d"][:2]) for k in vis]
            return vis[int(np.argmin(d))]
        same_side = [k for k in vis if self.fr.slices[k]["side"] == prev["side"]] or vis
        return min(same_side, key=lambda k: abs(self.fr.slices[k]["cam_depth"] - prev["cam_depth"]))

    def step_frame(self, d):
        if len(self.paths) > 1:
            self.switch_frame((self.frame_i + d) % len(self.paths))

    # ================================================================== slice selection
    def visible(self):
        """Slices shown under the curb-side filter (all of them if none match)."""
        f = self.side_filter.value.lower()
        ks = [k for k, s in enumerate(self.fr.slices) if f == "both" or s["side"] == f]
        return ks or list(range(self.fr.K))

    def _first_slice(self):
        vis = self.visible()
        return min(vis, key=lambda k: self.fr.slices[k]["cam_depth"])

    def step(self, d):
        """← / →: the previous / next slice on the same curb, by distance from the camera.
        Loops: → on the farthest goes to the nearest, ← on the nearest to the farthest."""
        side = self.fr.slices[self.sel]["side"]
        seq = [k for k in self.fr.order[side] if k in self.visible()]
        if self.sel in seq:
            self.select(seq[(seq.index(self.sel) + d) % len(seq)])

    def other_side(self):
        """Tab: the slice on the other curb at the most similar distance."""
        s = self.fr.slices[self.sel]
        other = "right" if s["side"] == "left" else "left"
        cand = self.fr.order[other]
        if not cand:
            return
        if self.side_filter.value != "Both":
            self.side_filter.value = "Both"   # otherwise the other curb would be hidden
        self.select(min(cand, key=lambda k: abs(self.fr.slices[k]["cam_depth"] - s["cam_depth"])))

    def select(self, k):
        with self.lock:
            self.sel = k = int(k)
            fr = self.fr
            label = fr.describe(k)
            if self.slice_dd.value != label:
                self.slice_dd.value = label   # its on_update sees k == self.sel and does nothing
            self.info.content = vf.readout(fr, k)
            if self.photo_autozoom.value:
                self.photo_view_box = vf.slice_view_box(fr, k)
                self.photo_view_rev += 1
            self._render_photo()
            self.xsec.figure = vf.cross_section_figure(fr, k)
            self.hplot.figure = vf.heights_figure(fr, k, self.visible())
            self._update_markers()
            self._refresh_scene()

    # ================================================================== keyboard
    def on_key(self, action):
        clients = list(self.server.get_clients().values())
        if action in ("slice_prev", "slice_next"):
            self.step(-1 if action == "slice_prev" else 1)
        elif action in ("frame_prev", "frame_next"):
            self.step_frame(-1 if action == "frame_prev" else 1)
        elif action == "other_side":
            self.other_side()
        elif action == "lock":
            self.lock_cam.value = not self.lock_cam.value
        elif action == "overlay":
            self.photo_overlay.value = not self.photo_overlay.value
        elif action == "zoom":
            self.set_photo_view(slice_zoom=True)
        elif action == "focus":
            for c in clients:
                self._focus(c)
        elif action == "camera":
            for c in clients:
                self._view_from_camera(c)
        elif action == "recenter":
            for c in clients:
                self._reset_camera(c)
        elif action == "help":
            self.toggle_help()
        elif action == "escape":
            self.toggle_help(close_only=True)

    def toggle_help(self, close_only=False):
        if self.help_modal is not None and not self.help_modal.closed:
            self.help_modal.close()
            self.help_modal = None
        elif not close_only:
            with self.server.gui.add_modal("Keyboard shortcuts") as modal:
                self.server.gui.add_markdown(KEY_HELP)
                self.server.gui.add_button("Close").on_click(lambda _: self.toggle_help(close_only=True))
            self.help_modal = modal

    # ================================================================== GUI
    def _build_gui(self):
        g = self.server.gui
        self._switching = False
        if len(self.paths) > 1:
            self.frame_dd = g.add_dropdown("Frame", frame_labels(self.paths),
                                           hint=f"{len(self.paths)} files; each loads the first time you open it")
            self.frame_dd.on_update(lambda _: self.switch_frame(self.frame_dd.options.index(self.frame_dd.value)))
        self.header = g.add_markdown(self._header())

        with g.add_folder("Slice"):
            self.side_filter = g.add_dropdown("Curb side", ["Both", "Left", "Right"])
            self.slice_dd = g.add_dropdown("Slice", ["-"], hint="slice · side · rise · step · distance")
            g.add_html(key_html(self.key_port))
            self.info = g.add_markdown("")
        self._fill_slice_dropdown()

        self._build_photo_panel()

        with g.add_folder("Cross-section"):
            self.xsec = g.add_plotly(go.Figure(), aspect=0.65)
        with g.add_folder("Heights by distance", expand_by_default=False):
            self.hplot = g.add_plotly(go.Figure(), aspect=0.5)

        with g.add_folder("3D display"):
            self.color_mode = g.add_dropdown("Colour points by", ["Height above road", "Road / sidewalk"])
            g.add_markdown(f"<small>height colours: dark purple ≤ {vf.HEIGHT_RANGE[0] * 100:.0f} cm → "
                           f"green → yellow ≥ {vf.HEIGHT_RANGE[1] * 100:.0f} cm</small>")
            self.exag_slider = g.add_slider("Vertical exaggeration", 1.0, 10.0, 0.5, 3.0,
                                            hint="Scales heights in the 3D view only")
            self.pt_size = g.add_slider("Point size (cm)", 0.5, 4.0, 0.5, 2.0)
            self.show_ctx = g.add_checkbox("LiDAR context", True)
            self.show_all_pts = g.add_checkbox("Points of all slices", False)
            self.show_labels = g.add_checkbox("Height labels", True)
            self.show_markers = g.add_checkbox("Height / ramp markers", True,
                                               hint="Selected slice: teal = local rise, red = model step, "
                                                    "green = ramp width, grey = fits extended to the curb centre")
            self.show_cam = g.add_checkbox("Camera position", True)
            self.lock_cam = g.add_checkbox("Lock camera between frames", False,
                                           hint="Off: the view follows the car. On: the view stays fixed, to "
                                                "compare one piece of curb across frames. Key: L")
            buttons = [("Focus on selected slice", self._focus), ("View from camera", self._view_from_camera),
                       ("Re-centre on this frame", self._reset_camera)]
            for label, fn in buttons:
                g.add_button(label).on_click(lambda ev, fn=fn: fn(ev.client))
            g.add_button("Keyboard shortcuts (?)").on_click(lambda _: self.toggle_help())

        self.side_filter.on_update(lambda _: self.select(self.sel if self.sel in self.visible() else self._first_slice()))
        self.slice_dd.on_update(self._on_slice_dropdown)
        self.exag_slider.on_update(lambda _: self._set_exag(self.exag_slider.value))
        self.color_mode.on_update(lambda _: self._recolor())
        for ctl in (self.pt_size, self.show_ctx, self.show_all_pts, self.show_labels, self.show_cam):
            ctl.on_update(lambda _: self._refresh_scene())
        self.show_markers.on_update(lambda _: (self._update_markers(), self._refresh_scene()))

    def _fill_slice_dropdown(self):
        """Options ordered like ← / →: left curb nearest → farthest, then right."""
        fr = self.fr
        keys = fr.order["left"] + fr.order["right"] + fr.order["unknown"]
        self._dd_slice = {fr.describe(k): k for k in keys}
        self._switching = True              # ignore on_update while the options change
        self.slice_dd.options = list(self._dd_slice)
        self._switching = False

    def _on_slice_dropdown(self, _):
        k = self._dd_slice.get(self.slice_dd.value)
        if not self._switching and k is not None and k != self.sel:
            self.select(k)

    def _build_photo_panel(self):
        """The photo in its own movable window (plotly): scroll = zoom, drag = pan, double-click = reset."""
        g = self.server.gui
        self.photo_view_box, self.photo_view_rev = (0, self.fr.W, 0, self.fr.H), 0
        panel = g.add_panel()
        with panel.add_tab("Photo"):
            self.photo = g.add_plotly(go.Figure(), aspect=0.3,
                                      config=dict(scrollZoom=True, displaylogo=False, doubleClick="reset"))
            view = g.add_button_group("View", ["Zoom to slice (Z)", "Full image"])
            self.photo_autozoom = g.add_checkbox("Zoom to each selected slice", False)
            self.photo_overlay = g.add_checkbox("Overlay (O)", True, hint="Off = the clean camera image")
            with g.add_folder("Layers", expand_by_default=False):
                self.photo_layers = {n: g.add_checkbox(n, n in vf.PHOTO_LAYERS_ON) for n in vf.PHOTO_LAYERS}
        panel.float(x=12, y=12, width=760)      # top-left of the 3D view; move / resize by its header

        view.on_click(lambda _: self.set_photo_view(slice_zoom=view.value.startswith("Zoom")))
        self.photo_autozoom.on_update(lambda _: self.photo_autozoom.value and self.set_photo_view(True))
        for cb in [self.photo_overlay, *self.photo_layers.values()]:
            cb.on_update(lambda _: self._render_photo())

    def set_photo_view(self, slice_zoom):
        with self.lock:
            self.photo_view_box = vf.slice_view_box(self.fr, self.sel) if slice_zoom else (0, self.fr.W, 0, self.fr.H)
            self.photo_view_rev += 1          # new axis uirevision -> plotly applies this window
            self._render_photo()

    def _render_photo(self):
        layers = {n for n, cb in self.photo_layers.items() if cb.value} if self.photo_overlay.value else set()
        self.photo.figure = vf.photo_figure(self.fr, self.sel, self.visible(), layers,
                                            (*self.photo_view_box, self.photo_view_rev))

    # ================================================================== 3D scene
    def _colors(self, which):
        fr, by_height = self.fr, self.color_mode.value.startswith("Height")
        if which == "ctx":
            return vf.height_colors(fr.ctx_h) if by_height else vf.label_colors(fr.ctx_lab, fr.road_id, 0.8)
        s = fr.slices[which]
        return vf.height_colors(s["h"]) if by_height else vf.label_colors(s["lab"], fr.road_id, 1.1)

    def _build_scene(self):
        """3D nodes for the current frame, under /world (scaled by the vertical exaggeration)."""
        sc, fr = self.server.scene, self.fr
        self.world = sc.add_frame("/world", show_axes=False)
        pc = dict(point_shape="circle", point_shading="gradient", precision="float32")
        self.handles["ctx"] = sc.add_point_cloud("/world/context", fr.local(fr.ctx_xyz), self._colors("ctx"),
                                                 point_size=0.02, **pc)
        for k, s in enumerate(fr.slices):        # per slice: points, profile, edges, orb, label, click pad
            col = vf.SIDE_COLOR[s["side"]]
            curve = fr.local(s["curve_xyz"]) + LIFT
            h = dict(
                points=sc.add_point_cloud(f"/world/slice_{k}/points", fr.local(s["xyz"]), self._colors(k),
                                          point_size=0.02, visible=False, **pc),
                profile=sc.add_line_segments(f"/world/slice_{k}/profile", np.stack([curve[:-1], curve[1:]], 1),
                                             col, thickness=5, thickness_units="screen"),
                edges=sc.add_line_segments(f"/world/slice_{k}/edges", fr.local(s["edges_xyz"]) + LIFT, col,
                                           thickness=8, thickness_units="screen"),
                orb=sc.add_icosphere(f"/world/slice_{k}/orb", radius=1.0, color=col,
                                     position=fr.local(s["anchor_3d"])),
                label=sc.add_label(f"/world/slice_{k}/label",
                                   f"{k}: rise {s['rise_cm']:.1f} · step {s['step_cm']:.1f} · "
                                   f"ramp {s['fit']['width'] * 100:.0f} cm",
                                   position=fr.local(s["anchor_3d"]) + [0, 0, 0.3], anchor="bottom-center"),
            )
            # invisible click pad over the slice: clicking anywhere on the slice selects it
            h["pad"] = sc.add_mesh_simple(f"/world/slice_{k}/pad", fr.local(s["pad_xyz"]) + LIFT,
                                          np.array([[0, 1, 2], [0, 2, 3]], np.uint32), color=col,
                                          opacity=0.0, side="double", cast_shadow=False, receive_shadow=False)
            for node in (h["orb"], h["pad"]):
                node.on_click(lambda _, k=k: self.select(k))
            self.handles[k] = h

        self.cam_fov = 2 * np.arctan2(fr.H / 2, fr.P[1, 1])
        self.cam_wxyz = vtf.SO3.from_matrix(fr.c2w[:3, :3]).wxyz
        self.cam_pos = fr.local(fr.c2w[:3, 3])
        self.handles["cam"] = sc.add_camera_frustum(
            "/camera", fov=self.cam_fov, aspect=fr.W / fr.H, scale=0.4, wxyz=self.cam_wxyz,
            position=self.cam_pos, color=(30, 30, 30), thickness=3, thickness_units="screen")
        self._set_exag(self.exag_slider.value)

    def _clear_scene(self):
        for h in self.handles.values():
            for node in (h.values() if isinstance(h, dict) else h if isinstance(h, list) else [h]):
                node.remove()
        self.world.remove()
        self.handles = {}

    def _update_markers(self):
        """Height / ramp markers + their labels for the selected slice (recreated on each selection)."""
        for node in self.handles.pop("markers", []):
            node.remove()
        if not self.show_markers.value:
            return
        sc, s = self.server.scene, self.fr.slices[self.sel]
        L = lambda p: self.fr.local(p) + 1.5 * LIFT
        seg = lambda pl: np.stack([L(pl)[:-1], L(pl)[1:]], 1)
        lines = lambda name, pls, col, t: sc.add_line_segments(
            f"/world/markers/{name}", np.concatenate([seg(p) for p in pls]), col, thickness=t, thickness_units="screen")
        nodes = [
            lines("ext", s["dim_ext"], vf.EXT_COLOR, 2),
            lines("ramp", [s["dim_ramp"]], vf.RAMP_COLOR, 6),
            lines("step", [s["dim_step"]], vf.STEP_COLOR, 7),
            sc.add_label("/world/markers/step_label", f"step {s['step_cm']:.1f} cm (model)",
                         position=L(s["dim_step"][1]) + [0, 0, 0.05], anchor="bottom-center"),
            sc.add_label("/world/markers/ramp_label", f"ramp {s['fit']['width'] * 100:.0f} cm",
                         position=L(s["dim_ramp"]).mean(0) - [0, 0, 0.05], anchor="top-center"),
        ]
        if s["dim_rise"]:
            nodes += [lines("rise", s["dim_rise"], vf.RISE_COLOR, 6),
                      sc.add_label("/world/markers/rise_label", f"rise {s['rise_cm']:.1f} cm",
                                   position=L(s["dim_rise"][2][1]) + [0, 0, 0.12], anchor="bottom-left")]
        self.handles["markers"] = nodes

    def _refresh_scene(self):
        """Visibility, colours and sizes of everything, for the current selection and options."""
        with self.lock:
            ps = self.pt_size.value / 100
            vis = set(self.visible())
            self.handles["ctx"].visible = self.show_ctx.value
            self.handles["ctx"].point_size = ps * 0.8
            self.handles["cam"].visible = self.show_cam.value
            for k, s in enumerate(self.fr.slices):
                h, on, selected = self.handles[k], k in vis, k == self.sel
                color = np.array(vf.SELECTED if selected else vf.SIDE_COLOR[s["side"]], np.uint8)
                h["points"].visible = on and (selected or self.show_all_pts.value)
                h["points"].point_size = ps
                for line, thick in (("profile", (9, 5)), ("edges", (12, 8))):
                    h[line].visible = on
                    h[line].colors = color      # always a single colour: per-vertex arrays turn lines grey
                    h[line].thickness = thick[0] if selected else thick[1]
                h["orb"].visible = on
                h["pad"].visible = on
                h["orb"].color = tuple(int(c) for c in color)
                h["orb"].scale = self._orb_scale(1.3 if selected else 1.0)
                # the selected slice's numbers are on its markers instead
                h["label"].visible = on and (self.show_labels.value or selected) and not (selected and self.show_markers.value)

    def _orb_scale(self, factor=1.0):
        r = max(self.pt_size.value / 100, ORB_MIN_RADIUS) * factor
        return (r, r, r / self.exag)            # undo the vertical exaggeration so orbs stay round

    def _set_exag(self, e):
        with self.lock:
            self.exag = float(e)
            self.world.scale = (1.0, 1.0, self.exag)
            self.handles["cam"].position = self.cam_pos * [1, 1, self.exag]
            for k in range(self.fr.K):
                self.handles[k]["orb"].scale = self._orb_scale(1.3 if k == self.sel else 1.0)

    def _recolor(self):
        with self.lock:
            self.handles["ctx"].colors = self._colors("ctx")
            for k in range(self.fr.K):
                self.handles[k]["points"].colors = self._colors(k)

    # ================================================================== camera
    def _reset_camera(self, client):
        """Behind and above the car, looking at the middle of this frame's slices."""
        back = self.fr.c2w[:3, 2].copy()
        back[2] = 0
        back /= np.linalg.norm(back) + 1e-9
        with client.atomic():
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.position = self.cam_pos * [1, 1, self.exag] - 6 * back + np.array([0, 0, 6.0])
            client.camera.look_at = self.fr.local(self.fr.center) * [1, 1, self.exag]

    def _focus(self, client):
        s = self.fr.slices[self.sel]
        a = self.fr.local(s["anchor_3d"]) * [1, 1, self.exag]
        n = np.r_[s["normal"], 0]
        along = np.cross([0, 0, 1], n)
        with client.atomic():
            client.camera.position = a - 2.0 * n + 1.5 * along + np.array([0, 0, 2.5])
            client.camera.look_at = a

    def _view_from_camera(self, client):
        self.exag_slider.value = 1.0
        self._set_exag(1.0)
        with client.atomic():
            client.camera.fov = float(self.cam_fov)
            client.camera.position = self.cam_pos
            client.camera.wxyz = self.cam_wxyz

    def run(self):
        print(f"\n  curb viewer -> http://localhost:{self.server.get_port()}   (Ctrl+C to stop; "
              f"keyboard shortcuts use port {self.key_port})\n")
        self.server.sleep_forever()


def main():
    ap = argparse.ArgumentParser(description="Interactive viewer for curb slice results (.npz).")
    ap.add_argument("npz", nargs="+", type=Path, help=".npz files and/or folders of them (e.g. ../outputs/slices)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--key-port", type=int, default=None, help="port for keyboard shortcuts (default: port+1)")
    ap.add_argument("--panel-width", type=int, default=520, help="initial side panel width in px")
    a = ap.parse_args()
    CurbViewer(collect_npz(a.npz), port=a.port, key_port=a.key_port, panel_width=a.panel_width).run()


if __name__ == "__main__":
    main()