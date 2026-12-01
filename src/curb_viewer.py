"""
Interactive viewer for one frame's curb slices (the .npz written by results_io.save_frame_results).

    pip install viser plotly
    python curb_viewer.py ../outputs/slices                      # every frame in the folder
    python curb_viewer.py ../outputs/slices/<file>.npz [more.npz]  # specific files
    -> open http://localhost:8080   (with several files, pick one in the "Frame" dropdown)

Controls (click the 3D view first so the page has focus; press ? in the viewer for this list)
  → / ←                    farther / nearer slice on this curb (wraps around at the ends)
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
import threading
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import viser
import viser.transforms as vtf

from viewer.data import (EDGE_THICKNESS, HEIGHT_RANGE, LIFT, ORB_FACTOR, ORB_MIN_RADIUS, PICK, PROFILE_THICKNESS,
                         RIBBON_LENGTH, RIBBON_MARGIN, RIBBON_MODES, SELECTED, SELECTED_EDGE_THICKNESS,
                         SELECTED_PROFILE_THICKNESS, SIDE_COLOR, SIDE_ORDER, STEP_COLOR, Frame, collect_npz,
                         frame_label, height_colors, label_colors)
from viewer.figures import (PHOTO_LAYERS, PHOTO_LAYERS_ON, cross_section_figure, heights_figure, photo_figure,
                            readout, rgb_evidence_figure, slice_view_box)
from viewer.keys import KEY_HELP, KEY_JS, start_key_server

START_ABOVE = -0.7    # m above the car's camera (negative = below it)
START_BEHIND = -0.9   # m behind it (negative = ahead of it)
START_RIGHT = -1.2    # m to the right of it (negative = to the left)
RIGHT_ARROW_GOES_FARTHER = True   # flip to swap what → and ← do when stepping through slices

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
            # step(+1) = one farther from the car, step(-1) = one nearer (both wrap at the ends)
            right = 1 if RIGHT_ARROW_GOES_FARTHER else -1
            self.step(right if action == "slice_next" else -right)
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
        elif action == "print_view":
            for c in clients:
                self._print_view(c)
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
        if len(self.paths) > 1:
            self.frame_dd = g.add_dropdown("Frame", [frame_label(p) for p in self.paths],
                                           hint=f"{len(self.paths)} files; each is loaded the first time you open it")
            self.frame_dd.on_update(lambda _: self.switch_frame(self.frame_dd.options.index(self.frame_dd.value)))
            # (switch_frame returns early when the index is already current, so setting it from keys is safe)
        with g.add_folder("Slice"):
            self.side_filter = g.add_dropdown("Curb side", ["Both", "Left", "Right"])
            self._dd = {fr.describe(k): k for k in fr.sequence}
            self.slice_dd = g.add_dropdown("Slice", list(self._dd),
                                           hint="left curb then right curb, each nearest first: slice · side · height · "
                                                "actual camera depth (target-only fallback is labelled)")
            g.add_html(
                '<div style="font-size:12px;opacity:.7;padding:2px 0 4px">'
                '<b>→ / ←</b> farther / nearer slice · <b>Tab</b> other curb · <b>shift+← / →</b> frame · <b>L</b> lock camera · <b>O</b> photo overlay · <b>Z</b> photo zoom · '
                '<b>?</b> all shortcuts (click the 3D view first)</div>'
                f'<img src="/__curb_keys_{self.key_port}.png" style="display:none" '
                f'onerror="{KEY_JS.format(port=self.key_port)}">'
            )
            self.side_note = g.add_markdown("")
            self.pick_info = g.add_markdown("")

        self.xsec = g.add_plotly(go.Figure(), aspect=0.65)      # height / width, as in the PR 2 viewer
        with g.add_folder("Fit statistics", expand_by_default=False):
            self.info = g.add_markdown("")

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

    def _car_axes(self):
        """(forward, right) unit vectors of the car's camera on the ground plane."""
        fwd = self.fr.c2w[:3, 2].copy()          # camera z axis = driving direction
        fwd[2] = 0
        fwd /= np.linalg.norm(fwd) + 1e-9
        return fwd, np.array([fwd[1], -fwd[0], 0.0])

    def _reset_camera(self, client):
        """Start view: just above and a little behind the car's camera (so its box is out of sight), looking
        down the road at the slices. Offsets are START_* (metres in the 3D scene, relative to the car's camera)."""
        fwd, right = self._car_axes()
        target = self.fr.local(self.fr.center) * [1, 1, self.exag]
        with client.atomic():
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.position = (self.cam_pos * [1, 1, self.exag] - START_BEHIND * fwd
                                      + START_RIGHT * right + np.array([0, 0, START_ABOVE]))
            client.camera.look_at = target

    def _print_view(self, client):
        """Press P: print where this client's camera is, in the same terms as START_ABOVE / START_BEHIND /
        START_RIGHT (relative to the car's camera), so a view you like can be turned into the start view."""
        fwd, right = self._car_axes()
        cam = self.cam_pos * [1, 1, self.exag]
        pos, look = np.array(client.camera.position) - cam, np.array(client.camera.look_at) - cam
        parts = lambda v: (float(v @ fwd), float(v @ right), float(v[2]))
        pf, pr, pu = parts(pos)
        lf, lr, lu = parts(look)
        print(f"\n[view] START_ABOVE = {pu:.2f}   START_BEHIND = {-pf:.2f}   START_RIGHT = {pr:.2f}"
              f"\n[view] looking at: {lf:.2f} m ahead, {lr:.2f} m right, {lu:.2f} m up of the car camera"
              f"   (vertical exaggeration {self.exag:g}; frame {int(self.fr.meta['frame'])})", flush=True)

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
