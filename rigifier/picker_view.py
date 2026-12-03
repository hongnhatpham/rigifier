"""The floating picker in the 3D view: one gizmo draws the whole panel and tells which part the
mouse is over; each part (a control, a tab, a button, the background) runs its own operator."""

from __future__ import annotations

import math

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import picker, pipeline

BACK = (0.094, 0.094, 0.094, 0.86)
EDGE = (1.0, 1.0, 1.0, 0.08)
TAB_BACK = (0.106, 0.106, 0.106, 1.0)
TAB_ON = (0.29, 0.29, 0.29, 1.0)
TEXT = (0.90, 0.90, 0.90, 1.0)
MUTED = (0.66, 0.66, 0.66, 1.0)
SIL = (1.0, 1.0, 1.0, 0.09)
STROKE = (0.0, 0.0, 0.0, 0.55)
FONT = 0


# Drawing ----------------------------------------------------------------------------------------

def _shader():
    return gpu.shader.from_builtin("UNIFORM_COLOR")


def _fill(tris, color):
    if not tris:
        return
    sh = _shader()
    batch = batch_for_shader(sh, "TRIS", {"pos": tris})
    sh.uniform_float("color", color)
    gpu.state.blend_set("ALPHA")  # text drawing turns blending off
    batch.draw(sh)


def _poly(pts):
    """Triangles of a convex polygon, as a fan."""
    out = []
    for i in range(1, len(pts) - 1):
        out += [pts[0], pts[i], pts[i + 1]]
    return out


def _round_rect(x, y, w, h, r):
    r = max(min(r, w / 2, h / 2), 0.0)
    pts = []
    for cx, cy, a0 in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
        for i in range(7):
            a = math.radians(a0 + i * 15)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return _poly(pts)


def _circle(x, y, r, n=20):
    return _poly([(x + r * math.cos(2 * math.pi * i / n), y + r * math.sin(2 * math.pi * i / n)) for i in range(n)])


def _diamond(x, y, r):
    return _poly([(x + r, y), (x, y + r), (x - r, y), (x, y - r)])


def _shape(kind, x, y, r):
    if kind in ("IK", "HIPS"):
        return _round_rect(x - r * (1.6 if kind == "HIPS" else 1.0), y - r, r * (3.2 if kind == "HIPS" else 2.0),
                           r * 2, r * 0.4)
    if kind == "POLE":
        return _diamond(x, y, r * 1.2)
    if kind == "ROOT":
        return _round_rect(x - r * 8, y - r, r * 16, r * 2, r)
    return _circle(x, y, r)


def _text(x, y, s, size, color, center=False):
    blf.size(FONT, size)
    blf.color(FONT, *color)
    if center:
        w, h = blf.dimensions(FONT, s)
        x, y = x - w / 2, y - h / 2
    blf.position(FONT, x, y, 0)
    blf.draw(FONT, s)


class _Silhouette:
    """A silhouette mask as filled rows, built once, drawn at any place and scale. Two levels of
    the soft mask stack to soften the edge."""

    def __init__(self, mask):
        self.batches = []
        sh = _shader()
        for level in (0.25, 0.65):
            on = mask >= level
            pad = np.zeros((on.shape[0], 1), np.int8)
            d = np.diff(np.concatenate([pad, on.astype(np.int8), pad], 1), axis=1)
            tris = []
            for y in np.flatnonzero(on.any(1)):
                for a, b in zip(np.flatnonzero(d[y] == 1), np.flatnonzero(d[y] == -1)):
                    tris += [(a, y), (b, y), (b, y + 1), (a, y), (b, y + 1), (a, y + 1)]
            if tris:
                self.batches.append(batch_for_shader(sh, "TRIS", {"pos": tris}))

    def draw(self, x, y, s, color):
        sh = _shader()
        sh.uniform_float("color", (color[0], color[1], color[2], color[3] * 0.5))
        gpu.state.blend_set("ALPHA")
        with gpu.matrix.push_pop():
            gpu.matrix.translate((x, y))
            gpu.matrix.scale((s, s))
            for b in self.batches:
                b.draw(sh)


_images = {}


# The panel --------------------------------------------------------------------------------------

class Part:
    __slots__ = ("op", "props", "box", "dot", "label")

    def __init__(self, op, props, box, dot=None, label=""):
        self.op, self.props, self.box, self.dot, self.label = op, props, box, dot, label


class View:
    """Where everything goes this redraw, in region pixels, and what each part does."""

    def __init__(self, context, rig):
        self.rig = rig
        st = context.window_manager.rigifier_picker
        s = context.preferences.system.ui_scale
        self.s = s
        region = context.region
        right = region.width
        if context.preferences.system.use_region_overlap:
            for r in context.area.regions:
                if r.type == "UI" and r.width > 1:
                    right -= r.width
        maps = picker.maps(rig, view_mode=st.view_mode, show_all=st.show_all)
        tab = st.tab if maps.get(st.tab) is not None else "BODY"
        self.tab, self.folded = tab, st.folded
        self.view_mode, self.show_all = st.view_mode, st.show_all
        self.map = maps[tab]
        self.tabs = [(t, name) for t, name, _ in picker.TABS if maps.get(t) is not None]
        self.has_hand = len(self.tabs) > 1
        self.show_creature_bar = (not self.has_hand) and bool(rig.get("rf_kind") or self.map.is_top or self.map.dense)
        area_h = maps["BODY"].h  # every tab keeps the body's height, so the panel does not jump
        m = 10 * s
        self.parts = [Part("rigifier.picker_still", {}, None)]  # 0: the background
        if self.folded:
            w, h = 74 * s, 22 * s
            self.box = (right - m - w, m, w, h)
            self.parts[0].box = self.box
            self.parts.append(Part("rigifier.picker_fold", {}, self.box, label="Picker"))
            return
        w = picker.WIDTH * s
        h = (picker.HEAD + area_h + picker.FOOT + 2 * picker.PAD) * s
        x0, y0 = right - m - w, m
        self.box = (x0, y0, w, h)
        self.parts[0].box = self.box
        top = y0 + h - picker.PAD * s
        # Header: tabs (when there are hands to show) or creature view toggles, and the fold button.
        hh = 18 * s
        fold = (x0 + w - picker.PAD * s - hh, top - hh, hh, hh)
        self.parts.append(Part("rigifier.picker_fold", {}, fold, label="fold"))
        self.tabs_box = (x0 + picker.PAD * s, top - hh, w - 2 * picker.PAD * s - hh - 4 * s, hh)
        self.view_box = None
        self.all_box = None
        if self.has_hand:
            weights = [max(len(name), 4) + 1.5 for _, name in self.tabs]
            wsum = sum(weights)
            cur_x = x0 + picker.PAD * s
            for (t, name), wt in zip(self.tabs, weights):
                tw = self.tabs_box[2] * (wt / wsum)
                b = (cur_x, top - hh, tw, hh)
                self.parts.append(Part("rigifier.picker_tab", {"tab": t}, b, label=name))
                cur_x += tw
        elif self.show_creature_bar:
            tx, ty, tw, th = self.tabs_box
            if self.map.dense:
                gap = 4 * s
                aw = 36 * s
                vw = tw - aw - gap
                self.view_box = (tx, ty, vw, th)
                self.all_box = (tx + vw + gap, ty, aw, th)
                fw = vw * 0.54
                self.parts.append(Part("rigifier.picker_view", {"mode": "FRONT"}, (tx, ty, fw, th), label="Front"))
                self.parts.append(Part("rigifier.picker_view", {"mode": "TOP"}, (tx + fw, ty, vw - fw, th), label="Top"))
                self.parts.append(Part("rigifier.picker_show_all", {}, self.all_box, label="All"))
            else:
                self.view_box = (tx, ty, tw, th)
                fw = tw / 2
                self.parts.append(Part("rigifier.picker_view", {"mode": "FRONT"}, (tx, ty, fw, th), label="Front"))
                self.parts.append(Part("rigifier.picker_view", {"mode": "TOP"}, (tx + fw, ty, tw - fw, th), label="Top"))
        # The map.
        mx = x0 + (w - self.map.w * s) / 2
        my = y0 + (picker.FOOT + picker.PAD + (area_h - self.map.h) / 2) * s
        self.map_box = (mx, my, self.map.w * s, self.map.h * s)
        self.dim = []
        for d in self.map.dots:
            cx, cy = mx + d.x * s, my + d.y * s
            r = (d.r + 2.0) * s
            box = (cx - r * (8 if d.kind == "ROOT" else 1.7 if d.kind == "HIPS" else 1), cy - r,
                   2 * r * (8 if d.kind == "ROOT" else 1.7 if d.kind == "HIPS" else 1), 2 * r)
            if picker.live(rig, d.names[0]) or (self.show_all and self.map.dense):
                self.parts.append(Part("rigifier.pick", {"bones": ",".join(d.names)}, box, dot=(d, cx, cy)))
            else:
                self.dim.append((d, cx, cy))
        # Footer: actions, then the legend.
        bw = (w - 2 * picker.PAD * s - 6 * s) / 4
        by = y0 + picker.PAD * s + 14 * s
        for i, (op, name) in enumerate((("rigifier.select_limb", "Limb"), ("rigifier.key_selected", "Key"),
                                        ("rigifier.reset_selected", "Reset"), ("rigifier.mirror_pose", "Mirror"))):
            self.parts.append(Part(op, {}, (x0 + picker.PAD * s + i * (bw + 2 * s), by, bw, 17 * s), label=name))
        self.legend_y = y0 + picker.PAD * s + 4 * s

    def signature(self):
        return tuple((p.op, tuple(sorted(p.props.items()))) for p in self.parts)

    def hit(self, loc):
        x, y = loc
        best, best_d = -1, None
        for i, p in enumerate(self.parts):
            if p.box is None or i == 0:
                continue
            bx, by, bw, bh = p.box
            if bx <= x <= bx + bw and by <= y <= by + bh:
                if p.dot is None:
                    return i
                _, cx, cy = p.dot
                d = (cx - x) ** 2 + (cy - y) ** 2
                if best_d is None or d < best_d:  # the nearest of overlapping dots
                    best, best_d = i, d
        if best >= 0:
            return best
        bx, by, bw, bh = self.box
        return 0 if bx <= x <= bx + bw and by <= y <= by + bh else -1

    def draw(self, hover):
        s = self.s
        gpu.state.blend_set("ALPHA")
        x0, y0, w, h = self.box
        _fill(_round_rect(x0 - 1, y0 - 1, w + 2, h + 2, 11 * s), EDGE)
        _fill(_round_rect(x0, y0, w, h, 10 * s), BACK)
        if self.folded:
            p = self.parts[1]
            if hover == 1:
                _fill(_round_rect(x0 + 2 * s, y0 + 2 * s, w - 4 * s, h - 4 * s, 8 * s), TAB_ON)
            _text(x0 + 10 * s, y0 + 7 * s, p.label, 10.5 * s, TEXT)
            cx, cy = x0 + w - 13 * s, y0 + h / 2
            _fill([(cx - 4 * s, cy + 2 * s), (cx + 4 * s, cy + 2 * s), (cx, cy - 3 * s)], MUTED)
            gpu.state.blend_set("NONE")
            return
        # Header.
        tx, ty, tw, th = self.tabs_box
        if self.has_hand:
            _fill(_round_rect(tx, ty, tw, th, 6 * s), TAB_BACK)
        elif self.show_creature_bar:
            vx, vy, vw, vh = self.view_box
            _fill(_round_rect(vx, vy, vw, vh, 6 * s), TAB_BACK)
            if self.all_box is not None:
                ax, ay, aw, ah = self.all_box
                _fill(_round_rect(ax, ay, aw, ah, 6 * s), TAB_BACK)
        else:
            _text(tx + 2 * s, ty + 5 * s, "Picker", 10.5 * s, TEXT)
        for i, p in enumerate(self.parts):
            if p.op == "rigifier.picker_tab":
                bx, by, bw, bh = p.box
                on = p.props["tab"] == self.tab
                if on or hover == i:
                    _fill(_round_rect(bx + 2 * s, by + 2 * s, bw - 4 * s, bh - 4 * s, 4 * s),
                          TAB_ON if on else (0.2, 0.2, 0.2, 1.0))
                _text(bx + bw / 2, by + bh / 2, p.label, 10 * s, TEXT if on else MUTED, center=True)
            elif p.op == "rigifier.picker_view":
                bx, by, bw, bh = p.box
                on = (p.props["mode"] == "TOP") == self.map.is_top
                if on or hover == i:
                    _fill(_round_rect(bx + 2 * s, by + 2 * s, bw - 4 * s, bh - 4 * s, 4 * s),
                          TAB_ON if on else (0.2, 0.2, 0.2, 1.0))
                _text(bx + bw / 2, by + bh / 2, p.label, 9.5 * s, TEXT if on else MUTED, center=True)
            elif p.op == "rigifier.picker_show_all":
                bx, by, bw, bh = p.box
                on = self.show_all
                if on or hover == i:
                    _fill(_round_rect(bx + 2 * s, by + 2 * s, bw - 4 * s, bh - 4 * s, 4 * s),
                          TAB_ON if on else (0.2, 0.2, 0.2, 1.0))
                _text(bx + bw / 2, by + bh / 2, p.label, 9.5 * s, TEXT if on else MUTED, center=True)
            elif p.op == "rigifier.picker_fold":
                bx, by, bw, bh = p.box
                if hover == i:
                    _fill(_round_rect(bx, by, bw, bh, 4 * s), (0.2, 0.2, 0.2, 1.0))
                cx, cy = bx + bw / 2, by + bh / 2
                _fill([(cx - 4 * s, cy + 2 * s), (cx + 4 * s, cy + 2 * s), (cx, cy - 3 * s)], MUTED)
        # Silhouette.
        key = id(self.map)
        img = _images.get(key)
        if img is None:
            if len(_images) > 16:
                _images.clear()
            img = _images[key] = _Silhouette(self.map.mask)
        img.draw(self.map_box[0], self.map_box[1], s, SIL)
        # Dots: dimmed ones (the limb's unused mode) first, then live ones, the hovered one last.
        for d, cx, cy in self.dim:
            _fill(_shape(d.kind, cx, cy, d.r * s), (*picker.COLORS[d.side], 0.22))
        active = self.rig.data.bones.active
        order = [i for i, p in enumerate(self.parts) if p.dot is not None]
        order.sort(key=lambda i: (picker.live(self.rig, self.parts[i].dot[0].names[0]), i == hover))
        for i in order:
            d, cx, cy = self.parts[i].dot
            n = d.names[0]
            is_live = picker.live(self.rig, n)
            r = d.r * s * (1.35 if i == hover else 1.0)
            sel = all(picker.is_selected(self.rig, x) for x in d.names)
            if sel:
                ring = 2.2 * s if active is not None and active.name == n else 1.6 * s
                _fill(_shape(d.kind, cx, cy, r + ring), (1.0, 1.0, 1.0, 1.0))
            elif is_live or i == hover:
                _fill(_shape(d.kind, cx, cy, r + 1.0 * s), STROKE)
            alpha = 1.0 if (is_live or sel or i == hover) else 0.32
            _fill(_shape(d.kind, cx, cy, r), (*picker.COLORS[d.side], alpha))
        # Footer buttons and legend.
        for i, p in enumerate(self.parts):
            if p.dot is None and p.op in ("rigifier.select_limb", "rigifier.key_selected",
                                          "rigifier.reset_selected", "rigifier.mirror_pose"):
                bx, by, bw, bh = p.box
                _fill(_round_rect(bx, by, bw, bh, 4 * s), (0.38, 0.38, 0.38, 1.0) if hover == i else (0.25, 0.25, 0.25, 1.0))
                _text(bx + bw / 2, by + bh / 2, p.label, 9.5 * s, TEXT, center=True)
        ly = self.legend_y
        lx = x0 + picker.PAD * s + 4 * s
        for kind, name in (("FK", "FK"), ("IK", "IK"), ("POLE", "Pole")):
            _fill(_shape(kind, lx, ly + 3 * s, 3.5 * s), MUTED)
            _text(lx + 6 * s, ly, name, 9 * s, MUTED)
            lx += 40 * s
        # The hovered control's name: pick the side (above, below, right, left) that stays inside
        # the map below the header row AND covers the fewest neighbouring dots.
        if hover is not None and 0 < hover < len(self.parts) and self.parts[hover].dot is not None:
            d, cx, cy = self.parts[hover].dot
            label = picker.friendly(d.names[0])
            blf.size(FONT, 9.5 * s)
            tw, th = blf.dimensions(FONT, label)
            bw_t, bh_t = tw + 10 * s, th + 8 * s
            header_bottom = self.tabs_box[1] - 4 * s
            footer_top = y0 + (picker.FOOT + picker.PAD) * s + 2 * s
            other_dots = [(p.dot[1], p.dot[2], p.dot[0].r * s) for idx, p in enumerate(self.parts)
                          if idx != hover and p.dot is not None]

            def _clamp_box(px_l, py_b):
                px_l = min(max(px_l, x0 + 2 * s), x0 + w - bw_t - 2 * s)
                py_b = max(footer_top, min(py_b, header_bottom - bh_t))
                return px_l, py_b

            def _overlaps(px_l, py_b):
                hits = 0
                for ox, oy, orad in other_dots:
                    if (px_l - orad <= ox <= px_l + bw_t + orad) and (py_b - orad <= oy <= py_b + bh_t + orad):
                        hits += 1
                return hits

            cands = [
                _clamp_box(cx - bw_t / 2, cy + d.r * s + 7 * s),   # above
                _clamp_box(cx - bw_t / 2, cy - d.r * s - bh_t - 7 * s),  # below
                _clamp_box(cx + d.r * s + 8 * s, cy - bh_t / 2),   # right
                _clamp_box(cx - d.r * s - bw_t - 8 * s, cy - bh_t / 2),  # left
            ]
            # Prefer zero-overlap candidates (above first if clear, else below/side)
            bx, by = min(cands, key=lambda pos: (_overlaps(pos[0], pos[1]),
                                                 0 if pos[1] + bh_t <= header_bottom else 1))
            _fill(_round_rect(bx, by, bw_t, bh_t, 4 * s), (0.067, 0.067, 0.067, 0.95))
            _text(bx + 5 * s, by + 4 * s, label, 9.5 * s, TEXT)
        gpu.state.blend_set("NONE")


# Gizmo ------------------------------------------------------------------------------------------

class RIGIFIER_GT_picker(bpy.types.Gizmo):
    bl_idname = "RIGIFIER_GT_picker"
    __slots__ = ("view", "hover")

    def setup(self):
        self.view = None
        self.hover = -1

    def test_select(self, context, location):
        part = self.view.hit(location) if self.view is not None else -1
        self.hover = part
        return part

    def draw(self, context):
        if self.view is not None:
            self.view.draw(self.hover if self.is_highlight else -1)


class RIGIFIER_GGT_picker(bpy.types.GizmoGroup):
    bl_idname = "RIGIFIER_GGT_picker"
    bl_label = "Rigifier Picker"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"PERSISTENT", "SHOW_MODAL_ALL"}

    @classmethod
    def poll(cls, context):
        st = getattr(context.window_manager, "rigifier_picker", None)
        return (st is not None and st.show and context.mode == "POSE"
                and pipeline.is_rig(context.active_object))

    def setup(self, context):
        self.gz = self.gizmos.new(RIGIFIER_GT_picker.bl_idname)
        self.gz.use_tooltip = True
        self.sig = None

    def draw_prepare(self, context):
        try:
            view = View(context, context.active_object)
        except Exception:  # noqa: BLE001 - a broken picker must never break the viewport
            import traceback
            traceback.print_exc()
            self.gz.view = None
            return
        sig = view.signature()
        if sig != self.sig:
            for i, p in enumerate(view.parts):
                props = self.gz.target_set_operator(p.op, index=i)
                for k, v in p.props.items():
                    setattr(props, k, v)
            self.sig = sig
        self.gz.view = view


CLASSES = (RIGIFIER_GT_picker, RIGIFIER_GGT_picker)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    _images.clear()
