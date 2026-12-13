"""The floating picker in the 3D view: one gizmo draws the whole panel and tells which part the
mouse is over; each part (a control, a tab, a button, the background) runs its own operator."""

from __future__ import annotations

import math

import blf
import bpy
import gpu
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader

from . import motion, picker, pipeline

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
    """Triangles of a convex polygon, fanned from its centroid to avoid acute sliver seams."""
    n = len(pts)
    if n < 3:
        return []
    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n
    center = (cx, cy)
    out = []
    for i in range(n):
        out += [center, pts[i], pts[(i + 1) % n]]
    return out


def _quad(x, y, w, h):
    if w <= 0.0 or h <= 0.0:
        return []
    return [(x, y), (x + w, y), (x + w, y + h), (x, y), (x + w, y + h), (x, y + h)]


def _round_rect(x, y, w, h, r):
    """Rounded rectangle decomposed into axis-aligned quads and local corner fans so no acute
    diagonal triangle ever spans the panel (which caused hairline blend seams in alpha mode)."""
    r = max(min(r, w / 2, h / 2), 0.0)
    if r <= 1e-4:
        return _quad(x, y, w, h)
    out = []
    # Center strip (full width, inset vertically by r) + top and bottom horizontal bars
    out += _quad(x, y + r, w, h - 2 * r)
    out += _quad(x + r, y, w - 2 * r, r)
    out += _quad(x + r, y + h - r, w - 2 * r, r)
    # Four quarter-circle corner fans centered at each corner arc center
    for cx, cy, a0 in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0),
                       (x + r, y + h - r, 90), (x + r, y + r, 180)):
        c = (cx, cy)
        arc = [(cx + r * math.cos(math.radians(a0 + i * 15)),
                cy + r * math.sin(math.radians(a0 + i * 15))) for i in range(7)]
        for i in range(6):
            out += [c, arc[i], arc[i + 1]]
    return out


def _stroke_strip(pts, thickness, color, closed=False):
    """Draw a thin anti-aliased polyline strip as quads (avoids GPU line-width quirks)."""
    n = len(pts)
    if n < 2:
        return
    segs = n if closed else n - 1
    tris = []
    half = thickness * 0.5
    for i in range(segs):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        ln = math.hypot(dx, dy)
        if ln < 1e-5:
            continue
        nx, ny = -dy / ln * half, dx / ln * half
        a, b = (x0 + nx, y0 + ny), (x0 - nx, y0 - ny)
        c, d = (x1 - nx, y1 - ny), (x1 + nx, y1 + ny)
        tris += [a, b, c, a, c, d]
    _fill(tris, color)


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

    def __init__(self, context, rig, dock_left=None):
        self.rig = rig
        st = context.window_manager.rigifier_picker
        s = context.preferences.system.ui_scale
        region = context.region
        left, right = 0, region.width
        if context.preferences.system.use_region_overlap:
            for r in context.area.regions:
                if r.type == "UI" and r.width > 1:
                    right -= r.width
                elif r.type == "TOOLS" and r.width > 1:
                    left += r.width
        maps = picker.maps(rig, view_mode=st.view_mode, show_all=st.show_all)
        tab = st.tab if maps.get(st.tab) is not None else "BODY"
        self.tab, self.folded = tab, st.folded
        self.view_mode, self.show_all = st.view_mode, st.show_all
        self.map = maps[tab]
        self.tabs = [(t, name) for t, name, _ in picker.TABS if maps.get(t) is not None]
        self.has_hand = len(self.tabs) > 1
        self.show_creature_bar = (not self.has_hand) and bool(rig.get("rf_kind") or self.map.is_top or self.map.dense)
        area_h = maps["BODY"].h  # every tab keeps the body's height, so the panel does not jump
        height = picker.HEAD + area_h + picker.FOOT + 2 * picker.PAD
        room = min((right - left) * .26 / picker.WIDTH, region.height / (height + 60))
        self.s = s = min(s, max(.86 * s, room))
        m = 10 * s
        w = picker.WIDTH * s
        h = height * s
        if dock_left is None:
            # Pick a corner once. The picker must stay put while the character moves.
            def covered(x):
                return sum(x - m < p.x < x + w + m and 0 < p.y < h + 2 * m for p in dots)

            dots = [p for bone in rig.data.bones if bone.name.startswith("c_")
                    if (p := location_3d_to_region_2d(region, context.region_data,
                                                    rig.matrix_world @ bone.head_local)) is not None]
            dock_left = covered(left + m) < covered(right - m - w)
        self.dock_left = dock_left
        y0 = 4 * m if dock_left else m  # Blender's last-operation panel occupies the lower left.
        self.parts = [Part("rigifier.picker_still", {}, None)]  # 0: the background
        if self.folded:
            w, h = 74 * s, 22 * s
            self.box = (left + m if dock_left else right - m - w, y0, w, h)
            self.parts[0].box = self.box
            self.parts.append(Part("rigifier.picker_fold", {}, self.box, label="Picker"))
            return
        x0 = left + m if dock_left else right - m - w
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
        # Face tab quick-toggle pills for Blink / Wink L / Wink R directly above the footer.
        if self.tab == "FACE" and "c_head" in rig.pose.bones:
            ch = rig.pose.bones["c_head"]
            face_macros = [(p, lbl) for p, lbl in (("blink_R", "Wink R"), ("blink", "Blink"), ("blink_L", "Wink L")) if p in ch]
            if face_macros:
                mw_b = (w - 2 * picker.PAD * s - 4 * s * (len(face_macros) - 1)) / len(face_macros)
                my_b = by + 21 * s
                for i, (prop_name, lbl) in enumerate(face_macros):
                    self.parts.append(Part("rigifier.picker_face_macro", {"prop": prop_name},
                                           (x0 + picker.PAD * s + i * (mw_b + 4 * s), my_b, mw_b, 16 * s), label=lbl))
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
        # Subtle facial feature guides and micro-labels on the zoomed Face tab so every eyelid,
        # eye, jaw and head control is readable at a glance without hovering.
        if self.tab == "FACE":
            guide_col = (1.0, 1.0, 1.0, 0.20)
            dot_pos = {}
            for p in self.parts:
                if p.dot is not None:
                    dot_pos[p.dot[0].names[0]] = (p.dot[1], p.dot[2])
            for side_tag in ("L", "R"):
                ep = dot_pos.get(f"c_eye.{side_tag}")
                if ep is not None:
                    ex, ey = ep
                    rx, ry = 13.0 * s, 6.0 * s
                    almond = [(ex + rx * math.cos(a), ey + ry * math.sin(a))
                              for a in [math.radians(k * 20) for k in range(18)]]
                    _stroke_strip(almond, 1.1 * s, guide_col, closed=True)
                    brow = [(ex + rx * 1.15 * math.cos(math.radians(a)),
                             ey + 18.0 * s + 3.5 * s * math.sin(math.radians(a)))
                            for a in (155, 130, 105, 80, 55, 25)]
                    _stroke_strip(brow, 1.2 * s, guide_col, closed=False)
            eye_l, eye_r = dot_pos.get("c_eye.L"), dot_pos.get("c_eye.R")
            jaw_p = dot_pos.get("c_jaw")
            if eye_l and eye_r:
                nx = 0.5 * (eye_l[0] + eye_r[0])
                ny_top = 0.5 * (eye_l[1] + eye_r[1]) + 2.0 * s
                ny_bot = (jaw_p[1] + 24.0 * s) if jaw_p else (ny_top - 26.0 * s)
                _stroke_strip([(nx, ny_top), (nx - 2.5 * s, ny_bot + 2 * s),
                               (nx, ny_bot), (nx + 2.5 * s, ny_bot + 2 * s)], 1.1 * s, guide_col)
            if jaw_p:
                jx, jy = jaw_p
                mw = 18.0 * s
                mouth = [(jx - mw, jy + 13.0 * s), (jx - mw * 0.45, jy + 10.5 * s),
                         (jx, jy + 10.0 * s), (jx + mw * 0.45, jy + 10.5 * s), (jx + mw, jy + 13.0 * s)]
                _stroke_strip(mouth, 1.2 * s, guide_col)
            # Readable labels beside each face dot (hide the hovered dot's own label so its tooltip never overlaps it)
            lbl_col = (0.84, 0.84, 0.84, 0.90)
            lbl_sz = 9.5 * s
            hovered_nm = (self.parts[hover].dot[0].names[0]
                          if (hover is not None and 0 < hover < len(self.parts) and self.parts[hover].dot is not None)
                          else None)
            face_label_rects = []
            blf.size(FONT, lbl_sz)
            for nm, (dx, dy) in dot_pos.items():
                if nm == hovered_nm:
                    continue
                base = picker.base_of(nm)
                side = picker.side_of(nm)
                tag = {"eyelid_upper": "Up", "eye": "Eye", "eyelid_lower": "Lo",
                       "head": "Head", "jaw": "Jaw"}.get(base)
                if not tag:
                    continue
                tw, th = blf.dimensions(FONT, tag)
                if side == "L":
                    off_x = 18.5 * s if base == "eye" else 14.5 * s
                    lx_t, ly_t = dx + off_x, dy - th * 0.45
                elif side == "R":
                    off_x = 18.5 * s if base == "eye" else 14.5 * s
                    lx_t, ly_t = dx - off_x - tw, dy - th * 0.45
                elif base == "head":
                    lx_t, ly_t = dx - tw / 2, dy + 10.0 * s
                else:
                    lx_t, ly_t = dx - tw / 2, dy - 12.0 * s - th * 0.5
                _text(lx_t, ly_t, tag, lbl_sz, lbl_col)
                face_label_rects.append((lx_t, ly_t, tw, th))
        else:
            face_label_rects = []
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
        # Footer buttons, Face tab quick-macro pills, and legend.
        ch_pb = self.rig.pose.bones.get("c_head") if self.tab == "FACE" else None
        for i, p in enumerate(self.parts):
            if p.dot is None and p.op == "rigifier.picker_face_macro":
                bx, by, bw, bh = p.box
                active_m = ch_pb is not None and float(ch_pb.get(p.props.get("prop", ""), 0.0)) >= 0.5
                col_m = ((0.30, 0.55, 0.78, 1.0) if active_m
                         else ((0.38, 0.38, 0.38, 1.0) if hover == i else (0.23, 0.23, 0.26, 0.95)))
                _fill(_round_rect(bx, by, bw, bh, 4 * s), col_m)
                _text(bx + bw / 2, by + bh / 2, p.label, 8.8 * s, TEXT, center=True)
            elif p.dot is None and p.op in ("rigifier.select_limb", "rigifier.key_selected",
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
            bw_t, bh_t = tw * 1.04 + 12 * s, th + 8 * s
            header_bottom = self.tabs_box[1] - 4 * s
            footer_top = y0 + (picker.FOOT + picker.PAD) * s + 2 * s
            other_dots = [(p.dot[1], p.dot[2], p.dot[0].r * s) for idx, p in enumerate(self.parts)
                          if idx != hover and p.dot is not None]
            other_dots += [(ox, oy, od.r * s) for od, ox, oy in self.dim]
            pad_d = 3.5 * s
            inset = picker.PAD * s

            def _clamp_box(px_l, py_b):
                px_l = min(max(px_l, x0 + inset), x0 + w - bw_t - inset)
                py_b = max(footer_top, min(py_b, header_bottom - bh_t))
                return px_l, py_b

            def _overlaps(px_l, py_b):
                hits = 0
                if (px_l - d.r * s - 2 * s <= cx <= px_l + bw_t + d.r * s + 2 * s
                        and py_b - d.r * s - 2 * s <= cy <= py_b + bh_t + d.r * s + 2 * s):
                    hits += 10
                for ox, oy, orad in other_dots:
                    if (px_l - orad - pad_d <= ox <= px_l + bw_t + orad + pad_d
                            and py_b - orad - pad_d <= oy <= py_b + bh_t + orad + pad_d):
                        hits += 1
                for rx, ry, rw, rh in face_label_rects:
                    if not (px_l + bw_t + 2 * s < rx or rx + rw + 2 * s < px_l
                            or py_b + bh_t + 2 * s < ry or ry + rh + 2 * s < py_b):
                        hits += 3
                return hits

            gap_y = d.r * s + 7 * s
            gap_x = d.r * s + 8 * s
            cands = [
                _clamp_box(cx - bw_t / 2, cy + gap_y),                      # above
                _clamp_box(cx - bw_t / 2, cy - bh_t - gap_y),               # below
                _clamp_box(cx + gap_x, cy - bh_t / 2),                      # right
                _clamp_box(cx - bw_t - gap_x, cy - bh_t / 2),               # left
                _clamp_box(cx + gap_x, cy + gap_y),                         # top-right
                _clamp_box(cx - bw_t - gap_x, cy + gap_y),                  # top-left
                _clamp_box(cx + gap_x, cy - bh_t - gap_y),                  # bottom-right
                _clamp_box(cx - bw_t - gap_x, cy - bh_t - gap_y),           # bottom-left
                _clamp_box(x0 + (w - bw_t) / 2, header_bottom - bh_t),      # clean top banner
                _clamp_box(x0 + (w - bw_t) / 2, footer_top),                # clean bottom banner
            ]
            # Pick candidate with fewest overlapping dots, breaking ties by proximity to hovered dot.
            bx, by = min(cands, key=lambda pos: (_overlaps(pos[0], pos[1]),
                                                 math.hypot(pos[0] + bw_t / 2 - cx, pos[1] + bh_t / 2 - cy)))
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
                and pipeline.is_rig(context.active_object) and not motion.is_playing(context.active_object))

    def setup(self, context):
        self.gz = self.gizmos.new(RIGIFIER_GT_picker.bl_idname)
        self.gz.use_tooltip = True
        self.sig = None

    def draw_prepare(self, context):
        try:
            prev = self.gz.view
            dock = prev.dock_left if prev and prev.rig == context.active_object else None
            view = View(context, context.active_object, dock)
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
