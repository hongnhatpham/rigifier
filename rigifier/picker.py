"""Control picker: a map of the rig's controls to click.

It floats in a corner of the 3D view in Pose Mode (Hong's pick, DECISIONS.md), with the same map as
buttons in the Rigifier panel for screens where it is in the way. Both are built from the rig, so
extra parts (ears, a tail) show up on their own. The map is the character's own silhouette seen
from the front, with a dot where each control sits: circles FK, squares IK, diamonds poles; left
blue, right red, middle yellow. Controls of a limb's unused mode (FK while the arm is in IK) dim.
"""

from __future__ import annotations

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, StringProperty

from . import parts, pipeline, snap
from .controls import GEN
from .skeleton import FINGER_BONES

COLORS = {"L": (0.290, 0.525, 0.910), "R": (0.878, 0.345, 0.298), "C": (0.910, 0.702, 0.227)}
# Sizes in pixels at UI scale 1.
WIDTH = 204
PAD = 8
HEAD = 24
FOOT = 40
MAP_MAX_H = 300
GAP = 1.5
RADIUS = {"FK": 4.5, "IK": 5.0, "POLE": 5.0, "HIPS": 6.0, "FINGER": 4.5, "SMALL": 3.5}
ARM_KEYS = ("clavicle", "upperarm", "forearm", "hand", "arm_pole")
LEG_KEYS = ("thigh", "shin", "foot", "knee_pole", "toe")
FACE_KEYS = ("jaw", "eye", "eyelid_upper", "eyelid_lower")


# Names and groups -------------------------------------------------------------------------------

def side_of(name):
    if name.endswith((".L", ".R")):
        return name[-1]
    if ".L_" in name:
        return "L"
    if ".R_" in name:
        return "R"
    return "C"


def _twin_name(name):
    s = side_of(name)
    if s == "C":
        return None
    other = "R" if s == "L" else "L"
    if name.endswith(f".{s}"):
        return name[:-1] + other
    return name.replace(f".{s}_", f".{other}_", 1)


def base_of(name):
    """'c_index_02.L' -> 'index_02'; 'c_leg1_01.L_fk' -> 'leg1_01_fk'."""
    b = name[2:] if name.startswith("c_") else name
    if b.endswith((".L", ".R")):
        return b[:-2]
    return b.replace(".L_", "_").replace(".R_", "_")


def is_finger(name):
    return base_of(name).split("_0")[0] in FINGER_BONES or base_of(name) == "hand_pose"


def is_face_detail(name):
    return base_of(name) in FACE_KEYS


def kind_of(name):
    if name == "c_root":
        return "ROOT"
    if name in ("c_hips", "c_body") or name.endswith("_sim") or base_of(name) == "hand_pose":
        return "HIPS"
    if "pole" in name:
        return "POLE"
    if "_ik" in name:
        return "IK"
    return "FK"


def friendly(name):
    """'c_foot_ik.L' -> 'Foot IK, left'; 'c_tail_03' -> 'Tail 03'."""
    side = {"L": ", left", "R": ", right"}.get(side_of(name), "")
    words = [w for w in base_of(name).split("_") if w]
    words = [w.upper() if w in ("ik", "fk") else str(int(w)) if w.isdigit()
             else {"upperarm": "upper arm"}.get(w, w) for w in words]
    text = " ".join(words)
    return text[:1].upper() + text[1:] + side


def short(name):
    """A label that fits a small button: 'Hand IK', 'Shin', 'Ear 2'."""
    b = base_of(name)
    special = {"root": "Root", "hips": "Hips", "pelvis": "Pelvis", "neck": "Neck", "head": "Head",
               "jaw": "Jaw", "eyelid_upper": "LidU", "eyelid_lower": "LidL", "hand_pose": "Pose",
               "spine_01": "Spine", "spine_02": "Spine", "spine_03": "Chest", "clavicle": "Clav",
               "upperarm_fk": "Arm", "forearm_fk": "Fore", "hand_fk": "Hand", "hand_ik": "IK",
               "arm_pole": "Pole", "thigh_fk": "Thigh", "shin_fk": "Shin", "foot_fk": "Foot",
               "foot_ik": "IK", "knee_pole": "Pole", "toe": "Toe", "eye": "Eye"}
    if b in special:
        return special[b]
    words = b.split("_")
    if words[-1].isdigit():
        return f"{words[0][:4].capitalize()} {int(words[-1])}"
    return b[:5].capitalize()


def controls_of(rig):
    return [b.name for b in rig.data.bones if b.name.startswith("c_") and b.get(GEN)]


def _part_of(rig, name):
    if name in rig.data.bones:
        tag = rig.data.bones[name].get(parts.MOD_TAG)
        if tag:
            return tag.rsplit(".", 1)[0] if tag.endswith((".L", ".R")) else tag
    for p in parts.load(rig):
        if name[2:] in parts.bone_names(p):
            return p["name"]
    return None


def group_of(rig, name):
    """The limb a control belongs to, for Select Limb."""
    side = side_of(name)
    if is_finger(name):
        return ("fingers", side)
    part = _part_of(rig, name)
    if part:
        return ("part", part)
    b = base_of(name)
    if any(b.startswith(k) for k in ARM_KEYS):
        return ("arm", side)
    if any(b.startswith(k) for k in LEG_KEYS):
        return ("leg", side)
    return ("torso", "C")


def live(rig, name):
    """False for controls of a limb's unused mode: FK controls while the limb is in IK, and back."""
    if name in rig.data.bones and rig.data.bones[name].get(parts.MOD_TAG):
        mod = parts.find_module(rig, name)
        if mod is not None:
            ik = parts.is_module_ik(rig, mod)
            if ik is not None:
                if name.endswith("_sim"):
                    return True
                is_ik_ctl = "_ik" in name or "_pole" in name
                is_fk_ctl = "_fk" in name
                if is_ik_ctl or is_fk_ctl:
                    return ik == is_ik_ctl
        return True
    side = side_of(name)
    if side == "C":
        return True
    b = base_of(name)
    for limb, fk, ik in (("arm", ("upperarm_fk", "forearm_fk", "hand_fk"), ("hand_ik", "arm_pole")),
                         ("leg", ("thigh_fk", "shin_fk", "foot_fk"), ("foot_ik", "knee_pole"))):
        if b in fk or b in ik:
            return snap.is_ik(rig, limb, side) == (b in ik)
    return True


# Selection --------------------------------------------------------------------------------------

def _owner(rig, name):
    """Blender 5 keeps pose-mode selection on pose bones; older versions on bones."""
    pb = rig.pose.bones[name]
    return pb if hasattr(pb, "select") else rig.data.bones[name]


def is_selected(rig, name):
    return name in rig.pose.bones and _owner(rig, name).select


def select(rig, names, extend=False):
    """Select controls like a click in the viewport: replace the selection, or with extend toggle
    them. A control in a hidden bone collection is shown, since the animator asked for it."""
    names = [n for n in names if n in rig.pose.bones]
    if not names:
        return
    active = rig.data.bones.active
    off = extend and active is not None and active.name in names and all(is_selected(rig, n) for n in names)
    if not extend:
        for pb in rig.pose.bones:
            _owner(rig, pb.name).select = False
    for n in names:
        b = rig.data.bones[n]
        if b.collections and not any(c.is_visible for c in b.collections):
            b.collections[0].is_visible = True
        b.hide = False
        _owner(rig, n).select = not off
    if not off:
        rig.data.bones.active = rig.data.bones[names[0]]


def selected_controls(rig):
    return [n for n in controls_of(rig) if is_selected(rig, n)]


# Layout -----------------------------------------------------------------------------------------

class Dot:
    __slots__ = ("names", "x", "y", "r", "kind", "side", "weight")

    def __init__(self, names, x, y, kind, side, r, weight):
        self.names, self.x, self.y, self.kind, self.side, self.r, self.weight = names, x, y, kind, side, r, weight


class Map:
    """One tab of the picker: dots and a silhouette, in pixels at UI scale 1 (y up)."""

    def __init__(self, w, h, dots, mask, is_top=False, dense=False):
        self.w, self.h, self.dots, self.mask = w, h, dots, mask
        self.is_top = is_top
        self.dense = dense
        self.texture = None


def _surfaces(rig):
    """Each skinned mesh's vertices (rig space) and triangles, at rest."""
    inv = np.array(rig.matrix_world.inverted())
    out = []
    for ob in pipeline.skinned_meshes(rig):
        me = ob.data
        if not len(me.vertices) or not len(me.loop_triangles):
            continue
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        m = inv @ np.array(ob.matrix_world)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        tri = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", tri)
        out.append((co, tri.reshape(-1, 3)))
    return out


def _mask(flat, w, h):
    """A soft (h, w) mask of triangles already flattened to pixels: (points (n, 2), triangles)."""
    w, h = max(int(math.ceil(w)), 1), max(int(math.ceil(h)), 1)
    mask = np.zeros((h, w), np.float32)
    rng = np.random.default_rng(0)
    for p, tri in flat:
        if len(tri) > 4 * w * h:  # far denser than the mask: its own points cover it
            q = p
            ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
            mask[q[ok, 1].astype(np.int64), q[ok, 0].astype(np.int64)] = 1.0
            continue
        a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
        area = np.abs(np.cross(b - a, c - a)) * 0.5
        k = np.minimum(np.ceil(area * 2.0).astype(np.int64), 300) + 1  # samples per triangle
        idx = np.repeat(np.arange(len(tri)), k)
        u, v = rng.random(len(idx)), rng.random(len(idx))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        q = a[idx] + u[:, None] * (b - a)[idx] + v[:, None] * (c - a)[idx]
        ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        mask[q[ok, 1].astype(np.int64), q[ok, 0].astype(np.int64)] = 1.0
    for _ in range(2):  # soften the edge
        m = np.pad(mask, 1, mode="edge")
        mask = sum(m[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
    return mask


def _relax(dots, w, h, mirror_x=None, mirror_sign=1.0, gap=GAP):
    """Push overlapping dots apart. Heavy dots (FK chain, torso) barely move; IK, poles and parts
    move out of their way. Dots stacked exactly (an IK hand on the FK hand) part sideways, outward."""
    n = len(dots)
    if n < 2:
        return
    P = np.array([[d.x, d.y] for d in dots], float)
    R = np.array([d.r for d in dots])
    M = np.array([d.weight for d in dots])
    S = np.array([{"L": mirror_sign, "R": -mirror_sign}.get(d.side, 0.0) for d in dots])
    for _ in range(120):
        moved = False
        for i in range(n):
            d = P[i + 1:] - P[i]
            dist = np.hypot(d[:, 0], d[:, 1])
            need = R[i] + R[i + 1:] + gap
            for k in np.flatnonzero(dist < need):
                j = i + 1 + k
                if dist[k] < 1e-6:
                    u = np.array([S[j] if S[j] else 0.0, 0.0 if S[j] else -1.0])
                else:
                    u = d[k] / dist[k]
                push = need[k] - dist[k]
                tot = M[i] + M[j]
                P[i] -= u * push * (M[i] / tot)
                P[j] += u * push * (M[j] / tot)
                moved = True
        P[:, 0] = np.clip(P[:, 0], R, w - R)
        P[:, 1] = np.clip(P[:, 1], R, h - R)
        if not moved:
            break
    if mirror_x is not None:  # keep left and right exact mirror images
        index = {(tuple(d.names), d.side): i for i, d in enumerate(dots)}
        for i, d in enumerate(dots):
            if d.side == "L":
                twin = index.get((tuple(_twin_name(x) or x for x in d.names), "R"))
                if twin is not None:
                    off = (abs(P[i, 0] - mirror_x) + abs(P[twin, 0] - mirror_x)) / 2
                    y = (P[i, 1] + P[twin, 1]) / 2
                    P[i] = (mirror_x + mirror_sign * off, y)
                    P[twin] = (mirror_x - mirror_sign * off, y)
    for d, (x, y) in zip(dots, P):
        d.x, d.y = float(x), float(y)


def is_sprawling(rig):
    """True when the rig reads better from above (sprawling creatures) than from the front."""
    bones = rig.data.bones
    if "pelvis" in bones and not rig.get("rf_kind"):
        return False
    if str(rig.get("rf_kind", "")) in ("arachnid", "octopus", "quadruped"):
        return True
    names = [n for n in controls_of(rig) if not is_finger(n)]
    if len(names) < 2:
        return False
    pts = np.array([[bones[n].head_local.x, bones[n].head_local.y, bones[n].head_local.z] for n in names])
    span = pts.max(0) - pts.min(0)
    return bool(max(span[0], span[1]) > 1.05 * max(span[2], 1e-6))


def body_map(rig, surf, view_mode="AUTO", show_all=False, has_face_tab=False):
    """The whole body seen from the front (or from above for sprawling creatures), every control
    but the fingers (and face-detail dots when the dedicated Face tab is active). On dense creature
    rigs (>36 controls), inactive FK dots stay hidden unless `show_all` is enabled."""
    all_names = [n for n in controls_of(rig) if not is_finger(n) and not (has_face_tab and is_face_detail(n))]
    dense = len(all_names) > 36
    if dense and not show_all:
        names = [n for n in all_names if live(rig, n) or n in ("c_root", "c_body")]
    else:
        names = all_names
    use_top = (view_mode == "TOP") or (view_mode == "AUTO" and is_sprawling(rig))

    def proj(arr):
        # True non-mirrored view from above (-Z) with head (-Y) at top: (-x, -y) has det +1,
        # so left (.L, +X) sits on screen-left and right (.R, -X) sits on screen-right.
        return np.stack([-arr[:, 0], -arr[:, 1]], 1) if use_top else arr[:, [0, 2]]

    bones = rig.data.bones
    pts = []
    if names:
        pts.append(np.array([[-bones[n].head_local.x if use_top else bones[n].head_local.x,
                              -bones[n].head_local.y if use_top else bones[n].head_local.z] for n in names]))
    pts += [proj(co) for co, _ in surf]
    allp = np.concatenate([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((1, 2))
    lo, hi = allp.min(0), allp.max(0)
    span = np.maximum(hi - lo, 1e-6)
    lo, hi = lo - span * 0.03, hi + span * 0.03
    span = hi - lo
    inner = WIDTH - 2 * PAD
    k = min(inner / span[0], MAP_MAX_H / span[1])
    w, h = span[0] * k, span[1] * k
    root_band = 10.0  # the root bar sits under the feet

    def px(p):
        return np.stack([(p[:, 0] - lo[0]) * k, (p[:, 1] - lo[1]) * k + root_band], 1)

    mask = _mask([(px(proj(co)), tri) for co, tri in surf], w, h + root_band)
    dots = []
    for n in names:
        kind = kind_of(n)
        if kind == "ROOT":
            continue
        hl = bones[n].head_local
        x, y = px(np.array([[-hl.x if use_top else hl.x, -hl.y if use_top else hl.z]]))[0]
        small = dense or _part_of(rig, n) or base_of(n) in ("eye", "eyelid_upper", "eyelid_lower", "jaw")
        r = RADIUS["SMALL"] if small else RADIUS.get(kind, RADIUS["FK"])
        heavy = kind in ("FK", "HIPS") and not small
        dots.append(Dot([n], x, y, kind, side_of(n), r, 0.15 if heavy else 1.0))
    mid = px(np.array([[0.0, 0.0]]))[0, 0]
    _relax(dots, w, h + root_band, mirror_x=mid, mirror_sign=-1.0 if use_top else 1.0,
           gap=4.5 if use_top else GAP)
    if "c_root" in rig.data.bones:
        dots.append(Dot(["c_root"], w / 2, root_band * 0.45, "ROOT", "C", 3.0, 0.0))
    return Map(w, h + root_band, dots, mask, is_top=use_top, dense=dense)


def _hand_frame(rig, s):
    """Origin and in-plane axes of one hand: y from the wrist to the knuckles, x across."""
    bones = rig.data.bones
    hand = bones.get(f"hand.{s}")
    firsts = [bones[f"c_{f}_01.{s}"].head_local for f in FINGER_BONES if f"c_{f}_01.{s}" in bones]
    if hand is None or len(firsts) < 2:
        return None
    o = np.array(hand.head_local)
    knuckles = np.array([np.array(p) for p in firsts])
    y = knuckles.mean(0) - o
    y /= max(np.linalg.norm(y), 1e-9)
    others = [np.array(bones[f"c_{f}_01.{s}"].head_local) for f in FINGER_BONES[1:] if f"c_{f}_01.{s}" in bones]
    across = (others[0] - others[-1]) if len(others) >= 2 else (knuckles[0] - knuckles[-1])
    x = across - y * (across @ y)
    x /= max(np.linalg.norm(x), 1e-9)
    return o, x, y


def hand_map(rig, surf, s, w, h):
    """One hand flat in a w x h box, fingers up, thumb toward the body's middle (as the hand sits
    on the body map); None when the rig has no fingers on that side."""
    bones = rig.data.bones
    frame = _hand_frame(rig, s)
    if frame is None:
        return None
    o, x, y = frame
    names = [n for n in controls_of(rig) if is_finger(n) and side_of(n) == s]
    names += [n for n in (f"c_hand_fk.{s}", f"c_hand_ik.{s}") if n in bones]
    tips = [np.array(bones[f"{base_of(n)}.{s}"].tail_local) for n in names
            if is_finger(n) and base_of(n) != "hand_pose" and f"{base_of(n)}.{s}" in bones]
    P = np.array([np.array(bones[n].head_local) for n in names] + tips) - o
    thumb = f"c_thumb_01.{s}"
    tx = (np.array(bones[thumb].head_local) - o) @ x if thumb in bones else -1.0
    sgn = -1.0 if ((tx > 0) if s == "L" else (tx < 0)) else 1.0  # the left hand sits right: thumb left
    uv = np.stack([(P @ x) * sgn, P @ y], 1)
    reach = max(float(np.abs(uv).max()), 1e-6)
    lo, hi = uv.min(0) - reach * 0.15, uv.max(0) + reach * 0.15
    span = hi - lo
    k = min(w / span[0], h / span[1])
    x0, y0 = (w - span[0] * k) / 2, (h - span[1] * k) / 2

    def px(q):
        return np.stack([(q[:, 0] - lo[0]) * k + x0, (q[:, 1] - lo[1]) * k + y0], 1)

    near = []
    for co, tri in surf:  # skin within reach of the wrist, past it
        q = co - o
        u, v = (q @ x) * sgn, q @ y
        keep = (u > lo[0]) & (u < hi[0]) & (v > lo[1]) & (v < hi[1]) & (np.abs(q @ np.cross(x, y)) < reach * 0.6)
        t = tri[keep[tri].all(1)]
        if len(t):
            near.append((px(np.stack([u, v], 1)), t))
    dots = []
    for n, (cx, cy) in zip(names, px(uv[:len(names)])):
        kind = kind_of(n)
        dots.append(Dot([n], cx, cy, kind, s, RADIUS["FINGER"] if is_finger(n) else RADIUS[kind],
                        1.0 if kind != "FK" else 0.3))
    _relax(dots, w, h)
    return Map(w, h, dots, _mask(near, w, h))


def face_map(rig, surf, w, h):
    """Zoomed front map of the head and Face Lite controls (head, jaw, eyes, upper/lower eyelids).
    Returns None when the rig has no face-detail controls."""
    bones = rig.data.bones
    detail = [n for n in controls_of(rig) if is_face_detail(n)]
    if not detail or "head" not in bones:
        return None
    names = ["c_head"] + detail if "c_head" in bones else detail
    head = bones["head"]
    hc_x = float(head.head_local.x)
    hz0 = float(head.head_local.z)
    hz1 = float(head.tail_local.z)
    head_h = max(hz1 - hz0, 0.05)
    # Crop tightly around the actual head mesh vertices (excluding neck/shoulders) so the face
    # fills the picker panel cleanly at high zoom.
    head_pts = []
    for co, _ in surf:
        m = (co[:, 2] >= hz0 - 0.10 * head_h) & (co[:, 2] <= hz1 + 0.10 * head_h) & (np.abs(co[:, 0] - hc_x) <= 0.70 * head_h)
        if m.any():
            head_pts.append(co[m][:, [0, 2]])
    if head_pts:
        hp = np.concatenate(head_pts)
        lo = np.array([float(np.percentile(hp[:, 0], 1)), float(np.percentile(hp[:, 1], 1))], dtype=np.float64)
        hi = np.array([float(np.percentile(hp[:, 0], 99)), float(np.percentile(hp[:, 1], 99))], dtype=np.float64)
    else:
        lo = np.array([hc_x - 0.55 * head_h, hz0 - 0.12 * head_h], dtype=np.float64)
        hi = np.array([hc_x + 0.55 * head_h, hz1 + 0.08 * head_h], dtype=np.float64)
    span = np.maximum(hi - lo, 1e-6)
    lo, hi = lo - span * 0.08, hi + span * 0.08
    span = hi - lo
    k = min(w / span[0], h / span[1])
    x0, y0 = (w - span[0] * k) / 2, (h - span[1] * k) / 2

    def px(q):
        return np.stack([(q[:, 0] - lo[0]) * k + x0, (q[:, 1] - lo[1]) * k + y0], 1)

    near = []
    for co, tri in surf:
        xz = co[:, [0, 2]]
        keep = (xz[:, 0] > lo[0]) & (xz[:, 0] < hi[0]) & (xz[:, 1] > lo[1]) & (xz[:, 1] < hi[1])
        t = tri[keep[tri].all(1)]
        if len(t):
            near.append((px(xz), t))
    dots = []
    for n in names:
        b = bones[n]
        base = base_of(n)
        if base == "jaw":
            pos = b.tail_local
        elif base == "head":
            pos = b.head_local.lerp(b.tail_local, 0.78)  # crown of head, cleanly above eyes
        else:
            pos = b.head_local
        cx, cy = px(np.array([[pos.x, pos.z]]))[0]
        if base == "eyelid_upper":
            cy += 13.0
        elif base == "eyelid_lower":
            cy -= 13.0
        kind = kind_of(n)
        r = RADIUS["FK"] + 0.8 if base in ("head", "jaw") else RADIUS["FK"]
        dots.append(Dot([n], cx, cy, kind, side_of(n), r, 0.25 if base in ("head", "eye") else 1.0))
    mid = px(np.array([[hc_x, 0.0]]))[0, 0]
    _relax(dots, w, h, mirror_x=mid)
    return Map(w, h, dots, _mask(near, w, h))


_cache = {}


def maps(rig, view_mode="AUTO", show_all=False):
    """Body, face and hand maps for a rig, rebuilt when its controls, meshes or view options change."""
    has_face = ("head" in rig.data.bones) and any(is_face_detail(n) for n in controls_of(rig))
    all_body = [n for n in controls_of(rig) if not is_finger(n) and not (has_face and is_face_detail(n))]
    live_sig = tuple(live(rig, n) for n in all_body) if (len(all_body) > 36 and not show_all) else ()
    key = (rig.name, rig.data.name, len(rig.data.bones), rig.get("rf_parts", ""),
           tuple(len(o.data.vertices) for o in pipeline.skinned_meshes(rig)),
           view_mode, bool(show_all), live_sig, has_face)
    got = _cache.get(rig.name)
    if got is None or got[0] != key:
        surf = _surfaces(rig)
        body = body_map(rig, surf, view_mode=view_mode, show_all=show_all, has_face_tab=has_face)
        face = face_map(rig, surf, WIDTH - 2 * PAD, body.h) if has_face else None
        hands = {f"HAND_{s}": hand_map(rig, surf, s, WIDTH - 2 * PAD, body.h) for s in ("L", "R")}
        got = (key, {"BODY": body, "FACE": face, **hands})
        _cache[rig.name] = got
    return got[1]


# Operators --------------------------------------------------------------------------------------

TABS = (("BODY", "Body", "The whole body"),
        ("FACE", "Face", "Face controls: jaw, eyes and eyelids"),
        ("HAND_L", "Hand L", "The left hand's fingers"),
        ("HAND_R", "Hand R", "The right hand's fingers"))
VIEW_MODES = (
    ("AUTO", "Auto", "Top view for sprawling creatures, front view for upright bodies"),
    ("FRONT", "Front", "Front view"),
    ("TOP", "Top", "Top-down plan view"),
)


def _rig(context):
    return pipeline.rig_of(context.active_object)


def redraw(context):
    """Changes made from Python do not redraw the viewport on their own; the picker shows them."""
    for area in (context.screen.areas if context.screen else ()):
        if area.type in ("VIEW_3D", "PROPERTIES"):
            area.tag_redraw()


class RIGIFIER_OT_pick(bpy.types.Operator):
    """Select this control. Shift-click adds it to the selection"""

    bl_idname = "rigifier.pick"
    bl_label = "Pick Control"
    bl_options = {"REGISTER", "UNDO"}

    bones: StringProperty()
    extend: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "POSE" and _rig(context) is not None

    def invoke(self, context, event):
        self.extend = event.shift
        return self.execute(context)

    def execute(self, context):
        select(_rig(context), self.bones.split(","), self.extend)
        redraw(context)
        return {"FINISHED"}


class RIGIFIER_OT_select_limb(bpy.types.Operator):
    """Select every control of the selected control's limb (the arm, leg, hand, part or torso)"""

    bl_idname = "rigifier.select_limb"
    bl_label = "Select Limb"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        rig = _rig(context)
        return context.mode == "POSE" and rig is not None and rig.data.bones.active is not None

    def execute(self, context):
        rig = _rig(context)
        active = rig.data.bones.active.name
        group = group_of(rig, active)
        names = [n for n in controls_of(rig) if group_of(rig, n) == group and live(rig, n)]
        select(rig, [active] + [n for n in names if n != active], extend=False)
        redraw(context)
        return {"FINISHED"}


def _rotation_path(pb):
    return {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
        pb.rotation_mode, "rotation_euler")


class RIGIFIER_OT_key_selected(bpy.types.Operator):
    """Key the selected controls on this frame"""

    bl_idname = "rigifier.key_selected"
    bl_label = "Key"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        rig = _rig(context)
        return context.mode == "POSE" and rig is not None

    def execute(self, context):
        rig = _rig(context)
        names = selected_controls(rig)
        for n in names:
            pb = rig.pose.bones[n]
            for path in ("location", _rotation_path(pb), "scale"):
                pb.keyframe_insert(path, group=n)
        redraw(context)
        self.report({"INFO"}, f"Keyed {len(names)} control(s)" if names else "Select controls to key")
        return {"FINISHED"}


class RIGIFIER_OT_reset_selected(bpy.types.Operator):
    """Put the selected controls back to their rest pose"""

    bl_idname = "rigifier.reset_selected"
    bl_label = "Reset"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "POSE" and _rig(context) is not None

    def execute(self, context):
        rig = _rig(context)
        for n in selected_controls(rig):
            pb = rig.pose.bones[n]
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        redraw(context)
        return {"FINISHED"}


MIRROR_PROPS = ("curl", "roll", "bank", "roll_break", "stretch", "sim", "follow",
                "fist", "spread", "thumb_curl", "index_curl", "middle_curl", "ring_curl", "pinky_curl")


def mirror(rig, names):
    """Copy the pose of `names` onto their twins on the other side, mirrored left to right.
    Twins are built as mirror images, so a pose mirrors in each bone's own space."""
    done = []
    for n in names:
        twin = _twin_name(n)
        if twin is None or twin not in rig.pose.bones:
            continue
        a, b = rig.pose.bones[n], rig.pose.bones[twin]
        b.rotation_mode = a.rotation_mode
        x, y, z = a.location
        b.location = (-x, y, z)
        w, qx, qy, qz = a.rotation_quaternion
        b.rotation_quaternion = (w, qx, -qy, -qz)
        ex, ey, ez = a.rotation_euler
        b.rotation_euler = (ex, -ey, -ez)
        ang, ax, ay, az = a.rotation_axis_angle
        b.rotation_axis_angle = (ang, ax, -ay, -az)
        b.scale = a.scale
        for p in MIRROR_PROPS:
            if p in a and p in b:
                b[p] = a[p]
        done.append(twin)
    rig.update_tag()
    return done


class RIGIFIER_OT_mirror_pose(bpy.types.Operator):
    """Copy the selected controls' pose to the other side, mirrored"""

    bl_idname = "rigifier.mirror_pose"
    bl_label = "Mirror"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "POSE" and _rig(context) is not None

    def execute(self, context):
        rig = _rig(context)
        active = rig.data.bones.active
        names = selected_controls(rig)
        if active is not None and side_of(active.name) != "C":  # mirror from the active side only
            names = [n for n in names if side_of(n) == side_of(active.name)]
        done = mirror(rig, names)
        redraw(context)
        self.report({"INFO"}, f"Mirrored {len(done)} control(s)" if done else "Select left or right controls")
        return {"FINISHED"}


class RIGIFIER_OT_picker_tab(bpy.types.Operator):
    """Show the body or the hands"""

    bl_idname = "rigifier.picker_tab"
    bl_label = "Picker Tab"

    tab: EnumProperty(items=TABS)

    def execute(self, context):
        context.window_manager.rigifier_picker.tab = self.tab
        redraw(context)
        return {"FINISHED"}


class RIGIFIER_OT_picker_fold(bpy.types.Operator):
    """Fold the picker away, or open it again"""

    bl_idname = "rigifier.picker_fold"
    bl_label = "Fold Picker"

    def execute(self, context):
        st = context.window_manager.rigifier_picker
        st.folded = not st.folded
        redraw(context)
        return {"FINISHED"}


class RIGIFIER_OT_picker_view(bpy.types.Operator):
    """Switch the picker between Front and Top-down projection"""

    bl_idname = "rigifier.picker_view"
    bl_label = "Picker View"

    mode: StringProperty(default="")

    def execute(self, context):
        st = context.window_manager.rigifier_picker
        if self.mode in ("AUTO", "FRONT", "TOP"):
            st.view_mode = self.mode
        else:
            st.view_mode = {"AUTO": "FRONT", "FRONT": "TOP", "TOP": "AUTO"}.get(st.view_mode, "AUTO")
        _cache.clear()
        redraw(context)
        return {"FINISHED"}


class RIGIFIER_OT_picker_show_all(bpy.types.Operator):
    """Show or hide inactive FK controls on dense rigs"""

    bl_idname = "rigifier.picker_show_all"
    bl_label = "Show All Controls"

    def execute(self, context):
        st = context.window_manager.rigifier_picker
        st.show_all = not st.show_all
        redraw(context)
        return {"FINISHED"}


class RIGIFIER_OT_picker_face_macro(bpy.types.Operator):
    """Toggle a Face Lite macro (Blink, Wink L, Wink R) directly from the floating Face picker"""

    bl_idname = "rigifier.picker_face_macro"
    bl_label = "Face Macro"
    bl_options = {"REGISTER", "UNDO"}

    prop: StringProperty(default="blink")

    def execute(self, context):
        rig = context.active_object
        if rig is None or rig.type != "ARMATURE":
            return {"CANCELLED"}
        pb = rig.pose.bones.get("c_head")
        if pb is None or self.prop not in pb:
            return {"CANCELLED"}
        cur = float(pb[self.prop])
        pb[self.prop] = 0.0 if cur >= 0.5 else 1.0
        rig.update_tag()
        if context.view_layer is not None:
            context.view_layer.update()
        redraw(context)
        return {"FINISHED"}


class RIGIFIER_OT_picker_still(bpy.types.Operator):
    """Rigifier picker"""

    bl_idname = "rigifier.picker_still"
    bl_label = "Picker"

    def execute(self, context):  # a click on the picker's background must not reach the viewport
        return {"FINISHED"}


class PickerState(bpy.types.PropertyGroup):
    show: BoolProperty(name="Floating Picker", default=True,
                       description="Show the control picker in the corner of the 3D view in Pose Mode")
    tab: EnumProperty(items=TABS, default="BODY")
    folded: BoolProperty(default=False)
    view_mode: EnumProperty(items=VIEW_MODES, default="AUTO")
    show_all: BoolProperty(name="All", default=False,
                           description="Show all controls including inactive FK chains on dense rigs")


# Panel fallback ---------------------------------------------------------------------------------

# The humanoid as five columns: the right side, the middle, the left side (as seen from the front);
# FK chains outside, IK and poles inside. "{}" is the side.
PANEL_ROWS = (
    (None, None, "c_head", None, None),
    ("c_eyelid_upper.R", "c_eye.R", "c_jaw", "c_eye.L", "c_eyelid_upper.L"),
    ("c_eyelid_lower.R", None, "c_neck", None, "c_eyelid_lower.L"),
    ("c_upperarm_fk.R", "c_clavicle.R", "c_spine_03", "c_clavicle.L", "c_upperarm_fk.L"),
    ("c_forearm_fk.R", "c_arm_pole.R", "c_spine_02", "c_arm_pole.L", "c_forearm_fk.L"),
    ("c_hand_fk.R", "c_hand_ik.R", "c_spine_01", "c_hand_ik.L", "c_hand_fk.L"),
    (None, "c_thigh_fk.R", "c_hips", "c_thigh_fk.L", None),
    ("c_knee_pole.R", "c_shin_fk.R", "c_pelvis", "c_shin_fk.L", "c_knee_pole.L"),
    ("c_foot_ik.R", "c_foot_fk.R", None, "c_foot_fk.L", "c_foot_ik.L"),
    (None, "c_toe.R", "c_root", "c_toe.L", None),
)
PANEL_LABELS = {"spine_01": "Spine 1", "spine_02": "Spine 2", "spine_03": "Chest", "upperarm_fk": "Arm",
                "forearm_fk": "Fore", "hand_fk": "Hand", "hand_ik": "IK", "foot_ik": "IK"}


def _button(layout, rig, names, text):
    sub = layout.row(align=True)
    sub.enabled = all(live(rig, n) for n in names)
    op = sub.operator("rigifier.pick", text=text, depress=all(is_selected(rig, n) for n in names))
    op.bones = ",".join(names)


def draw_panel(layout, context, rig):
    """The picker as buttons: the humanoid laid out like the body, a row per extra part, the
    fingers as letters."""
    bones = rig.data.bones
    st = context.window_manager.rigifier_picker
    m = maps(rig, view_mode=st.view_mode, show_all=st.show_all)
    body = m["BODY"]
    if rig.get("rf_kind") or body.is_top or body.dense:
        row = layout.row(align=True)
        row.prop(st, "view_mode", expand=True)
        if body.dense:
            layout.prop(st, "show_all", text="Show All Controls")
    placed = set()
    col = layout.column(align=True)
    for cells in PANEL_ROWS:
        if not any(c and c in bones for c in cells):
            continue
        row = col.row(align=True)
        for c in cells:
            if c and c in bones:
                _button(row, rig, [c], PANEL_LABELS.get(base_of(c), short(c)))
                placed.add(c)
            else:
                row.label(text="")
    # Parts (and anything else the template does not know): the right twin, the name, the left.
    rest = [n for n in controls_of(rig) if n not in placed and not is_finger(n)]
    groups = {}
    for n in rest:
        g = group_of(rig, n)
        key = g[1] if g[0] == "part" else friendly(n).split(",")[0]
        groups.setdefault(key, []).append(n)
    for key, names in groups.items():
        row = col.row(align=True)
        for s in ("R", "C", "L"):
            chain = sorted(n for n in names if side_of(n) == s)
            if s == "C" and not chain:
                row.label(text=key.capitalize())
            for n in chain:
                _button(row, rig, [n], str(int(base_of(n).rsplit("_", 1)[1])) if base_of(n)[-1].isdigit()
                        else short(n))
    if m["HAND_L"] is not None or m["HAND_R"] is not None:
        box = layout.column(align=True)
        for s, label in (("R", "Right"), ("L", "Left")):
            row = box.row(align=True)
            row.label(text=label)
            for f in FINGER_BONES:
                chain = [f"c_{f}_0{i}.{s}" for i in (1, 2, 3) if f"c_{f}_0{i}.{s}" in rig.data.bones]
                if chain:
                    op = row.operator("rigifier.pick", text=f[0].upper(),
                                      depress=all(is_selected(rig, n) for n in chain))
                    op.bones = ",".join(chain)
    row = layout.row(align=True)
    row.operator("rigifier.select_limb", text="Limb")
    row.operator("rigifier.key_selected", text="Key")
    row.operator("rigifier.reset_selected", text="Reset")
    row.operator("rigifier.mirror_pose", text="Mirror")


CLASSES = (
    PickerState,
    RIGIFIER_OT_pick,
    RIGIFIER_OT_select_limb,
    RIGIFIER_OT_key_selected,
    RIGIFIER_OT_reset_selected,
    RIGIFIER_OT_mirror_pose,
    RIGIFIER_OT_picker_tab,
    RIGIFIER_OT_picker_fold,
    RIGIFIER_OT_picker_view,
    RIGIFIER_OT_picker_show_all,
    RIGIFIER_OT_picker_face_macro,
    RIGIFIER_OT_picker_still,
)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.rigifier_picker = bpy.props.PointerProperty(type=PickerState)
    from . import picker_view
    picker_view.register()


def unregister():
    from . import picker_view
    picker_view.unregister()
    del bpy.types.WindowManager.rigifier_picker
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
