"""N-joint IK/FK limb module (2..12+ segments) with pole target, space switching, auto-stretch,
and optional hand or reverse-foot end-effector sub-modules."""

from __future__ import annotations

import math

import numpy as np
from mathutils import Quaternion, Vector

from . import base, register_handler

CON = "rf "
GEN = "rf_gen"
END_EFFECTORS = ("none", "foot", "hand")


def _end_effector(mod: dict) -> str:
    ee = str(mod.get("end_effector") or "none").lower()
    return ee if ee in END_EFFECTORS else "none"


def _segment_names(mod: dict) -> list[str]:
    suf = base.suffix_of(mod)
    return [f"{mod['name']}_{i:02d}{suf}" for i in range(1, len(mod["joints"]))]


def _hand_name(mod: dict) -> str:
    return f"{mod['name']}_hand{base.suffix_of(mod)}"


def _foot_names(mod: dict) -> tuple[str, str]:
    suf = base.suffix_of(mod)
    return f"{mod['name']}_foot{suf}", f"{mod['name']}_toe{suf}"


def _resolve_hand_tail(prev_head: Vector, wrist: Vector, end_joints, height: float) -> Vector:
    ejs = list(end_joints) if end_joints else []
    if len(ejs) >= 1:
        return Vector(ejs[0])
    seg_vec = wrist - prev_head
    last_len = seg_vec.length
    d = seg_vec.normalized() if last_len > 1e-6 else Vector((0.0, 0.0, -1.0))
    return wrist + d * max(0.25 * last_len, 0.06 * height)


def _resolve_foot_points(ankle: Vector, end_joints, height: float) -> tuple[Vector, Vector, Vector]:
    floor_z = 0.0 if 0.0 <= ankle.z <= 0.15 * height else ankle.z - 0.03 * height
    ejs = list(end_joints) if end_joints else []
    if len(ejs) >= 1:
        ball = Vector(ejs[0])
    else:
        ball = Vector((ankle.x, ankle.y - 0.09 * height, floor_z))
    if len(ejs) >= 2:
        toe_tip = Vector(ejs[1])
    else:
        fwd_xy = Vector((ball.x - ankle.x, ball.y - ankle.y, 0.0))
        if fwd_xy.length > 1e-6:
            toe_tip = ball + fwd_xy.normalized() * (0.05 * height)
        else:
            toe_tip = Vector((ankle.x, ankle.y - 0.14 * height, floor_z))
    if len(ejs) >= 3:
        heel = Vector(ejs[2])
    else:
        fwd_xy = Vector((toe_tip.x - ankle.x, toe_tip.y - ankle.y, 0.0))
        back_dir = -fwd_xy.normalized() if fwd_xy.length > 1e-6 else Vector((0.0, 1.0, 0.0))
        heel_z = min(ball.z, toe_tip.z, floor_z)
        heel = Vector((
            ankle.x + back_dir.x * 0.04 * height,
            ankle.y + back_dir.y * 0.04 * height,
            heel_z,
        ))
    return ball, toe_tip, heel


# --- math helpers ------------------------------------------------------------------------------


def _signed_angle(u: Vector, v: Vector, normal: Vector) -> float:
    if u.length < 1e-9 or v.length < 1e-9:
        return 0.0
    a = u.angle(v)
    if u.cross(v).dot(normal) > 0.0:
        a = -a
    return a


def _limb_bend_plane(joints: list[list[float]], bend_back: bool = False) -> tuple[Vector, Vector]:
    """Return (bend_dir, plane_normal) for an N-segment limb.

    `bend_dir` is a unit vector perpendicular to the root-to-tip chord pointing toward the pole side
    (flipped when `bend_back` is True). `plane_normal = chord_hat x bend_dir` is the hinge axis.
    """
    pts = [Vector(p) for p in joints]
    chord = pts[-1] - pts[0]
    c_len = chord.length
    c_hat = chord.normalized() if c_len > 1e-6 else Vector((0.0, 0.0, -1.0))

    offs = []
    for p in pts[1:-1]:
        rel = p - pts[0]
        offs.append(rel - c_hat * rel.dot(c_hat))

    M = np.zeros((3, 3), dtype=np.float64)
    for o in offs:
        arr = np.array([o.x, o.y, o.z], dtype=np.float64)
        M += np.outer(arr, arr)

    eigvals, eigvecs = np.linalg.eigh(M)
    spread = math.sqrt(max(float(eigvals[-1]), 0.0))

    if spread > 1e-4 * max(c_len, 1e-4):
        bend = Vector(eigvecs[:, -1].tolist())
        bend = bend - c_hat * bend.dot(c_hat)
        if bend.length > 1e-9:
            bend.normalize()
        else:
            bend = None
    else:
        bend = None

    if bend is not None:
        total_off = Vector((0.0, 0.0, 0.0))
        max_off = 0.0
        for o in offs:
            total_off += o
            max_off = max(max_off, o.length)
        if total_off.length > 0.2 * max_off:
            if bend.dot(total_off) < 0.0:
                bend = -bend
        else:
            # Symmetric zigzag (e.g. digitigrade leg): orient toward the first non-zero bend joint.
            for o in offs:
                if o.length > 1e-5 * max(c_len, 1e-4):
                    if bend.dot(o) < 0.0:
                        bend = -bend
                    break
    else:
        for cand in (Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((1.0, 0.0, 0.0))):
            proj = cand - c_hat * cand.dot(c_hat)
            if proj.length > 1e-3:
                bend = proj.normalized()
                break

    if bend_back:
        bend = -bend

    plane_normal = c_hat.cross(bend)
    if plane_normal.length > 1e-9:
        plane_normal.normalize()
    else:
        plane_normal = Vector((1.0, 0.0, 0.0))
    return bend, plane_normal


def _chain_midpoint(pts: list[Vector]) -> Vector:
    """Midpoint along the limb chain (the middle joint for N=2, arc-length midpoint for N>2)."""
    if len(pts) == 3:
        return pts[1].copy()
    seg_lens = [(pts[i + 1] - pts[i]).length for i in range(len(pts) - 1)]
    total = sum(seg_lens)
    if total < 1e-9:
        return pts[len(pts) // 2].copy()
    half = 0.5 * total
    acc = 0.0
    for i, sl in enumerate(seg_lens):
        if acc + sl >= half and sl > 1e-9:
            t = (half - acc) / sl
            return pts[i].lerp(pts[i + 1], t)
        acc += sl
    return pts[len(pts) // 2].copy()


def _pole_axis(first_bone, last_bone, pole_head: Vector) -> Vector:
    """Armature-space vector perpendicular to `first_bone` that Blender's IK aligns to the pole."""
    chord = last_bone.tail_local - first_bone.head_local
    v_pole = pole_head - first_bone.head_local
    v0 = first_bone.tail_local - first_bone.head_local
    pole_normal = chord.cross(v_pole)
    axis = pole_normal.cross(v0)
    # Vector triple product: proj_perp_chord((chord x v_pole) x v0) = (chord . v0) * proj_perp_chord(v_pole).
    # Flip when the first segment points backward relative to the chord (e.g. an arching spider femur).
    if chord.dot(v0) < 0.0:
        axis = -axis
    return axis


def _pole_angle(first_bone, last_bone, pole_head: Vector) -> float:
    """Exact IK pole angle keeping any N-segment chain in its rest pose."""
    v0 = first_bone.tail_local - first_bone.head_local
    axis = _pole_axis(first_bone, last_bone, pole_head)
    if axis.length < 1e-9 or v0.length < 1e-9:
        return 0.0
    x_axis = first_bone.matrix_local.to_3x3().col[0]
    return _signed_angle(x_axis, axis, v0)


# --- context helper fallbacks ------------------------------------------------------------------


def _con(ctx, pbone, kind: str):
    if ctx.con is not None:
        return ctx.con(pbone, kind)
    c = pbone.constraints.new(kind)
    c.name = CON + kind.lower()
    return c


def _prop(ctx, pbone, name: str, value, description: str, lo=None, hi=None, angle: bool = False):
    if ctx.prop is not None:
        ctx.prop(pbone, name, value, description, lo, hi, angle)
        return
    pbone[name] = value
    kw = {"description": description}
    if lo is not None:
        kw.update(min=lo, max=hi, soft_min=lo, soft_max=hi)
    if angle:
        kw["subtype"] = "ANGLE"
    pbone.id_properties_ui(name).update(**kw)


def _add_driver(ctx, fc, expr: str, variables: dict[str, str]):
    if ctx.driver is not None:
        try:
            ctx.driver(fc, expr, variables)
            return fc.driver
        except TypeError:
            ctx.driver(fc, expr, ctx.rig, variables)
            return fc.driver
    drv = fc.driver
    drv.type = "SCRIPTED"
    for name, path in variables.items():
        v = drv.variables.new()
        v.name = name
        v.type = "SINGLE_PROP"
        v.targets[0].id_type = "OBJECT"
        v.targets[0].id = ctx.rig
        v.targets[0].data_path = path
    drv.expression = expr
    return drv


def _switch(ctx, con, prop_bone: str):
    if ctx.switch is not None:
        ctx.switch(con, prop_bone)
        return
    fc = con.driver_add("influence")
    drv = fc.driver
    drv.type = "AVERAGE"
    var = drv.variables.new()
    var.name = "ik"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "OBJECT"
    var.targets[0].id = ctx.rig
    var.targets[0].data_path = f'pose.bones["{prop_bone}"]["ik"]'


def _distance_var(drv, rig, name: str, bone_a: str, bone_b: str) -> None:
    v = drv.variables.new()
    v.name = name
    v.type = "LOC_DIFF"
    for t, bname in zip(v.targets, (bone_a, bone_b)):
        t.id = rig
        t.bone_target = bname


def _flat(ctx: base.BuildContext, name: str, head: Vector, forward: Vector, parent: str | None = None):
    if ctx.flat is not None and (parent is None or parent in ctx.made):
        return ctx.flat(name, head, forward, parent)
    eb = ctx.eb
    b = eb.new(name)
    b.head = head.copy()
    b.tail = head + forward
    b.align_roll(Vector((0.0, 0.0, 1.0)))
    b.use_deform = False
    b[GEN] = 1
    if parent is not None:
        b.parent = ctx.made.get(parent) or eb[parent]
    ctx.made[name] = b
    return b


def _resolve_ctl_parent(eb, mod: dict) -> str | None:
    parent = mod.get("parent") or "root"
    cand = f"c_{parent}"
    if cand in eb:
        return cand
    if parent in eb:
        return parent
    if "c_root" in eb:
        return "c_root"
    if "root" in eb:
        return "root"
    return None


def _resolve_pose_target(bones, name: str, fallback: str | None = None) -> str | None:
    if name in bones:
        return name
    if fallback and fallback in bones:
        return fallback
    return None


# --- module handler ----------------------------------------------------------------------------


class _LimbHandler:
    def bone_names(self, mod: dict) -> list[str]:
        m = base.normalize(mod)
        segs = _segment_names(m)
        ee = _end_effector(m)
        if ee == "hand":
            return segs + [_hand_name(m)]
        if ee == "foot":
            foot_name, toe_name = _foot_names(m)
            return segs + [foot_name, toe_name]
        return segs

    def build_deform(self, arm, mod: dict, height: float) -> list:
        m = base.normalize(mod)
        eb = arm.edit_bones
        seg_names = _segment_names(m)
        js = [Vector(j) for j in m["joints"]]
        _, plane_normal = _limb_bend_plane(m["joints"], bend_back=bool(m.get("bend_back", False)))
        prev = eb.get(m.get("parent") or "root") or eb.get("root")
        created = []
        for i, name in enumerate(seg_names):
            b = eb.new(name)
            head = js[i].copy()
            tail = js[i + 1].copy()
            if (tail - head).length < 1e-6:
                tail = head + Vector((0.0, 0.0, -0.05 * height))
            b.head = head
            b.tail = tail
            d = (tail - head).normalized()
            # Align local X to the limb's bend plane normal so every hinge bends about local X.
            z = plane_normal.cross(d)
            if z.length > 1e-3:
                z.normalize()
            else:
                z = base.default_roll_z(head, tail)
            base.tag_deform(b, name, m, z)
            b.parent = prev
            b.use_connect = i > 0
            prev = b
            created.append(b)

        ee = _end_effector(m)
        if ee == "hand" and prev is not None:
            hand_name = _hand_name(m)
            hand_tail = _resolve_hand_tail(prev.head, prev.tail, m.get("end_joints"), height)
            hb = eb.new(hand_name)
            hb.head = prev.tail.copy()
            hb.tail = hand_tail.copy()
            if (hb.tail - hb.head).length < 1e-6:
                hb.tail = hb.head + Vector((0.0, -0.05 * height, 0.0))
            hd = (hb.tail - hb.head).normalized()
            hz = plane_normal.cross(hd)
            if hz.length > 1e-3:
                hz.normalize()
            else:
                hz = base.default_roll_z(hb.head, hb.tail)
            base.tag_deform(hb, hand_name, m, hz)
            hb.parent = prev
            hb.use_connect = True
            created.append(hb)
        elif ee == "foot" and prev is not None:
            foot_name, toe_name = _foot_names(m)
            ball, toe_tip, heel = _resolve_foot_points(prev.tail, m.get("end_joints"), height)

            fb = eb.new(foot_name)
            fb.head = prev.tail.copy()
            fb.tail = ball.copy()
            if (fb.tail - fb.head).length < 1e-6:
                fb.tail = fb.head + Vector((0.0, -0.09 * height, 0.0))
            fd = (fb.tail - fb.head).normalized()
            fz = Vector((0.0, 0.0, 1.0)) if abs(fd.z) < 0.8 else base.default_roll_z(fb.head, fb.tail)
            base.tag_deform(fb, foot_name, m, fz)
            fb["rf_heel"] = tuple(float(c) for c in heel)
            fb.parent = prev
            fb.use_connect = True

            tb = eb.new(toe_name)
            tb.head = fb.tail.copy()
            tb.tail = toe_tip.copy()
            if (tb.tail - tb.head).length < 1e-6:
                tb.tail = tb.head + Vector((0.0, -0.05 * height, 0.0))
            td = (tb.tail - tb.head).normalized()
            tz = Vector((0.0, 0.0, 1.0)) if abs(td.z) < 0.8 else base.default_roll_z(tb.head, tb.tail)
            base.tag_deform(tb, toe_name, m, tz)
            tb.parent = fb
            tb.use_connect = True
            created.extend([fb, tb])

        return created

    def sync_from_bones(self, rig, mod: dict) -> dict:
        m = base.normalize(mod)
        bones = rig.data.bones
        seg_names = _segment_names(m)
        if seg_names and all(n in bones for n in seg_names):
            js = [list(bones[seg_names[0]].head_local)] + [list(bones[n].tail_local) for n in seg_names]
            m["joints"] = [[float(c) for c in j] for j in js]

        ee = _end_effector(m)
        if ee == "hand":
            hand_name = _hand_name(m)
            if hand_name in bones:
                m["end_joints"] = [[float(c) for c in bones[hand_name].tail_local]]
        elif ee == "foot":
            foot_name, toe_name = _foot_names(m)
            if foot_name in bones and toe_name in bones:
                fb = bones[foot_name]
                tb = bones[toe_name]
                ball = [float(c) for c in tb.head_local]
                toe_tip = [float(c) for c in tb.tail_local]
                if "rf_heel" in fb:
                    heel = [float(c) for c in fb["rf_heel"]]
                elif m.get("end_joints") and len(m["end_joints"]) >= 3:
                    heel = [float(c) for c in m["end_joints"][2]]
                else:
                    height = float(rig.get("rf_height", 1.8))
                    _, _, heel_vec = _resolve_foot_points(fb.head_local, [ball, toe_tip], height)
                    heel = [float(c) for c in heel_vec]
                m["end_joints"] = [ball, toe_tip, heel]
        return m

    def build_controls(self, ctx: base.BuildContext, mod: dict) -> None:
        m = base.normalize(mod)
        eb = ctx.eb
        seg_names = _segment_names(m)
        if len(seg_names) < 2 or not all(n in eb for n in seg_names):
            return

        ctl_parent = _resolve_ctl_parent(eb, m)

        # FK and IK segment chains, connected root to tip.
        for i, bn in enumerate(seg_names):
            src = eb[bn]
            fk_parent = ctl_parent if i == 0 else f"c_{seg_names[i - 1]}_fk"
            ik_parent = ctl_parent if i == 0 else f"mch_{seg_names[i - 1]}_ik"
            fk = ctx.new(f"c_{bn}_fk", src, fk_parent, connect=(i > 0))
            base.tag_control(fk, m)
            ik = ctx.new(f"mch_{bn}_ik", src, ik_parent, connect=(i > 0))
            base.tag_control(ik, m)

        first = eb[seg_names[0]]
        last = eb[seg_names[-1]]

        # IK root and scale-invariant ruler on the same parent as the chain.
        root_mch = ctx.new(base.ctl_name("mch", m, "_root"), first, ctl_parent, length=0.2)
        base.tag_control(root_mch, m)

        reach = max((last.tail - first.head).length, 1e-4 * ctx.height)
        ruler = eb.new(base.ctl_name("mch", m, "_ruler"))
        ruler.head = first.head + Vector((0.0, 0.0, reach))
        ruler.tail = ruler.head + Vector((0.0, 0.0, 0.02 * ctx.height))
        ruler.use_deform = False
        ruler[GEN] = 1
        if ctl_parent is not None:
            ruler.parent = ctx.made.get(ctl_parent) or eb[ctl_parent]
        ctx.made[ruler.name] = ruler
        base.tag_control(ruler, m)

        # End-effector controls & IK target space (unparented; driven by Armature constraint).
        ee = _end_effector(m)
        space_name = base.ctl_name("mch", m, "_ik_space")
        ik_ctl_name = base.ctl_name("c", m, "_ik")

        if ee == "hand" and _hand_name(m) in eb:
            hand = eb[_hand_name(m)]
            hand_fk = ctx.new(base.ctl_name("c", m, "_hand_fk"), hand, f"c_{seg_names[-1]}_fk", connect=True)
            base.tag_control(hand_fk, m)
            space = ctx.new(space_name, hand, parent=None)
            base.tag_control(space, m)
            ik_ctl = ctx.new(ik_ctl_name, hand, parent=space.name)
            base.tag_control(ik_ctl, m)
        elif ee == "foot" and all(n in eb for n in _foot_names(m)):
            foot_name, toe_name = _foot_names(m)
            foot = eb[foot_name]
            toe = eb[toe_name]

            foot_fk = ctx.new(base.ctl_name("c", m, "_foot_fk"), foot, f"c_{seg_names[-1]}_fk", connect=True)
            base.tag_control(foot_fk, m)

            fwd = Vector((toe.tail.x - foot.head.x, toe.tail.y - foot.head.y, 0.0))
            if fwd.length < 1e-6:
                fwd = Vector((0.0, -0.1 * ctx.height, 0.0))
            fwd_hat = fwd.normalized()
            step = fwd_hat * (0.03 * ctx.height)
            # Horizontal outward edge vector: (+1, 0, 0) for -Y facing L/center, (-1, 0, 0) for R.
            side_sign = -1.0 if m.get("side") == "R" else 1.0
            side_vec = Vector((0.0, 0.0, 1.0)).cross(fwd_hat) * side_sign
            if side_vec.length < 1e-6:
                side_vec = Vector((side_sign, 0.0, 0.0))
            else:
                side_vec.normalize()
            foot_rad = ctx.radii.get(foot_name, float(m.get("radius") or 0.03 * ctx.height))
            half = max(foot_rad * 0.8, 0.02 * ctx.height)
            if "rf_heel" in foot:
                heel = Vector(foot["rf_heel"])
            else:
                foot_floor = min(toe.head.z, toe.tail.z)
                heel = Vector((
                    foot.head.x - fwd_hat.x * 0.25 * fwd.length,
                    foot.head.y - fwd_hat.y * 0.25 * fwd.length,
                    foot_floor,
                ))
            bank_z = min(toe.head.z, toe.tail.z, heel.z)
            ball_floor = Vector((toe.head.x, toe.head.y, bank_z))

            bank_out_name = base.ctl_name("mch", m, "_bank_out")
            bank_in_name = base.ctl_name("mch", m, "_bank_in")
            heel_name = base.ctl_name("mch", m, "_heel")
            toe_tip_name = base.ctl_name("mch", m, "_toe_tip")
            ball_name = base.ctl_name("mch", m, "_ball")
            foot_ik_name = base.ctl_name("mch", m, "_foot_ik")
            toe_roll_name = base.ctl_name("mch", m, "_toe_roll")
            toe_ctl_name = base.ctl_name("c", m, "_toe")

            space = _flat(ctx, space_name, foot.head.copy(), fwd)
            base.tag_control(space, m)
            ik_ctl = _flat(ctx, ik_ctl_name, foot.head.copy(), fwd, space_name)
            base.tag_control(ik_ctl, m)
            bank_out = _flat(ctx, bank_out_name, ball_floor + side_vec * half, step, ik_ctl_name)
            base.tag_control(bank_out, m)
            bank_in = _flat(ctx, bank_in_name, ball_floor - side_vec * half, step, bank_out_name)
            base.tag_control(bank_in, m)
            heel_b = _flat(ctx, heel_name, heel.copy(), step, bank_in_name)
            base.tag_control(heel_b, m)
            toe_tip_b = _flat(ctx, toe_tip_name, toe.tail.copy(), step, heel_name)
            base.tag_control(toe_tip_b, m)
            ball_b = _flat(ctx, ball_name, toe.head.copy(), step, toe_tip_name)
            base.tag_control(ball_b, m)
            foot_ik = ctx.new(foot_ik_name, foot, ball_name)
            base.tag_control(foot_ik, m)
            toe_roll = _flat(ctx, toe_roll_name, toe.head.copy(), step)
            toe_roll.parent = foot
            base.tag_control(toe_roll, m)
            toe_ctl = ctx.new(toe_ctl_name, toe, toe_roll_name)
            base.tag_control(toe_ctl, m)
        else:
            last_dir = (last.tail - last.head).normalized() if (last.tail - last.head).length > 1e-6 else Vector((0.0, 1.0, 0.0))
            ik_len = max(0.02 * ctx.height, min(0.1 * ctx.height, 0.4 * last.length))
            ik_head = last.tail.copy()
            ik_tail = ik_head + last_dir * ik_len

            space = ctx.new(space_name, last, parent=None)
            space.head = ik_head.copy()
            space.tail = ik_tail.copy()
            space.roll = last.roll
            base.tag_control(space, m)

            ik_ctl = ctx.new(ik_ctl_name, last, parent=space.name)
            ik_ctl.head = ik_head.copy()
            ik_ctl.tail = ik_tail.copy()
            ik_ctl.roll = last.roll
            base.tag_control(ik_ctl, m)

        # Pole control positioned cleanly along the bend plane at ~0.6 * total_length.
        pts = [eb[seg_names[0]].head.copy()] + [eb[n].tail.copy() for n in seg_names]
        total_len = sum((pts[i + 1] - pts[i]).length for i in range(len(pts) - 1))
        bend_dir, _ = _limb_bend_plane([[p.x, p.y, p.z] for p in pts], bend_back=bool(m.get("bend_back", False)))
        mid = _chain_midpoint(pts)
        chord = pts[-1] - pts[0]
        c_hat = chord.normalized() if chord.length > 1e-6 else Vector((0.0, 0.0, -1.0))
        mid_on_chord = pts[0] + c_hat * (mid - pts[0]).dot(c_hat)
        # Anchor from the chain midpoint when bowing toward bend_dir, or from the chord midpoint
        # when flipped (bend_back) so the pole can never land back on the chord.
        anchor = mid if (mid - mid_on_chord).dot(bend_dir) >= 0.0 else mid_on_chord
        pole_dist = max(0.6 * total_len, 0.1 * ctx.height)
        pole_pos = anchor + bend_dir * pole_dist

        pole_parent = "c_root" if "c_root" in eb else ("root" if "root" in eb else None)
        pole = eb.new(base.ctl_name("c", m, "_pole"))
        pole.head = pole_pos
        pole.tail = pole_pos + Vector((0.0, 0.0, 0.05 * ctx.height))
        pole.use_deform = False
        pole[GEN] = 1
        if pole_parent is not None:
            pole.parent = ctx.made.get(pole_parent) or eb[pole_parent]
        ctx.made[pole.name] = pole
        base.tag_control(pole, m)

    def setup_pose(self, ctx: base.BuildContext, mod: dict) -> set[str]:
        m = base.normalize(mod)
        rig = ctx.rig
        pb = ctx.pb
        bones = ctx.bones
        seg_names = _segment_names(m)
        ik_ctl = base.ctl_name("c", m, "_ik")
        pole_ctl = base.ctl_name("c", m, "_pole")
        space_mch = base.ctl_name("mch", m, "_ik_space")
        root_mch = base.ctl_name("mch", m, "_root")
        ruler_mch = base.ctl_name("mch", m, "_ruler")

        if len(seg_names) < 2 or ik_ctl not in pb or not all(n in pb for n in seg_names):
            return set()

        ee = _end_effector(m)
        hand_name = _hand_name(m)
        foot_name, toe_name = _foot_names(m)
        hand_fk = base.ctl_name("c", m, "_hand_fk")
        foot_fk = base.ctl_name("c", m, "_foot_fk")
        foot_ik_mch = base.ctl_name("mch", m, "_foot_ik")
        toe_ctl = base.ctl_name("c", m, "_toe")
        if ee == "hand" and (hand_name not in pb or hand_fk not in pb):
            ee = "none"
        elif ee == "foot" and not all(n in pb for n in (foot_name, toe_name, foot_fk, foot_ik_mch, toe_ctl)):
            ee = "none"

        # Primary properties on c_{name}_ik{suf}.
        ik_default = 1.0 if m.get("ik_default", True) else 0.0
        _prop(ctx, pb[ik_ctl], "ik", float(pb[ik_ctl].get("ik", ik_default)),
              "Blend from FK (0) to IK (1)", 0.0, 1.0)
        _prop(ctx, pb[ik_ctl], "stretch", float(pb[ik_ctl].get("stretch", 1.0)),
              "1: the limb lengthens past full reach so the tip stays on target. 0: no stretch",
              0.0, 1.0)
        _prop(ctx, pb[ik_ctl], "space", int(max(0, min(1, pb[ik_ctl].get("space", 0)))),
              "Follow: 0 Root, 1 Parent", 0, 1)

        if ee == "foot":
            _prop(ctx, pb[ik_ctl], "roll", 0.0,
                  "Rock back on the heel (-) or roll onto the ball and toes (+)",
                  -math.pi / 2, math.pi / 2, angle=True)
            _prop(ctx, pb[ik_ctl], "roll_break", math.radians(35),
                  "Roll angle where the ball lifts onto the toe tip",
                  0.0, math.pi / 2, angle=True)
            _prop(ctx, pb[ik_ctl], "bank", 0.0,
                  "Tilt onto the outer (+) or inner (-) edge of the foot",
                  -math.pi / 2, math.pi / 2, angle=True)

        # Space-switching ARMATURE constraint on mch_{name}_ik_space{suf} (0 = Root, 1 = Parent).
        root_target = _resolve_pose_target(bones, "c_root", "root")
        raw_parent = m.get("parent") or "root"
        parent_target = _resolve_pose_target(bones, f"c_{raw_parent}", raw_parent) or root_target
        if space_mch in pb and root_target is not None:
            arm_con = _con(ctx, pb[space_mch], "ARMATURE")
            for idx, target_name in enumerate((root_target, parent_target)):
                t = arm_con.targets.new()
                t.target = rig
                t.subtarget = target_name
                _add_driver(ctx, t.driver_add("weight"), f"space == {idx}",
                            {"space": f'pose.bones["{ik_ctl}"]["space"]'})
            ctx.put(space_mch, "Mechanism")

        # Segment deform bones blend FK -> IK.
        for bn in seg_names:
            fk_name = f"c_{bn}_fk"
            ik_name = f"mch_{bn}_ik"
            ctx.copy(bn, fk_name)
            _switch(ctx, ctx.copy(bn, ik_name), ik_ctl)
            ctx.put(ik_name, "Mechanism")
            size = 1.6 * float(m["radius"]) if m.get("radius") else ctx.rad(bn, 1.3, 0.008)
            ctx.look(fk_name, "ring", size)
            ctx.put(fk_name, "Parts FK")

        # Prevent twist / candy-wrap pinches on intermediate joints of N-segment IK limbs:
        # keep the root socket (i == 0) free 3-DOF and lock local Y twist on every child joint,
        # with gentle sideways stiffness so legs/arms fold cleanly in their bend plane.
        for i, bn in enumerate(seg_names):
            ik_pb = pb[f"mch_{bn}_ik"]
            if i == 0:
                ik_pb.lock_ik_x = ik_pb.lock_ik_y = ik_pb.lock_ik_z = False
            else:
                ik_pb.lock_ik_x = False
                ik_pb.lock_ik_y = True
                ik_pb.lock_ik_z = False
                ik_pb.ik_stiffness_z = 0.7

        # N-segment IK constraint on the last mechanism bone.
        first_ik = f"mch_{seg_names[0]}_ik"
        last_ik = f"mch_{seg_names[-1]}_ik"
        ik_target = foot_ik_mch if ee == "foot" else ik_ctl
        ik = _con(ctx, pb[last_ik], "IK")
        ik.target = rig
        ik.subtarget = ik_target
        ik.pole_target = rig
        ik.pole_subtarget = pole_ctl
        ik.chain_count = len(seg_names)
        ik.pole_angle = _pole_angle(bones[first_ik], bones[last_ik], bones[pole_ctl].head_local)

        # Auto-stretch: uniform scale on first IK bone, inherited FULL down the IK chain.
        full = sum(bones[f"mch_{bn}_ik"].length for bn in seg_names)
        reach = (bones[last_ik].tail_local - bones[first_ik].head_local).length
        ratio = min(reach / max(full, 1e-9), 1.0)
        for bn in seg_names:
            bname = f"mch_{bn}_ik"
            pb[bname].bone.inherit_scale = "FULL"
            for axis in range(3):
                pb[bname].driver_remove("scale", axis)

        for axis in range(3):
            drv = pb[first_ik].driver_add("scale", axis).driver
            drv.type = "SCRIPTED"
            _distance_var(drv, rig, "d", root_mch, ik_target)
            _distance_var(drv, rig, "r", root_mch, ruler_mch)
            v = drv.variables.new()
            v.name = "stretch"
            v.type = "SINGLE_PROP"
            v.targets[0].id_type = "OBJECT"
            v.targets[0].id = rig
            v.targets[0].data_path = f'pose.bones["{ik_ctl}"]["stretch"]'
            drv.expression = f"1 + stretch * max(d / max(r, 1e-6) * {ratio:.8f} - 1, 0)"

        # Mechanism & control collections, widgets, and end-effector pose wiring.
        ctx.put(root_mch, "Mechanism")
        ctx.put(ruler_mch, "Mechanism")

        if ee == "hand":
            ctx.copy(hand_name, hand_fk, "COPY_ROTATION")
            _switch(ctx, ctx.copy(hand_name, ik_ctl, "COPY_ROTATION"), ik_ctl)
            ctx.copy(hand_name, hand_fk, "COPY_SCALE")
            _switch(ctx, ctx.copy(hand_name, ik_ctl, "COPY_SCALE"), ik_ctl)

            hand_fk_size = 1.5 * float(m["radius"]) if m.get("radius") else ctx.rad(hand_name, 1.3, 0.008)
            ctx.look(hand_fk, "ring", hand_fk_size)
            ctx.put(hand_fk, "Parts FK")
            pb[hand_fk].lock_location = (True, True, True)

            ik_size = max(1.4 * float(m["radius"]) if m.get("radius") else ctx.rad(hand_name, 1.2, 0.012),
                          0.015 * ctx.height)
            ctx.look(ik_ctl, "box", ik_size)
            ctx.put(ik_ctl, "Parts IK")
            pb[ik_ctl].lock_location = (False, False, False)
        elif ee == "foot":
            bank_out_mch = base.ctl_name("mch", m, "_bank_out")
            bank_in_mch = base.ctl_name("mch", m, "_bank_in")
            heel_mch = base.ctl_name("mch", m, "_heel")
            toe_tip_mch = base.ctl_name("mch", m, "_toe_tip")
            ball_mch = base.ctl_name("mch", m, "_ball")
            toe_roll_mch = base.ctl_name("mch", m, "_toe_roll")

            ctx.copy(foot_name, foot_fk, "COPY_ROTATION")
            _switch(ctx, ctx.copy(foot_name, foot_ik_mch, "COPY_ROTATION"), ik_ctl)
            ctx.copy(foot_name, foot_fk, "COPY_SCALE")
            _switch(ctx, ctx.copy(foot_name, foot_ik_mch, "COPY_SCALE"), ik_ctl)
            ctx.copy(toe_name, toe_ctl)

            v = {
                "roll": f'pose.bones["{ik_ctl}"]["roll"]',
                "brk": f'pose.bones["{ik_ctl}"]["roll_break"]',
                "bank": f'pose.bones["{ik_ctl}"]["bank"]',
                "ik": f'pose.bones["{ik_ctl}"]["ik"]',
            }
            is_right = m.get("side") == "R"
            out_sign = "" if is_right else "-"
            in_sign = "-" if is_right else ""
            for mch_bone, axis, expr in (
                (heel_mch, 0, "max(-roll, 0)"),
                (ball_mch, 0, "-clamp(roll, 0, brk)"),
                (toe_tip_mch, 0, "-max(roll - brk, 0)"),
                (toe_roll_mch, 0, "clamp(roll, 0, brk) * ik"),
                (bank_out_mch, 1, f"{out_sign}max(bank, 0)"),
                (bank_in_mch, 1, f"{in_sign}(-min(bank, 0))"),
            ):
                if mch_bone in pb:
                    pb[mch_bone].rotation_mode = "XYZ"
                    pb[mch_bone].driver_remove("rotation_euler", axis)
                    _add_driver(ctx, pb[mch_bone].driver_add("rotation_euler", axis), expr, v)
                    ctx.put(mch_bone, "Mechanism")
            ctx.put(foot_ik_mch, "Mechanism")

            foot_fk_size = 1.5 * float(m["radius"]) if m.get("radius") else ctx.rad(foot_name, 1.3, 0.008)
            ctx.look(foot_fk, "ring", foot_fk_size)
            ctx.put(foot_fk, "Parts FK")
            pb[foot_fk].lock_location = (True, True, True)

            toe_size = 1.1 * float(m["radius"]) if m.get("radius") else ctx.rad(toe_name, 0.9, 0.008)
            ctx.look(toe_ctl, "ring", toe_size)
            ctx.put(toe_ctl, "Parts IK")
            ctx.put(toe_ctl, "Parts FK")
            pb[toe_ctl].lock_location = (True, True, True)

            foot_w = max(1.1 * float(m["radius"]) if m.get("radius") else ctx.rad(foot_name, 1.0, 0.03),
                         0.025 * ctx.height)
            sole_z = min(bones[toe_name].head_local.z, bones[toe_name].tail_local.z)
            if heel_mch in bones:
                sole_z = min(sole_z, bones[heel_mch].head_local.z)
            ankle_h = max(bones[ik_ctl].head_local.z - sole_z, 0.01 * ctx.height)
            ctx.look(ik_ctl, "sole", foot_w, bones[ik_ctl].length)
            pb[ik_ctl].custom_shape_scale_xyz = (foot_w, bones[ik_ctl].length, ankle_h)
            ctx.put(ik_ctl, "Parts IK")
            pb[ik_ctl].lock_location = (False, False, False)
        else:
            raw_ik = 0.85 * float(m["radius"]) if m.get("radius") else ctx.rad(seg_names[-1], 0.75, 0.008)
            ik_size = min(max(raw_ik, 0.012 * ctx.height), 0.032 * ctx.height)
            ctx.look(ik_ctl, "box", ik_size, 1.4 * ik_size)
            ctx.put(ik_ctl, "Parts IK")
            pb[ik_ctl].lock_location = (False, False, False)

        ctx.look(pole_ctl, "ball", 0.025 * ctx.height, 0.025 * ctx.height)
        ctx.put(pole_ctl, "Parts IK")
        pb[pole_ctl].lock_location = (False, False, False)

        return set()

    def primary_control(self, rig, mod: dict) -> str:
        return base.ctl_name("c", base.normalize(mod), "_ik")

    def is_ik(self, rig, mod: dict) -> bool | None:
        ctl = self.primary_control(rig, mod)
        p = rig.pose.bones.get(ctl)
        if p is None:
            return None
        return float(p.get("ik", 1.0)) >= 0.5

    def snap(self, context, rig, mod: dict, to_ik: bool) -> bool:
        m = base.normalize(mod)
        pb = rig.pose.bones
        bones = rig.data.bones
        seg_names = _segment_names(m)
        all_names = self.bone_names(m)
        key = base.mod_key(m)
        ik_ctl = base.ctl_name("c", m, "_ik")
        pole_ctl = base.ctl_name("c", m, "_pole")
        if len(seg_names) < 2 or ik_ctl not in pb or not all(n in pb for n in seg_names):
            return False

        ee = _end_effector(m)
        hand_name = _hand_name(m)
        foot_name, toe_name = _foot_names(m)
        toe_ctl = base.ctl_name("c", m, "_toe")

        context.view_layer.update()
        pose = {n: pb[n].matrix.copy() for n in all_names if n in pb}

        if to_ik:
            first, last = seg_names[0], seg_names[-1]
            if ee == "foot" and foot_name in pose:
                if "roll" in pb[ik_ctl]:
                    pb[ik_ctl]["roll"] = 0.0
                if "bank" in pb[ik_ctl]:
                    pb[ik_ctl]["bank"] = 0.0
                rig.update_tag()
                context.view_layer.update()
                pb[ik_ctl].matrix = (
                    pose[foot_name]
                    @ bones[foot_name].matrix_local.inverted()
                    @ bones[ik_ctl].matrix_local
                )
            elif ee == "hand" and hand_name in pose:
                pb[ik_ctl].matrix = (
                    pose[hand_name]
                    @ bones[hand_name].matrix_local.inverted()
                    @ bones[ik_ctl].matrix_local
                )
            else:
                pb[ik_ctl].matrix = (
                    pose[last]
                    @ bones[last].matrix_local.inverted()
                    @ bones[ik_ctl].matrix_local
                )

            # Place pole so Blender's IK preserves the posed orientation of the first bone around the chord.
            pole_refine = None
            if pole_ctl in pb:
                rest_rot = bones[first].matrix_local.to_quaternion().to_matrix()
                pose_rot = pose[first].decompose()[1].to_matrix()
                turn = pose_rot @ rest_rot.inverted()

                posed_head = pose[first].translation.copy()
                posed_tip = pose[last] @ Vector((0.0, bones[last].length, 0.0))
                posed_chord = posed_tip - posed_head
                pole_dist = max((bones[pole_ctl].head_local - bones[first].head_local).length, 0.1)

                ref_rest = _pole_axis(bones[first], bones[last], bones[pole_ctl].head_local)
                pole_pos = None
                if ref_rest.length > 1e-6 and posed_chord.length > 1e-6:
                    c_hat = posed_chord.normalized()
                    ref_rest_hat = ref_rest.normalized()
                    ref_posed = turn @ ref_rest_hat
                    p_dir = ref_posed - c_hat * ref_posed.dot(c_hat)
                    if p_dir.length > 1e-4:
                        p_dir.normalize()
                        posed_pts = [pose[n].translation.copy() for n in seg_names] + [posed_tip]
                        posed_mid = _chain_midpoint(posed_pts)
                        mid_on_chord = posed_head + c_hat * (posed_mid - posed_head).dot(c_hat)
                        mid_along_p = max(0.0, (posed_mid - mid_on_chord).dot(p_dir))
                        pole_pos = mid_on_chord + p_dir * (mid_along_p + pole_dist)
                        pole_refine = (rest_rot, ref_rest_hat, c_hat, p_dir, mid_on_chord)

                if pole_pos is None:
                    pole_pos = posed_head + turn @ (bones[pole_ctl].head_local - bones[first].head_local)

                pm = pb[pole_ctl].matrix.copy()
                pm.translation = pole_pos
                pb[pole_ctl].matrix = pm

            pb[ik_ctl]["ik"] = 1.0
            rig.update_tag()
            context.view_layer.update()

            # Refine pole rotation around the chord to cancel tiny solver twist on non-planar N-joint chains.
            if pole_refine is not None:
                rest_rot, ref_rest_hat, c_hat, p_dir, mid_on_chord = pole_refine
                rest_rot_inv = rest_rot.inverted()
                for _ in range(3):
                    cur_rot = pb[first].matrix.decompose()[1].to_matrix()
                    cur_ref = (cur_rot @ rest_rot_inv) @ ref_rest_hat
                    cur_p = cur_ref - c_hat * cur_ref.dot(c_hat)
                    if cur_p.length <= 1e-4:
                        break
                    cur_p.normalize()
                    ang = cur_p.angle(p_dir)
                    if ang < 1e-5:
                        break
                    if cur_p.cross(p_dir).dot(c_hat) < 0.0:
                        ang = -ang
                    pm = pb[pole_ctl].matrix.copy()
                    pm.translation = mid_on_chord + Quaternion(c_hat, ang) @ (pm.translation - mid_on_chord)
                    pb[pole_ctl].matrix = pm
                    context.view_layer.update()

            if ee == "foot" and toe_ctl in pb and toe_name in pose:
                pb[toe_ctl].matrix = pose[toe_name]
                pb[toe_ctl].location = (0.0, 0.0, 0.0)
                context.view_layer.update()
        else:
            for n in seg_names:
                fk_name = f"c_{n}_fk"
                if fk_name in pb:
                    pb[fk_name].matrix = pose[n]
                    context.view_layer.update()
            if ee == "hand":
                hand_fk = base.ctl_name("c", m, "_hand_fk")
                if hand_fk in pb and hand_name in pose:
                    pb[hand_fk].matrix = pose[hand_name]
                    context.view_layer.update()
            elif ee == "foot":
                foot_fk = base.ctl_name("c", m, "_foot_fk")
                if foot_fk in pb and foot_name in pose:
                    pb[foot_fk].matrix = pose[foot_name]
                    context.view_layer.update()
            pb[ik_ctl]["ik"] = 0.0
            rig.update_tag()
            context.view_layer.update()
            if ee == "foot" and toe_ctl in pb and toe_name in pose:
                pb[toe_ctl].matrix = pose[toe_name]
                pb[toe_ctl].location = (0.0, 0.0, 0.0)
                context.view_layer.update()

        base.set_module_ik_visibility(rig, key, to_ik)
        return True


register_handler("limb", _LimbHandler())
