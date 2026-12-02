"""N-joint IK/FK limb module (2..12+ segments) with pole target, space switching, and auto-stretch."""

from __future__ import annotations

import math

import numpy as np
from mathutils import Vector

from . import base, register_handler

CON = "rf "
GEN = "rf_gen"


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
        suf = base.suffix_of(m)
        return [f"{m['name']}_{i:02d}{suf}" for i in range(1, len(m["joints"]))]

    def build_deform(self, arm, mod: dict, height: float) -> list:
        m = base.normalize(mod)
        eb = arm.edit_bones
        names = self.bone_names(m)
        js = [Vector(j) for j in m["joints"]]
        _, plane_normal = _limb_bend_plane(m["joints"], bend_back=bool(m.get("bend_back", False)))
        prev = eb.get(m.get("parent") or "root") or eb.get("root")
        created = []
        for i, name in enumerate(names):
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
        return created

    def sync_from_bones(self, rig, mod: dict) -> dict:
        m = base.normalize(mod)
        bones = rig.data.bones
        names = self.bone_names(m)
        if names and all(n in bones for n in names):
            js = [list(bones[names[0]].head_local)] + [list(bones[n].tail_local) for n in names]
            m["joints"] = [[float(c) for c in j] for j in js]
        return m

    def build_controls(self, ctx: base.BuildContext, mod: dict) -> None:
        m = base.normalize(mod)
        eb = ctx.eb
        names = self.bone_names(m)
        if len(names) < 2 or not all(n in eb for n in names):
            return

        key = base.mod_key(m)
        ctl_parent = _resolve_ctl_parent(eb, m)

        # FK and IK chains, connected root to tip.
        for i, bn in enumerate(names):
            src = eb[bn]
            fk_parent = ctl_parent if i == 0 else f"c_{names[i - 1]}_fk"
            ik_parent = ctl_parent if i == 0 else f"mch_{names[i - 1]}_ik"
            fk = ctx.new(f"c_{bn}_fk", src, fk_parent, connect=(i > 0))
            base.tag_control(fk, m)
            ik = ctx.new(f"mch_{bn}_ik", src, ik_parent, connect=(i > 0))
            base.tag_control(ik, m)

        first = eb[names[0]]
        last = eb[names[-1]]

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

        # IK target space (unparented; driven by Armature constraint) + IK target control at tip.
        last_dir = (last.tail - last.head).normalized() if (last.tail - last.head).length > 1e-6 else Vector((0.0, 1.0, 0.0))
        ik_len = max(0.02 * ctx.height, min(0.1 * ctx.height, 0.4 * last.length))
        ik_head = last.tail.copy()
        ik_tail = ik_head + last_dir * ik_len

        space = ctx.new(base.ctl_name("mch", m, "_ik_space"), last, parent=None)
        space.head = ik_head.copy()
        space.tail = ik_tail.copy()
        space.roll = last.roll
        base.tag_control(space, m)

        ik_ctl = ctx.new(base.ctl_name("c", m, "_ik"), last, parent=space.name)
        ik_ctl.head = ik_head.copy()
        ik_ctl.tail = ik_tail.copy()
        ik_ctl.roll = last.roll
        base.tag_control(ik_ctl, m)

        # Pole control positioned cleanly along the bend plane at ~0.6 * total_length.
        pts = [eb[names[0]].head.copy()] + [eb[n].tail.copy() for n in names]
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
        names = self.bone_names(m)
        key = base.mod_key(m)
        ik_ctl = base.ctl_name("c", m, "_ik")
        pole_ctl = base.ctl_name("c", m, "_pole")
        space_mch = base.ctl_name("mch", m, "_ik_space")
        root_mch = base.ctl_name("mch", m, "_root")
        ruler_mch = base.ctl_name("mch", m, "_ruler")

        if len(names) < 2 or ik_ctl not in pb or not all(n in pb for n in names):
            return set()

        # Primary properties on c_{key}_ik.
        ik_default = 1.0 if m.get("ik_default", True) else 0.0
        _prop(ctx, pb[ik_ctl], "ik", float(pb[ik_ctl].get("ik", ik_default)),
              "Blend from FK (0) to IK (1)", 0.0, 1.0)
        _prop(ctx, pb[ik_ctl], "stretch", float(pb[ik_ctl].get("stretch", 1.0)),
              "1: the limb lengthens past full reach so the tip stays on target. 0: no stretch",
              0.0, 1.0)
        _prop(ctx, pb[ik_ctl], "space", int(max(0, min(1, pb[ik_ctl].get("space", 0)))),
              "Follow: 0 Root, 1 Parent", 0, 1)

        # Space-switching ARMATURE constraint on mch_{key}_ik_space (0 = Root, 1 = Parent).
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

        # Deform bones blend FK -> IK.
        for bn in names:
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
        for i, bn in enumerate(names):
            ik_pb = pb[f"mch_{bn}_ik"]
            if i == 0:
                ik_pb.lock_ik_x = ik_pb.lock_ik_y = ik_pb.lock_ik_z = False
            else:
                ik_pb.lock_ik_x = False
                ik_pb.lock_ik_y = True
                ik_pb.lock_ik_z = False
                ik_pb.ik_stiffness_z = 0.7

        # N-segment IK constraint on the last mechanism bone.
        first_ik = f"mch_{names[0]}_ik"
        last_ik = f"mch_{names[-1]}_ik"
        ik = _con(ctx, pb[last_ik], "IK")
        ik.target = rig
        ik.subtarget = ik_ctl
        ik.pole_target = rig
        ik.pole_subtarget = pole_ctl
        ik.chain_count = len(names)
        ik.pole_angle = _pole_angle(bones[first_ik], bones[last_ik], bones[pole_ctl].head_local)

        # Auto-stretch: uniform scale on first IK bone, inherited FULL down the IK chain.
        full = sum(bones[f"mch_{bn}_ik"].length for bn in names)
        reach = (bones[last_ik].tail_local - bones[first_ik].head_local).length
        ratio = min(reach / max(full, 1e-9), 1.0)
        for bn in names:
            bname = f"mch_{bn}_ik"
            pb[bname].bone.inherit_scale = "FULL"
            for axis in range(3):
                pb[bname].driver_remove("scale", axis)

        for axis in range(3):
            drv = pb[first_ik].driver_add("scale", axis).driver
            drv.type = "SCRIPTED"
            _distance_var(drv, rig, "d", root_mch, ik_ctl)
            _distance_var(drv, rig, "r", root_mch, ruler_mch)
            v = drv.variables.new()
            v.name = "stretch"
            v.type = "SINGLE_PROP"
            v.targets[0].id_type = "OBJECT"
            v.targets[0].id = rig
            v.targets[0].data_path = f'pose.bones["{ik_ctl}"]["stretch"]'
            drv.expression = f"1 + stretch * max(d / max(r, 1e-6) * {ratio:.8f} - 1, 0)"

        # Mechanism & control collections, widgets, and unlock translation on IK/pole controls.
        ctx.put(root_mch, "Mechanism")
        ctx.put(ruler_mch, "Mechanism")

        ik_size = max(1.4 * float(m["radius"]) if m.get("radius") else ctx.rad(names[-1], 1.2, 0.012),
                      0.015 * ctx.height)
        ctx.look(ik_ctl, "box", ik_size)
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
        names = self.bone_names(m)
        key = base.mod_key(m)
        ik_ctl = base.ctl_name("c", m, "_ik")
        pole_ctl = base.ctl_name("c", m, "_pole")
        if len(names) < 2 or ik_ctl not in pb or not all(n in pb for n in names):
            return False

        context.view_layer.update()
        pose = {n: pb[n].matrix.copy() for n in names}

        if to_ik:
            first, last = names[0], names[-1]
            # Place IK control at the posed tip of the last deform bone, keeping rest offset.
            pb[ik_ctl].matrix = (
                pose[last]
                @ bones[last].matrix_local.inverted()
                @ bones[ik_ctl].matrix_local
            )

            # Place pole so Blender's IK preserves the posed orientation of the first bone around the chord.
            if pole_ctl in pb:
                rest_rot = bones[first].matrix_local.to_quaternion().to_matrix()
                pose_rot = pose[first].to_quaternion().to_matrix()
                turn = pose_rot @ rest_rot.inverted()

                posed_head = pose[first].translation.copy()
                posed_tip = pose[last] @ Vector((0.0, bones[last].length, 0.0))
                posed_chord = posed_tip - posed_head
                pole_dist = max((bones[pole_ctl].head_local - bones[first].head_local).length, 0.1)

                ref_rest = _pole_axis(bones[first], bones[last], bones[pole_ctl].head_local)
                pole_pos = None
                if ref_rest.length > 1e-6 and posed_chord.length > 1e-6:
                    c_hat = posed_chord.normalized()
                    ref_posed = turn @ ref_rest.normalized()
                    p_dir = ref_posed - c_hat * ref_posed.dot(c_hat)
                    if p_dir.length > 1e-4:
                        p_dir.normalize()
                        posed_pts = [pose[n].translation.copy() for n in names] + [posed_tip]
                        posed_mid = _chain_midpoint(posed_pts)
                        mid_on_chord = posed_head + c_hat * (posed_mid - posed_head).dot(c_hat)
                        anchor = posed_mid if (posed_mid - mid_on_chord).dot(p_dir) >= 0.0 else mid_on_chord
                        pole_pos = anchor + p_dir * pole_dist

                if pole_pos is None:
                    pole_pos = posed_head + turn @ (bones[pole_ctl].head_local - bones[first].head_local)

                pm = pb[pole_ctl].matrix.copy()
                pm.translation = pole_pos
                pb[pole_ctl].matrix = pm

            pb[ik_ctl]["ik"] = 1.0
            rig.update_tag()
            context.view_layer.update()
        else:
            for n in names:
                fk_name = f"c_{n}_fk"
                if fk_name in pb:
                    pb[fk_name].matrix = pose[n]
                    context.view_layer.update()
            pb[ik_ctl]["ik"] = 0.0
            rig.update_tag()
            context.view_layer.update()

        base.set_module_ik_visibility(rig, key, to_ik)
        return True


register_handler("limb", _LimbHandler())
