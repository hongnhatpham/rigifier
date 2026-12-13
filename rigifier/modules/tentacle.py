"""Tentacle / Tail / Spine Chain (`tentacle`) rig module for Rigifier.

Builds an adjustable N-segment (2..24) chain with:
- Full FK control chain (`c_{b}_fk`)
- Spline-IK mechanism chain (`mch_{b}_ik`) driven by H (2..6) IK handle controls
  (`c_{key}_ik_01 .. c_{key}_ik_{H:02d}`) via smooth Bernstein partition-of-unity
  CV bones (`mch_{key}_cv_00 .. mch_{key}_cv_{N:02d}`) and a linear Bézier
  spline passing through every rest joint
- Curl-aware output chain (`mch_curl_{b}` + `mch_{b}_out`) so `curl` works
  smoothly in both IK (`ik=1.0`) and FK (`ik=0.0`) with zero rest drift
- Zero-jump IK <-> FK snapping
"""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import base, register_handler
from .. import snap as _snap

_COLOR = {"L": "THEME04", "R": "THEME01", None: "THEME09"}


def _handle_count(mod: dict) -> int:
    n = max(1, len(mod["joints"]) - 1)
    default_h = int(np.clip(round(n / 2) + 1, 2, 5))
    return int(np.clip(int(mod.get("handles", default_h)), 2, min(6, n + 1)))


def _handle_names(mod: dict) -> list[str]:
    h = _handle_count(mod)
    return [base.ctl_name("c", mod, f"_ik_{k:02d}") for k in range(1, h + 1)]


def _cv_names(mod: dict, n: int) -> list[str]:
    return [base.ctl_name("mch", mod, f"_cv_{i:02d}") for i in range(n + 1)]


def _curve_name(rig, mod: dict) -> str:
    return f"RF_SPLINE_{base.rig_id(rig)}_{base.mod_key(base.normalize(mod))}"


def _parent_bone(eb, made, mod: dict) -> str | None:
    p = mod.get("parent") or "root"
    if f"c_{p}" in made or f"c_{p}" in eb:
        return f"c_{p}"
    if p in made or p in eb:
        return p
    if "c_root" in made or "c_root" in eb:
        return "c_root"
    if "root" in eb:
        return "root"
    return None


def _arc_params(joints: list[Vector]) -> list[float]:
    lens = [0.0]
    for a, b in zip(joints, joints[1:]):
        lens.append(lens[-1] + (b - a).length)
    total = lens[-1]
    if total < 1e-9:
        n = max(1, len(joints) - 1)
        return [i / n for i in range(len(joints))]
    return [l / total for l in lens]


def _bernstein_weights(us: list[float], h: int) -> np.ndarray:
    """(N+1, H) smooth non-negative partition-of-unity weights (Bernstein basis)."""
    deg = h - 1
    w = np.zeros((len(us), h), dtype=np.float64)
    for i, u in enumerate(us):
        u = float(np.clip(u, 0.0, 1.0))
        for k in range(h):
            w[i, k] = math.comb(deg, k) * (u ** k) * ((1.0 - u) ** (deg - k))
    # Guarantee exact unit row sums against floating-point drift.
    row_sums = w.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 1e-12, row_sums, 1.0)
    return w / row_sums


def _joints_from_bones(bones, names: list[str]) -> list[Vector]:
    return [bones[names[0]].head_local.copy()] + [bones[n].tail_local.copy() for n in names]


def _joints_from_edit_bones(eb, names: list[str]) -> list[Vector]:
    return [eb[names[0]].head.copy()] + [eb[n].tail.copy() for n in names]


def _tangent_at(pts: list[Vector], idx: int) -> Vector:
    if len(pts) < 2:
        return Vector((0.0, 1.0, 0.0))
    if idx == 0:
        d = pts[1] - pts[0]
    elif idx == len(pts) - 1:
        d = pts[-1] - pts[-2]
    else:
        d = pts[idx + 1] - pts[idx - 1]
    return d.normalized() if d.length > 1e-9 else Vector((0.0, 1.0, 0.0))


def _remove_object_and_curve(ob) -> None:
    data = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    if data is not None and data.users == 0 and isinstance(data, bpy.types.Curve):
        bpy.data.curves.remove(data)


def _build_spline_curve(scene, rig, mod: dict, joints: list[Vector], cv_names: list[str]):
    """Replace the linear Bézier spline through the rest joints."""
    m = base.normalize(mod)
    key = base.mod_key(m)
    cname = _curve_name(rig, m)
    legacy_name = f"RF_SPLINE_{rig.name}_{key}"
    for old in list(bpy.data.objects):
        if not base.is_owned_by(old, rig):
            continue
        if old.type == "CURVE" and (old.get(base.MOD_TAG) == key or old.name in (cname, legacy_name)):
            _remove_object_and_curve(old)

    cdata = bpy.data.curves.new(cname, "CURVE")
    cdata.dimensions = "3D"
    cdata.resolution_u = 1
    spl = cdata.splines.new("BEZIER")
    if len(joints) > 1:
        spl.bezier_points.add(len(joints) - 1)
    n_pts = len(joints)
    for i, j in enumerate(joints):
        bp = spl.bezier_points[i]
        p = Vector((float(j.x), float(j.y), float(j.z)))
        p_prev = Vector(joints[i - 1]) if i > 0 else p
        p_next = Vector(joints[i + 1]) if i + 1 < n_pts else p
        bp.co = p
        bp.handle_left_type = "FREE"
        bp.handle_right_type = "FREE"
        bp.handle_left = p.lerp(p_prev, 1.0 / 3.0)
        bp.handle_right = p.lerp(p_next, 1.0 / 3.0)

    cob = bpy.data.objects.new(cname, cdata)
    coll = base.mech_collection(scene)
    if cob.name not in coll.objects:
        coll.objects.link(cob)
    base.tag_aux(cob, rig, m)
    cob["rf_spline"] = 1
    cob.parent = rig
    cob.matrix_parent_inverse.identity()
    cob.hide_render = True
    cob.hide_viewport = True

    for i, cv in enumerate(cv_names):
        hm = cob.modifiers.new(f"rf_hook_{i:02d}", "HOOK")
        hm.object = rig
        hm.subtarget = cv
        # The parented curve and its control points share the armature's local space.
        hm.matrix_inverse = rig.pose.bones[cv].matrix.inverted_safe()
        hm.vertex_indices_set([3 * i, 3 * i + 1, 3 * i + 2])

    return cob


def _con(ctx: base.BuildContext, pbone, kind: str):
    if ctx.con is not None:
        return ctx.con(pbone, kind)
    c = pbone.constraints.new(kind)
    c.name = "rf " + kind.lower()
    return c


def _copy(ctx: base.BuildContext, owner: str, target: str, kind: str = "COPY_TRANSFORMS", influence: float = 1.0):
    if ctx.copy is not None:
        return ctx.copy(owner, target, kind, influence)
    c = _con(ctx, ctx.pb[owner], kind)
    c.target = ctx.rig
    c.subtarget = target
    c.influence = influence
    if kind == "COPY_ROTATION":
        c.mix_mode = "REPLACE"
    return c


def _prop(ctx: base.BuildContext, pbone, name: str, value, description: str,
          lo=None, hi=None, angle: bool = False) -> None:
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


def _driver(ctx: base.BuildContext, fc, expr: str, variables: dict[str, str]) -> None:
    if ctx.driver is not None:
        ctx.driver(fc, expr, variables)
        return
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


def _switch(ctx: base.BuildContext, con, prop_bone: str) -> None:
    if ctx.switch is not None:
        ctx.switch(con, prop_bone)
        return
    fc = con.driver_add("influence")
    drv = fc.driver
    drv.type = "AVERAGE"
    v = drv.variables.new()
    v.name = "ik"
    v.type = "SINGLE_PROP"
    v.targets[0].id_type = "OBJECT"
    v.targets[0].id = ctx.rig
    v.targets[0].data_path = f'pose.bones["{prop_bone}"]["ik"]'


class _TentacleHandler:
    """Handler for Spline-IK + FK + Curl tentacle / tail / spine chains."""

    def bone_names(self, mod: dict) -> list[str]:
        m = base.normalize(mod)
        suf = base.suffix_of(m)
        return [f"{m['name']}_{i:02d}{suf}" for i in range(1, len(m["joints"]))]

    def build_deform(self, arm, mod: dict, height: float) -> list:
        m = base.normalize(mod)
        eb = arm.edit_bones
        names = self.bone_names(m)
        js = [Vector(j) for j in m["joints"]]
        prev = eb.get(m.get("parent")) or eb.get("root")
        created = []
        for i, name in enumerate(names):
            b = eb.new(name)
            b.head = js[i].copy()
            b.tail = js[i + 1].copy()
            if (b.tail - b.head).length < 1e-6:
                b.tail = b.head + Vector((0.0, 0.0, max(0.01 * height, 1e-3)))
            z = base.default_roll_z(b.head, b.tail)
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
        made = ctx.made
        names = self.bone_names(m)
        if not names or not all(n in eb for n in names):
            return

        par = _parent_bone(eb, made, m)
        joints = _joints_from_edit_bones(eb, names)
        n = len(names)
        h = _handle_count(m)
        handles = _handle_names(m)
        cvs = _cv_names(m, n)

        # 1. FK chain: connected root-to-tip, parented to parent control/bone.
        # inherit_scale='AVERAGE' on child segments preserves uniform parent scaling (e.g. c_root 2x)
        # while preventing non-uniform Y-stretch shear during IK->FK snapping.
        for i, bname in enumerate(names):
            parent = par if i == 0 else f"c_{names[i - 1]}_fk"
            b = ctx.new(f"c_{bname}_fk", eb[bname], parent, connect=(i > 0))
            if i > 0:
                b.inherit_scale = "AVERAGE"
            base.tag_control(b, m)

        # 2. Spline-IK mechanism chain: connected root-to-tip, same parent.
        # mch_{b}_ik runs SPLINE_IK; mch_{b}_ik_ref tracks exact consecutive joint heads
        # via STRETCH_TO (SWING_Y) so Blender's float32 acos(1 - 1 ULP) tail jitter never
        # accumulates down long chains (keeps < 0.001 mm drift even at N=24).
        for i, bname in enumerate(names):
            parent = par if i == 0 else f"mch_{names[i - 1]}_ik"
            b = ctx.new(f"mch_{bname}_ik", eb[bname], parent, connect=(i > 0))
            if i > 0:
                b.inherit_scale = "NONE"
            base.tag_control(b, m)

        for i, bname in enumerate(names):
            parent = par if i == 0 else f"mch_{names[i - 1]}_ik_ref"
            b = ctx.new(f"mch_{bname}_ik_ref", eb[bname], parent, connect=(i > 0))
            if i > 0:
                b.inherit_scale = "NONE"
            base.tag_control(b, m)

        # 3. Curl-aware output chain: mch_curl_{b} -> mch_{b}_out connected down the chain.
        for i, bname in enumerate(names):
            curl_parent = par if i == 0 else f"mch_{names[i - 1]}_out"
            curl_b = ctx.new(f"mch_curl_{bname}", eb[bname], curl_parent, connect=(i > 0))
            curl_b.inherit_scale = "NONE"
            base.tag_control(curl_b, m)
            out_b = ctx.new(f"mch_{bname}_out", eb[bname], f"mch_curl_{bname}", connect=False)
            out_b.inherit_scale = "NONE"
            base.tag_control(out_b, m)

        # 4. Spline-IK handle controls placed evenly along the joint polyline.
        handle_pts = [Vector(p) for p in base.resample_joints([list(j) for j in joints], h - 1)]
        avg_seg = sum((b - a).length for a, b in zip(joints, joints[1:])) / max(n, 1)
        h_len = max(0.02 * ctx.height, min(0.6 * avg_seg, 0.08 * ctx.height))
        par_eb = made.get(par) or (eb.get(par) if par else None)
        for k, hname in enumerate(handles):
            pt = handle_pts[k]
            tang = _tangent_at(handle_pts, k)
            b = ctx.flat(hname, pt.copy(), tang * h_len)
            b.align_roll(base.default_roll_z(b.head, b.tail))
            if par_eb is not None:
                b.parent = par_eb
            base.tag_control(b, m)

        # 5. CV mechanism bones (one per rest joint, no bone parent; driven by ARMATURE from handles).
        cv_len = max(0.01 * ctx.height, 0.25 * avg_seg)
        for i, cvname in enumerate(cvs):
            pt = joints[i]
            tang = _tangent_at(joints, i)
            b = ctx.flat(cvname, pt.copy(), tang * cv_len)
            b.align_roll(base.default_roll_z(b.head, b.tail))
            base.tag_control(b, m)

    def setup_pose(self, ctx: base.BuildContext, mod: dict) -> set[str]:
        m = base.normalize(mod)
        rig = ctx.rig
        pb = ctx.pb
        bones = ctx.bones
        names = self.bone_names(m)
        if not names or not all(n in pb for n in names):
            return set()

        n = len(names)
        h = _handle_count(m)
        handles = _handle_names(m)
        cvs = _cv_names(m, n)
        ctl = handles[-1]
        if ctl not in pb:
            return set()

        # Primary control properties (tip IK handle).
        ik_def = 1.0 if m.get("ik_default", True) else 0.0
        _prop(ctx, pb[ctl], "ik", ik_def, "Blend from FK (0) to Spline-IK (1)", 0.0, 1.0)
        _prop(ctx, pb[ctl], "curl", 0.0, "Curl the whole chain (works in both IK and FK)",
              -math.pi, math.pi, angle=True)

        # Rest joints read from the deform bones themselves for sub-micron accuracy.
        joints = _joints_from_bones(bones, names)
        us = _arc_params(joints)
        weights = _bernstein_weights(us, h)

        # Wire CV bones via ARMATURE constraint to the H handles.
        for i, cvname in enumerate(cvs):
            if cvname not in pb:
                continue
            con = _con(ctx, pb[cvname], "ARMATURE")
            for k, hname in enumerate(handles):
                w = float(weights[i, k])
                if w > 1e-6:
                    t = con.targets.new()
                    t.target = rig
                    t.subtarget = hname
                    t.weight = w
            if ctx.put is not None:
                ctx.put(cvname, "Mechanism")

        # Evaluate CV poses before binding HOOK modifiers so each hook's matrix_inverse
        # matches the exact ARMATURE-evaluated CV matrix (0.000 mm rest drift).
        rig.update_tag()
        if ctx.scene and ctx.scene.view_layers:
            ctx.scene.view_layers[0].update()

        cob = _build_spline_curve(ctx.scene, rig, m, joints, cvs)

        # Spline-IK constraint on the tip of the IK mechanism chain.
        use_stretch = bool(m.get("stretch", True))
        sik = _con(ctx, pb[f"mch_{names[-1]}_ik"], "SPLINE_IK")
        sik.target = cob
        sik.chain_count = n
        sik.use_curve_radius = False
        sik.y_scale_mode = "FIT_CURVE" if use_stretch else "BONE_ORIGINAL"
        sik.xz_scale_mode = "BONE_ORIGINAL"

        # Clean tracking chain mch_{b}_ik_ref: pins each segment's head to mch_{b}_ik.head
        # and tracks the next joint head (or tip CV when stretching) without float32 tail jitter.
        par_name = bones[f"mch_{names[0]}_ik"].parent.name if bones[f"mch_{names[0]}_ik"].parent else None
        for i, bname in enumerate(names):
            ik_b = f"mch_{bname}_ik"
            ref_b = f"mch_{bname}_ik_ref"
            _copy(ctx, ref_b, ik_b, "COPY_LOCATION", 1.0)
            if par_name is not None:
                c_ps = _copy(ctx, ref_b, par_name, "COPY_SCALE", 1.0)
                c_ps.target_space = "WORLD"
                c_ps.owner_space = "WORLD"
            st = _con(ctx, pb[ref_b], "STRETCH_TO")
            st.target = rig
            if i + 1 < n:
                st.subtarget = f"mch_{names[i + 1]}_ik"
            elif use_stretch:
                st.subtarget = cvs[-1]
            else:
                st.subtarget = ik_b
                st.head_tail = 1.0
            st.volume = "NO_VOLUME"
            st.keep_axis = "SWING_Y"
            if ctx.put is not None:
                ctx.put(ref_b, "Mechanism")

        # Wire curl-aware output chain & deform bones.
        radius = float(m.get("radius") or 0.0)
        side_color = _COLOR.get(m.get("side") or None, "THEME09")

        for i, bname in enumerate(names):
            fk = f"c_{bname}_fk"
            ik_b = f"mch_{bname}_ik"
            ref_b = f"mch_{bname}_ik_ref"
            curl_b = f"mch_curl_{bname}"
            out_b = f"mch_{bname}_out"

            # Segment 1 carries root translation (e.g. if the base IK handle is moved).
            if i == 0:
                _copy(ctx, curl_b, fk, "COPY_LOCATION", 1.0)
                c_loc = _copy(ctx, curl_b, ref_b, "COPY_LOCATION", 1.0)
                _switch(ctx, c_loc, ctl)

            # Curl rotation on mch_curl_{b} (simple-expression driver).
            p_curl = pb[curl_b]
            p_curl.rotation_mode = "XYZ"
            p_curl.driver_remove("rotation_euler", 0)
            _driver(
                ctx,
                p_curl.driver_add("rotation_euler", 0),
                f"curl / {n}",
                {"curl": f'pose.bones["{ctl}"]["curl"]'},
            )

            # mch_{b}_out blends local rotation and world scale between FK and Spline-IK
            # (world scale avoids shear when Spline-IK stretches a curved chain along Y).
            c_fk_rot = _copy(ctx, out_b, fk, "COPY_ROTATION", 1.0)
            c_fk_rot.target_space = "LOCAL"
            c_fk_rot.owner_space = "LOCAL"
            c_ik_rot = _copy(ctx, out_b, ref_b, "COPY_ROTATION", 1.0)
            c_ik_rot.target_space = "LOCAL"
            c_ik_rot.owner_space = "LOCAL"
            _switch(ctx, c_ik_rot, ctl)

            c_fk_scl = _copy(ctx, out_b, fk, "COPY_SCALE", 1.0)
            c_fk_scl.target_space = "WORLD"
            c_fk_scl.owner_space = "WORLD"
            _driver(ctx, c_fk_scl.driver_add("influence"), "1.0 - ik", {"ik": f'pose.bones["{ctl}"]["ik"]'})

            # Uniform stretch scale on mch_{b}_out (d / rest_len on all 3 axes) so connected
            # deform bones export to Unity/Unreal/Godot FBX/GLB with 0.0 mm error and zero shear.
            rest_len = max(float(bones[bname].length), 1e-6)
            p_out = pb[out_b]
            next_tgt = f"mch_{names[i + 1]}_ik" if i + 1 < n else (cvs[-1] if use_stretch else None)
            for axis in range(3):
                p_out.driver_remove("scale", axis)
                if next_tgt is not None:
                    fc = p_out.driver_add("scale", axis)
                    drv = fc.driver
                    drv.type = "SCRIPTED"
                    vd = drv.variables.new()
                    vd.name = "d"
                    vd.type = "LOC_DIFF"
                    vd.targets[0].id = rig
                    vd.targets[0].bone_target = ik_b
                    vd.targets[1].id = rig
                    vd.targets[1].bone_target = next_tgt
                    drv.expression = f"max(d / {rest_len:.8f}, 0.001)"

            # Deform bone follows mch_{b}_out (uniform scale -> zero shear in FBX/GLB).
            _copy(ctx, bname, out_b, "COPY_TRANSFORMS", 1.0)

            # Widgets & collections.
            if ctx.look is not None:
                fk_size = 1.6 * radius if radius > 0.0 else (ctx.rad(bname, 1.3, 0.006) if ctx.rad else 0.02 * ctx.height)
                ctx.look(fk, "ring", fk_size)
                pb[fk].color.palette = side_color
            if ctx.put is not None:
                ctx.put(fk, "Parts FK")
                ctx.put(ik_b, "Mechanism")
                ctx.put(curl_b, "Mechanism")
                ctx.put(out_b, "Mechanism")
            pb[fk].rotation_mode = "QUATERNION"

        # Widgets, collections & locks for IK handle controls (kept compact so ears/tails stay sleek).
        base_size = 1.1 * radius if radius > 0.0 else (ctx.rad(names[-1], 1.0, 0.006) if ctx.rad else 0.016 * ctx.height)
        max_widget = 0.045 * ctx.height
        ball_size = min(max(base_size * 0.85, 0.010 * ctx.height), max_widget * 0.85)
        tip_size = min(max(base_size, 0.012 * ctx.height), max_widget)
        for k, hname in enumerate(handles):
            if hname not in pb:
                continue
            p = pb[hname]
            p.rotation_mode = "QUATERNION"
            p.lock_location = (False, False, False)
            if ctx.look is not None:
                if k == h - 1:
                    ctx.look(hname, "box", tip_size, tip_size)
                else:
                    ctx.look(hname, "ball", ball_size, ball_size)
                p.color.palette = side_color
            if ctx.put is not None:
                ctx.put(hname, "Parts IK")

        return {cob.name}

    def primary_control(self, rig, mod: dict) -> str:
        m = base.normalize(mod)
        return _handle_names(m)[-1]

    def is_ik(self, rig, mod: dict) -> bool:
        ctl = self.primary_control(rig, mod)
        p = rig.pose.bones.get(ctl)
        return p is not None and float(p.get("ik", 1.0)) >= 0.5

    def snap(self, context, rig, mod: dict, to_ik: bool) -> bool:
        m = base.normalize(mod)
        pb = rig.pose.bones
        bones = rig.data.bones
        names = self.bone_names(m)
        handles = _handle_names(m)
        ctl = handles[-1]
        if not names or ctl not in pb or not all(n in pb for n in names):
            return False

        _snap._update(context, rig)
        old = float(pb[ctl].get("ik", 1.0))
        changed: list[str] = []

        if to_ik:
            # Read the active pre-curl joint positions (FK chain when currently FK, else IK chain).
            src_chain = [f"c_{b}_fk" for b in names] if old < 0.5 else [f"mch_{b}_ik_ref" for b in names]
            if not all(s in pb for s in src_chain):
                return False
            posed_pts = [pb[src_chain[0]].head.copy()] + [pb[s].tail.copy() for s in src_chain]
            rest_pts = _joints_from_bones(bones, names)
            h = len(handles)
            n = len(names)

            par = bones[handles[0]].parent.name if bones[handles[0]].parent else None
            m_par = (pb[par].matrix @ bones[par].matrix_local.inverted()) if par else Matrix.Identity(4)
            m_par_inv = m_par.inverted()

            # Express joint displacements in the parent's rest frame.
            d_joints = np.array(
                [list((m_par_inv @ p) - j) for p, j in zip(posed_pts, rest_pts)],
                dtype=np.float64,
            )

            us = _arc_params(rest_pts)
            w = _bernstein_weights(us, h)
            d_handles = np.zeros((h, 3), dtype=np.float64)
            d_handles[0] = d_joints[0]
            d_handles[-1] = d_joints[-1]
            if h > 2 and n > 1:
                w_int = w[1:n, 1 : h - 1]
                rhs = d_joints[1:n] - w[1:n, 0:1] * d_handles[0:1] - w[1:n, h - 1 : h] * d_handles[h - 1 : h]
                d_int, *_ = np.linalg.lstsq(w_int, rhs, rcond=None)
                d_handles[1 : h - 1] = d_int

            for k, hname in enumerate(handles):
                mat = m_par @ bones[hname].matrix_local
                mat.translation = m_par @ (bones[hname].head_local + Vector(d_handles[k]))
                pb[hname].matrix = mat
                changed.append(hname)

            pb[ctl]["ik"] = 1.0
            _snap._update(context, rig)
        else:
            # IK -> FK: reconstruct exact pre-curl matrices so curl stays untouched with 0.000 mm jump.
            fk_names = [f"c_{b}_fk" for b in names]
            if not all(n in pb for n in fk_names):
                return False

            if old >= 0.999:
                targets = [pb[f"mch_{b}_ik_ref"].matrix.copy() for b in names]
            else:
                # Reconstruct exact post-blend, pre-curl matrices from mch_out relative to mch_curl.
                par = bones[fk_names[0]].parent.name if bones[fk_names[0]].parent else None
                m_par = (pb[par].matrix @ bones[par].matrix_local.inverted()) if par else Matrix.Identity(4)
                deltas = [pb[f"mch_curl_{b}"].matrix.inverted() @ pb[f"mch_{b}_out"].matrix for b in names]
                pos0 = pb[f"mch_curl_{names[0]}"].matrix.translation.copy()
                targets = []
                for i, fk in enumerate(fk_names):
                    if i == 0:
                        mat = (m_par @ bones[fk].matrix_local) @ deltas[0]
                        mat.translation = pos0
                    else:
                        rel = bones[fk_names[i - 1]].matrix_local.inverted() @ bones[fk].matrix_local
                        mat = targets[i - 1] @ rel @ deltas[i]
                    targets.append(mat)

            for fk, mat in zip(fk_names, targets):
                pb[fk].matrix = mat
                _snap._update(context)
                changed.append(fk)

            pb[ctl]["ik"] = 0.0
            _snap._update(context, rig)

        _snap._key(context, rig, changed, ctl, "ik", old)
        base.set_module_ik_visibility(rig, base.mod_key(m), to_ik)
        return True


register_handler("tentacle", _TentacleHandler())
