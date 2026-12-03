"""One click: find the joints, build the skeleton and controls, skin every mesh."""

from __future__ import annotations

import math
import time
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import controls, detect, parts, skeleton, skin

MARK = "rigifier"


def is_rig(ob):
    return ob is not None and ob.type == "ARMATURE" and MARK in ob


def rig_of(ob):
    """The Rigifier rig an object belongs to: itself, or the rig its Armature modifier uses."""
    if is_rig(ob):
        return ob
    if ob is not None and ob.type == "MESH":
        for m in ob.modifiers:
            if m.type == "ARMATURE" and is_rig(m.object):
                return m.object
    return None


def _is_aux(o):
    return bool(o.get("rf_owner") or o.get("rf_owner_id"))


def skinned_meshes(rig):
    return [o for o in bpy.data.objects if o.type == "MESH" and not _is_aux(o) and rig_of(o) == rig]


def _box(o):
    pts = np.array([o.matrix_world @ Vector(c) for c in o.bound_box])
    return pts.min(0), pts.max(0)


def _overlaps(o, others):
    lo, hi = _box(o)
    for m in others:
        a, b = _box(m)
        if (lo <= b).all() and (a <= hi).all():
            return True
    return False


def character_meshes(context):
    """What to rig: with a rig active, its own meshes (plus selected meshes that touch them);
    otherwise the selected meshes, or every visible mesh that is not a floor or another rig's."""
    sel = [o for o in context.selected_objects if o.type == "MESH" and not _is_aux(o)]
    rig = rig_of(context.active_object)
    if rig is not None:  # re-rig: its own meshes, plus selected loose meshes that touch them
        own = skinned_meshes(rig)
        return own + [o for o in sel if o not in own and rig_of(o) is None and _overlaps(o, own)]
    if sel:
        return sel
    cand = [o for o in context.visible_objects
            if o.type == "MESH" and not o.name.startswith("WGT-") and not _is_aux(o) and rig_of(o) is None]
    if not cand:
        return []
    lows = {o: _box(o)[0][2] for o in cand}
    out = []
    for o in cand:
        lo, hi = _box(o)
        d = hi - lo
        flat = d[2] < 0.02 * max(d[0], d[1])
        others_low = min((z for m, z in lows.items() if m is not o), default=lo[2])
        if flat and hi[2] <= others_low + 0.01 * max(d[0], d[1]):
            continue  # a ground plane under the character (lash and hair cards stay)
        out.append(o)
    return out


# Off while detecting, as while skinning: the rest shape, every face showing (Build shows none at
# its first frame). Subdivision stays: detection sees the smooth body.
REST_OFF = skin.HIDE_WHILE_SOLVING - {"SUBSURF", "MULTIRES"}


@contextmanager
def rest_shape(objects):
    """Detect on the rest shape: switch off Armature and Build modifiers for a moment."""
    off = []
    for ob in objects:
        for m in ob.modifiers:
            if m.type in REST_OFF and m.show_viewport:
                m.show_viewport = False
                off.append(m)
    try:
        yield
    finally:
        for m in off:
            m.show_viewport = True


def orient(context, objects, reuse=None, fingers=True):
    """Stand a character up facing front (-Y, its left on +X) before rigging it: one lying down is
    stood up, one facing +-X gets a quarter turn, one facing away is turned around. Moves the
    objects. Returns (Vw, V, T, joints, info, notes): points in world and in the rig's own space
    (`reuse`, a rig being rebuilt), triangles, what detect found as it now stands, and report
    lines for each turn."""
    # Joints are found in the rig's own space: a rig the user has moved still lines up.
    to_rig = np.array(reuse.matrix_world.inverted()) if reuse is not None else np.eye(4)

    def points():
        with rest_shape(objects):
            dg = context.evaluated_depsgraph_get()
            dg.update()
            Vw, T = detect.gather(objects, dg)
            return Vw, Vw @ to_rig[:3, :3].T + to_rig[:3, 3], T

    def find(got=None):
        Vw, Vr, T = got or points()
        return Vw, Vr, T, *detect.detect(Vr, T, fingers=fingers)

    got = points()
    up = detect.lying_turn(got[1], got[2])
    if up is not None:
        # Lying down: stand it up where it lay, on the same floor, before looking for joints.
        Vr = got[1]
        c = Vector((Vr.min(0) + Vr.max(0)) / 2)
        lift = float(Vr[:, 2].min() - ((Vr - np.array(c)) @ up[2]).min() - c.z)
        stand = (Matrix.Translation(c + Vector((0.0, 0.0, lift))) @ Matrix(up.tolist()).to_4x4()
                 @ Matrix.Translation(-c))
        if reuse is not None:  # found in the rig's own space
            stand = reuse.matrix_world @ stand @ reuse.matrix_world.inverted()
        for o in objects:
            if o.parent not in objects:
                o.matrix_world = stand @ o.matrix_world
        context.view_layer.update()
        got = None
    quarter = up is None and detect.sideways(got[1], got[2])
    toes = 0
    if quarter:
        # Standing but facing +-X: a quarter turn about its own centre faces it front the way its
        # toes point; the facing test below still turns it around if its feet say it faces away.
        Vr = got[1]
        toes = detect.facing_x(Vr, got[2])
        c = (Vr.min(0) + Vr.max(0)) / 2
        angle = -math.pi / 2 if toes > 0 else math.pi / 2  # +X to -Y, or -X (or unknown) to -Y
        turn = (Matrix.Translation((c[0], c[1], 0)) @ Matrix.Rotation(angle, 4, "Z")
                @ Matrix.Translation((-c[0], -c[1], 0)))
        if reuse is not None:  # found in the rig's own space
            turn = reuse.matrix_world @ turn @ reuse.matrix_world.inverted()
        for o in objects:
            if o.parent not in objects:
                o.matrix_world = turn @ o.matrix_world
        context.view_layer.update()
        got = None
    Vw, V, T, joints, info = find(got)
    feet_say = info["facing"]
    turned = False
    if info["facing_back"]:
        # Engines expect the character to face -Y; turn it around its own centre and look again.
        c = (Vw.min(0) + Vw.max(0)) / 2
        turn = (Matrix.Translation((c[0], c[1], 0)) @ Matrix.Rotation(math.pi, 4, "Z")
                @ Matrix.Translation((-c[0], -c[1], 0)))
        for o in objects:
            if o.parent not in objects:
                o.matrix_world = turn @ o.matrix_world
        context.view_layer.update()
        Vw, V, T, joints, info = find()
        turned = True
    notes = []
    if up is not None:
        notes.append("! Stood up: it was lying down")
    if turned or quarter:
        notes.append("! Turned to face front (-Y)")
    if (up is not None or (quarter and not toes)) and feet_say is None:
        # Turned from how it was built, and nothing told its front from its back.
        notes.append("! Could not tell front from back: check it faces -Y")
    if turned:
        info["warnings"] = [w for w in info["warnings"] if "+Y" not in w]
    return Vw, V, T, joints, info, notes


def _included(view_layer, coll):
    """Whether `coll` is in `view_layer` and neither it nor a collection holding it is excluded."""
    def walk(lc):
        if lc.exclude:
            return False
        if lc.collection == coll:
            return True
        return any(walk(ch) for ch in lc.children)
    return any(walk(ch) for ch in view_layer.layer_collection.children)


def rig_character(context, objects, fingers=True, max_influences=4):
    """Rig and skin `objects` as one humanoid. Returns (rig, summary lines)."""
    t0 = time.time()
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    old = {rig_of(o) for o in objects} - {None}
    if len(old) > 1:
        raise RuntimeError("The selection mixes meshes of different characters; select one character")
    # Re-rigging rebuilds the same rig object, so its animation and anything users added stay.
    reuse = next(iter(old)) if old else None
    if reuse is not None and reuse.get("rf_kind"):
        raise RuntimeError(
            "This is a creature/custom rig; use Adjust Joints or Re-skin instead of Re-rig Humanoid"
        )
    Vw, V, T, joints, info, notes = orient(context, objects, reuse, fingers)
    for r in old - {reuse}:
        _remove_rig(r, objects)

    if reuse is not None:
        rig, arm = reuse, reuse.data
    else:
        base = max(objects, key=lambda o: len(o.data.vertices)).name
        arm = bpy.data.armatures.new(f"{base}_rig")
        rig = bpy.data.objects.new(f"{base}_rig", arm)
        # Beside the character in its own collection, when that collection is in this view layer:
        # one excluded from it, or belonging only to another scene (old files), would hide the rig
        # from the view layer and the build would fail. Otherwise the scene's own collection.
        home = next((c for c in objects[0].users_collection
                     if c != context.scene.collection and _included(context.view_layer, c)), None)
        (home or context.scene.collection).objects.link(rig)
    rig[MARK] = 1
    rig["rf_height"] = float(info["height"])
    rig["rf_floor"] = float(V[:, 2].min())
    rig["rf_no_arms"] = int(not info.get("arms", True))  # stub arm bones that skinning leaves out
    # Which surface is arm and which is body where they touch: skinning uses it on every re-skin.
    regions = info.get("regions") or {}
    if regions:
        rig["rf_regions"] = {k: v[:: max(1, len(v) // 20000)].astype(np.float32).ravel().tolist()
                             for k, v in regions.items()}
        rig["rf_regions_key"] = skin.mesh_key(objects)
    elif "rf_regions" in rig:
        del rig["rf_regions"]

    context.view_layer.objects.active = rig
    for o in context.selected_objects:
        o.select_set(False)
    rig.select_set(True)
    rig.hide_set(False)
    controls.strip_constraints(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    arm.use_mirror_x = False
    user_parents = _clear_generated(rig)
    made = skeleton.build_deform(arm, joints, info["height"])
    if rig["rf_no_arms"]:  # where the stub arms were put, so Apply Joints can tell the user moved them
        for role, b in made.items():
            if _arm_role(role):
                b["rf_stub"] = (*b.head, *b.tail)
    parts.build_deform(arm, parts.load(rig), info["height"])
    bpy.ops.object.mode_set(mode="OBJECT")
    forget_bends(rig)
    controls.build(context, rig, Vw)
    if user_parents:
        bpy.ops.object.mode_set(mode="EDIT")
        for name, parent in user_parents.items():
            if name in arm.edit_bones and parent in arm.edit_bones:
                arm.edit_bones[name].parent = arm.edit_bones[parent]
        bpy.ops.object.mode_set(mode="OBJECT")
    lines = skin.skin(context, rig, objects, max_influences=max_influences)
    rig["rf_jpos"] = {b.name: list(b.head_local) + list(b.tail_local) for b in rig.data.bones if b.use_deform}

    for o in context.selected_objects:
        o.select_set(False)
    rig.select_set(True)
    context.view_layer.objects.active = rig
    # Short lines for the panel ("! " marks a warning); the skinning details go to the console.
    found = info["fingers"]
    summary = [f"Rigged in {time.time() - t0:.1f} s, {sum(1 for b in arm.bones if b.use_deform)} bones",
               (f"Fingers: {len(found)}" if found else "Hands without fingers")
               + (", eyes" if info.get("eyes") else "")]
    summary += notes + ["! " + w for w in info["warnings"]]
    c = (Vw.min(0) + Vw.max(0)) / 2
    if abs(c[0]) > 0.05 * info["height"] or abs(c[1]) > 0.05 * info["height"]:
        summary.append("! Off the world origin")
    for line in lines:
        print("[rigifier]", line)
    rig["rf_summary"] = "\n".join(summary)
    return rig, summary + lines


def forget_bends(rig):
    """Re-rig Character detects the joints afresh, so which way each knee and elbow bends is decided
    afresh too (controls._bends_back); Apply Joints keeps the decisions and the user's toggles."""
    for k in ("rf_bend_back", "rf_knees_back", "rf_knees_back_built", "rf_elbows_back", "rf_elbows_back_built"):
        if k in rig:
            del rig[k]


def _arm_role(role):
    """An arm bone, or the clavicle it hangs from: the bones a body with no arms leaves skinless."""
    return str(role).partition(".")[0].split("_0")[0] in skin.ARM_BONES + ("clavicle",)


def _clear_generated(rig):
    """In edit mode: delete the deform bones Rigifier made; return {user bone: parent} to restore.
    The controls stay for controls.build, which rebuilds them within one edit session: deleted here,
    leaving edit mode dropped their pose channels, and with them constraints the user had added."""
    eb = rig.data.edit_bones
    made = [b for b in eb if skeleton.ROLE in b]
    names = {b.name for b in made}
    keep = {b.name: b.parent.name for b in eb if b.name not in names and b.parent and not controls._generated(b)}
    for b in made:
        eb.remove(b)
    return keep


def _remove_rig(rig, keep_objects):
    """Delete an old Rigifier rig, keeping the meshes and any animation it had."""
    parts.cleanup_aux(rig)
    if rig.animation_data and rig.animation_data.action:
        rig.animation_data.action.use_fake_user = True
    for o in bpy.data.objects:
        if o.parent == rig:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
        if o.type == "MESH":
            for m in list(o.modifiers):
                if m.type == "ARMATURE" and m.object == rig:
                    o.modifiers.remove(m)
    arm = rig.data
    bpy.data.objects.remove(rig, do_unlink=True)
    if arm.users == 0:
        bpy.data.armatures.remove(arm)


def edit_joints(context, rig):
    """Show only the deform bones in edit mode, mirrored, for the user to move joints."""
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for o in context.selected_objects:
        o.select_set(False)
    rig.hide_set(False)
    rig.select_set(True)
    context.view_layer.objects.active = rig
    vis = {c.name: c.is_visible for c in rig.data.collections}
    rig["rf_vis"] = vis
    for c in rig.data.collections:
        c.is_visible = c.name == "Deform"
    rig.data.use_mirror_x = True
    rig.data.display_type = "OCTAHEDRAL"
    bpy.ops.object.mode_set(mode="EDIT")


def _read_deform_weights(meshes, names):
    """Read current deform weights {mesh_name: (V x N) float64} before Apply Joints re-skins."""
    idx = {n: i for i, n in enumerate(names)}
    out = {}
    for ob in meshes:
        W = np.zeros((len(ob.data.vertices), len(names)), dtype=np.float64)
        g2c = {g.index: idx[g.name] for g in ob.vertex_groups if g.name in idx}
        if g2c:
            for vi, v in enumerate(ob.data.vertices):
                for g in v.groups:
                    c = g2c.get(g.group)
                    if c is not None:
                        W[vi, c] = g.weight
        out[ob.name] = W
    return out


def _blend_repinned_weights(rig, meshes, names, old_W, old_jpos, max_influences):
    """Transport existing limb blend zones along moved joints so each repinned joint genuinely
    re-centers its skin crease on the user's new joint pivot (without freezing old crease positions
    or letting bone-heat jitter scramble unrelated seams).

    For every parent-child bone pair whose shared joint moved, vertices carrying that pair sample
    their parent/child share from the counterpart point shifted by the joint's displacement within
    the SAME pair's surface (preventing cross-gap jumps across armpits or thighs). Large structural
    moves (>= 6% of height) transition smoothly to fresh bone heat, followed by localized welded
    untear on the moved-joint neighborhood (fast at any mesh density)."""
    H = max(float(rig.get("rf_height", 1.8)), 1e-6)
    mw_rig = np.array(rig.matrix_world)
    new_W = _read_deform_weights(meshes, names)
    idx = {nm: i for i, nm in enumerate(names)}

    # Compute world-space head/tail positions before & after repin, plus move fraction per bone.
    old_h = np.zeros((len(names), 3), dtype=np.float64)
    old_t = np.zeros((len(names), 3), dtype=np.float64)
    new_h = np.zeros((len(names), 3), dtype=np.float64)
    new_t = np.zeros((len(names), 3), dtype=np.float64)
    bone_mv = np.zeros(len(names), dtype=np.float64)
    bone_alpha = np.zeros(len(names), dtype=np.float64)
    max_move = 0.0
    for i, nm in enumerate(names):
        b = rig.data.bones.get(nm)
        op = old_jpos.get(nm)
        if b is None or op is None:
            bone_alpha[i] = 1.0
            continue
        oh = mw_rig[:3, :3] @ np.array(op[:3], dtype=np.float64) + mw_rig[:3, 3]
        ot = mw_rig[:3, :3] @ np.array(op[3:], dtype=np.float64) + mw_rig[:3, 3]
        nh = mw_rig[:3, :3] @ np.array(b.head_local, dtype=np.float64) + mw_rig[:3, 3]
        nt = mw_rig[:3, :3] @ np.array(b.tail_local, dtype=np.float64) + mw_rig[:3, 3]
        old_h[i], old_t[i], new_h[i], new_t[i] = oh, ot, nh, nt
        mv = max(float(np.linalg.norm(nh - oh)), float(np.linalg.norm(nt - ot))) / H
        bone_mv[i] = mv
        max_move = max(max_move, mv)
        # Small/moderate repins (<= 5.5% H) are handled purely by genuine joint-axis sigmoid
        # transport below (no bone-heat jitter); large structural moves (5.5%..11.5% H) transition
        # smoothly into fresh bone heat.
        if mv <= 0.055:
            bone_alpha[i] = 0.0
        elif mv >= 0.115:
            bone_alpha[i] = 1.0
        else:
            t = (mv - 0.055) / 0.06
            bone_alpha[i] = t * t * (3.0 - 2.0 * t)
    if max_move <= 1e-5:
        return

    # Collect world positions, triangles, old & new weights across all skinned meshes.
    valid_meshes, Vs, Ts, Wos, Wns = [], [], [], [], []
    off = 0
    for ob in meshes:
        Wo = old_W.get(ob.name)
        Wn = new_W.get(ob.name)
        if Wo is None or Wn is None or Wo.shape != Wn.shape or len(Wo) == 0:
            continue
        valid_meshes.append(ob)
        Wos.append(Wo)
        Wns.append(Wn)
        co = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get("co", co)
        mw = np.array(ob.matrix_world)
        V = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        Vs.append(V)
        if len(ob.data.polygons):
            ob.data.calc_loop_triangles()
            T = np.empty(len(ob.data.loop_triangles) * 3, np.int64)
            ob.data.loop_triangles.foreach_get("vertices", T)
            Ts.append(T.reshape(-1, 3) + off)
        off += len(V)
    if not valid_meshes:
        return

    Vall = np.concatenate(Vs)
    Wall_o = np.concatenate(Wos)
    Wall_n = np.concatenate(Wns)
    W_trans = Wall_o.copy()

    # Transport parent-child blend zones along each moved joint via 1D monotone axial profile
    # shifting: f_new(v) = clip(f_old(v) + g(s_new(v)) - g(s_old(v)), 0, 1).
    # Because this evaluates purely from each vertex's own axial position relative to the old and
    # new joint (never querying a 3D Euclidean neighbor across an armpit or inner-thigh gap), it
    # genuinely shifts every repinned joint's crease to the new pivot while preserving surface
    # detail, multi-layer garment lockstep, and zero-move exact identity at any mesh density.
    moved_vert = np.zeros(len(Vall), dtype=bool)
    dh_all = new_h - old_h
    for ci, cname in enumerate(names):
        b = rig.data.bones.get(cname)
        if b is None or b.parent is None:
            continue
        p = b.parent
        while p is not None and p.name not in idx:
            p = p.parent
        if p is None:
            continue
        pi = idx[p.name]
        if any(k in cname for k in ("_swing", "_twist")):
            continue
        j_shift = dh_all[ci]
        j_mv = float(np.linalg.norm(j_shift)) / H
        if j_mv <= 1e-4:
            continue
        # Joint axis from parent center toward child center (captures axial + hip/shoulder width moves)
        mid_p = 0.5 * (old_h[pi] + old_t[pi])
        mid_c = 0.5 * (old_h[ci] + old_t[ci])
        ax = mid_c - mid_p
        ax_len = float(np.linalg.norm(ax))
        if ax_len < 1e-6:
            continue
        ax = ax / ax_len
        ds = float(j_shift @ ax)
        ds_perp = float(np.linalg.norm(j_shift - ds * ax)) / H
        if ds_perp > 0.025:
            tp = min(1.0, (ds_perp - 0.025) / 0.045)
            bone_alpha[ci] = max(bone_alpha[ci], tp * tp * (3.0 - 2.0 * tp))
        if abs(ds) <= 1e-4 * H:
            continue
        p_cols = [pi]
        if cname.startswith("upperarm."):
            for sp in ("spine_03", "spine_02"):
                if sp in idx and idx[sp] not in p_cols:
                    p_cols.append(idx[sp])
        c_cols = [ci]
        for h_pref in ("upperarm_twist", "upperarm_swing", "forearm_twist"):
            if cname.startswith(h_pref.split("_")[0] + "."):
                hn = f"{h_pref}.{cname[-1]}"
                if hn in idx:
                    c_cols.append(idx[hn])
        w_p = W_trans[:, p_cols].sum(axis=1)
        w_c = W_trans[:, c_cols].sum(axis=1)
        mass_pc = w_p + w_c
        L_ref = max(float(np.linalg.norm(new_t[ci] - new_h[ci])),
                    float(np.linalg.norm(new_t[pi] - new_h[pi])), 0.08 * H)
        near_j = np.linalg.norm(Vall - new_h[ci], axis=1) <= 1.25 * L_ref
        sel = np.flatnonzero((mass_pc > 0.05) & near_j)
        if len(sel) < 8:
            continue
        moved_vert[sel] = True
        P_sel = Vall[sel]
        f_old = w_c[sel] / np.maximum(mass_pc[sel], 1e-12)
        rel = P_sel - old_h[ci]
        s_old = rel @ ax
        s_new = s_old - ds
        perp = np.linalg.norm(rel - s_old[:, None] * ax[None, :], axis=1)
        # Fit the 1D transition curve g(s) strictly on the limb cylinder around the joint
        # (prevents off-axis skirt/tunic/opposite-hip vertices from polluting the hip or shoulder curve).
        core = perp <= 0.55 * L_ref
        if core.sum() < 8:
            core = np.ones(len(sel), dtype=bool)
        # Fit a smooth C-infinity sigmoid g(s) = 1 / (1 + exp(-(s - s0) / w)) directly to the
        # mesh's own blend band (zero empty-bin noise on coarse meshes; smooth band avoids creasing).
        blend_m = core & (f_old > 0.12) & (f_old < 0.88)
        if blend_m.sum() >= 4:
            bw = mass_pc[sel[blend_m]] * (4.0 * f_old[blend_m] * (1.0 - f_old[blend_m]))
            s0 = float(np.sum(bw * s_old[blend_m]) / np.maximum(np.sum(bw), 1e-12))
            std_s = float(np.sqrt(np.sum(bw * (s_old[blend_m] - s0) ** 2) / np.maximum(np.sum(bw), 1e-12)))
            w_sig = max(std_s * 1.15, 0.12 * L_ref)
        else:
            s0 = 0.0
            w_sig = 0.14 * L_ref
        g_old = 1.0 / (1.0 + np.exp(-np.clip((s_old - s0) / w_sig, -20.0, 20.0)))
        g_new = 1.0 / (1.0 + np.exp(-np.clip((s_new - s0) / w_sig, -20.0, 20.0)))
        # Taper shift smoothly along axis and radially so far ends and off-axis skirts stay anchored
        t_ax = np.clip(1.0 - (np.abs(s_new - s0) / (1.05 * L_ref)) ** 3, 0.0, 1.0)
        t_rad = np.clip(1.0 - np.maximum(perp - 0.55 * L_ref, 0.0) / (0.35 * L_ref), 0.0, 1.0)
        taper = t_ax * t_rad
        f_new = np.clip(f_old + taper * (g_new - g_old), 0.0, 1.0)
        scale_p = np.where(w_p[sel] > 1e-6, (mass_pc[sel] * (1.0 - f_new)) / np.maximum(w_p[sel], 1e-12), 0.0)
        scale_c = np.where(w_c[sel] > 1e-6, (mass_pc[sel] * f_new) / np.maximum(w_c[sel], 1e-12), 0.0)
        for pc in p_cols:
            if pc == pi:
                W_trans[sel, pc] = np.where(w_p[sel] > 1e-6, W_trans[sel, pc] * scale_p, mass_pc[sel] * (1.0 - f_new))
            else:
                W_trans[sel, pc] = W_trans[sel, pc] * scale_p
        for cc in c_cols:
            if cc == ci:
                W_trans[sel, cc] = np.where(w_c[sel] > 1e-6, W_trans[sel, cc] * scale_c, mass_pc[sel] * f_new)
            else:
                W_trans[sel, cc] = W_trans[sel, cc] * scale_c

    # Blend transported weights with fresh bone heat for large structural or perpendicular moves.
    has_o = Wall_o.sum(1) > 0.5
    v_alpha = np.where((Wall_o > 0.05) | (Wall_n > 0.05), bone_alpha[None, :], 0.0).max(axis=1)
    v_alpha = np.where(has_o, v_alpha, 1.0)[:, None]
    Wall = (1.0 - v_alpha) * W_trans + v_alpha * Wall_n

    # Localized welded ARAP practice-pose refit (on single-piece/main-body meshes only so separate
    # clothing layers never drift off the body underneath) + welded untear on moved joints.
    if Ts:
        from . import fit
        Tall = np.concatenate(Ts)
        active_v = moved_vert | (v_alpha[:, 0] > 0.01)
        if active_v.any():
            for _ in range(2):
                hit_t = active_v[Tall].any(axis=1)
                if hit_t.any():
                    active_v[Tall[hit_t].ravel()] = True
            t_sub = Tall[active_v[Tall].all(axis=1)]
            if len(t_sub):
                sub_v = np.unique(t_sub)
                if len(sub_v) <= 60000:
                    loc_map = np.full(len(Vall), -1, dtype=np.int64)
                    loc_map[sub_v] = np.arange(len(sub_v))
                    V_sub = Vall[sub_v]
                    T_sub = loc_map[t_sub]
                    W_sub = Wall[sub_v]
                    Vw, Tw, inv, ok = skin.weld(V_sub, T_sub, 1e-4 * H, only=skin.borders(len(V_sub), T_sub))
                    Tw = Tw[ok]
                    if len(Tw):
                        Ww = np.zeros((len(Vw), len(names)), dtype=np.float64)
                        cnt = np.bincount(inv, minlength=len(Vw)).astype(np.float64)[:, None]
                        for j in range(len(names)):
                            Ww[:, j] = np.bincount(inv, weights=W_sub[:, j], minlength=len(Vw))
                        Ww /= np.maximum(cnt, 1.0)
                        mean_e = float(np.linalg.norm(Vw[Tw[:, 0]] - Vw[Tw[:, 1]], axis=1).mean())
                        # Run ARAP practice-pose refit when one dominant body mesh holds >= 85% of
                        # vertices (e.g. body + eyes), skipping multi-layer clothed assemblies so
                        # separate garments stay locked in step with the body underneath.
                        max_mesh_share = max(len(ob.data.vertices) for ob in valid_meshes) / max(len(Vall), 1)
                        if max_mesh_share >= 0.85 and len(Vw) <= 35000 and mean_e <= fit.COARSE * fit.EDGE * H:
                            Ww = fit.fit(Vw, Tw, Ww, rig, names, H)
                        fit.untear(Vw, Tw, Ww, rig, names, np.ones(len(Vw), bool))
                        Wall[sub_v] = Ww[inv]

    pos = 0
    for ob in valid_meshes:
        n = len(ob.data.vertices)
        Wb = skin.clean(Wall[pos : pos + n], max_influences)
        skin._write(ob, Wb, names, None, max_influences)
        pos += n


def apply_joints(context, rig, max_influences=4):
    """Rebuild controls and skin from the edited deform bones."""
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    context.view_layer.objects.active = rig
    rig.data.use_mirror_x = False
    was_no_arms = int(rig.get("rf_no_arms", 0))
    meshes = skinned_meshes(rig)
    is_humanoid = "pelvis" in rig.data.bones and "upperarm.L" in rig.data.bones
    old_jpos = rig.get("rf_jpos")
    deform_names = [b.name for b in rig.data.bones if b.use_deform and b.get(skeleton.ROLE) != "root"]
    old_W = _read_deform_weights(meshes, deform_names) if (is_humanoid and old_jpos and meshes) else None
    bpy.ops.object.mode_set(mode="EDIT")
    # A real move of an arm bone, not a nudge: a clavicle moved, or a parent dragging the upper
    # arm's head a little, must not skin stub arms over a walker's hips.
    tol = 0.01 * float(rig.get("rf_height", 1.8))
    for b in rig.data.edit_bones:
        if b.use_deform and "rf_z" in b:
            b.align_roll(Vector(b["rf_z"]))
        stub = b.get("rf_stub") if str(b.get(skeleton.ROLE, "")).partition(".")[0] in ("upperarm", "forearm") else None
        if stub is not None and ((b.head - Vector(stub[:3])).length > tol or (b.tail - Vector(stub[3:])).length > tol):
            rig["rf_no_arms"] = 0  # the user moved the stub arms onto real ones: trust them and skin them
    eb = rig.data.edit_bones
    for s in ("L", "R"):  # the helpers stay on their limb bones as the user placed them
        up, sw = eb.get(f"upperarm.{s}"), eb.get(f"upperarm_swing.{s}")
        if up is not None and sw is not None:
            sw.head, sw.tail, sw.roll = up.head, skeleton.swing_tail(up.head, up.tail), up.roll
        fa, tw = eb.get(f"forearm.{s}"), eb.get(f"forearm_twist.{s}")
        mid = 0.5 * (fa.head + fa.tail) if fa is not None else None
        # Over the wrist half of the forearm, as built; untouched when the forearm did not move, as
        # rewriting it changes its numbers by rounding, and the skin by that much.
        if tw is not None and ((tw.head - mid).length > 1e-6 * tol or (tw.tail - fa.tail).length > 1e-6 * tol):
            tw.head, tw.tail, tw.roll = mid, fa.tail.copy(), fa.roll
        ut = eb.get(f"upperarm_twist.{s}")
        umid = 0.5 * (up.head + up.tail) if up is not None else None
        # Over the shoulder half of the upper arm, as built; untouched when the upper arm did not move.
        if ut is not None and ((ut.head - up.head).length > 1e-6 * tol or (ut.tail - umid).length > 1e-6 * tol):
            ut.head, ut.tail, ut.roll = up.head.copy(), umid, up.roll
    bpy.ops.object.mode_set(mode="OBJECT")
    parts.save(rig, parts.sync_from_bones(rig, parts.load(rig)))
    meshes = skinned_meshes(rig)
    with rest_shape(meshes):
        dg = context.evaluated_depsgraph_get()
        dg.update()
        V, _ = detect.gather(meshes, dg) if meshes else (None, None)
    controls.build(context, rig, V)
    vis = rig.get("rf_vis")
    if vis:
        for c in rig.data.collections:
            if c.name in vis:
                c.is_visible = bool(vis[c.name])
    lines = skin.skin(context, rig, meshes, max_influences=max_influences) if meshes else []
    if old_W is not None and meshes and int(rig.get("rf_no_arms", 0)) == was_no_arms:
        now_names = [b.name for b in rig.data.bones if b.use_deform and b.get(skeleton.ROLE) != "root"]
        if now_names == deform_names:
            _blend_repinned_weights(rig, meshes, now_names, old_W, old_jpos, max_influences)
    return lines


def reskin(context, rig, max_influences=4):
    meshes = skinned_meshes(rig)
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    lines = skin.skin(context, rig, meshes, max_influences=max_influences)
    rig["rf_jpos"] = {b.name: list(b.head_local) + list(b.tail_local) for b in rig.data.bones if b.use_deform}
    return lines


def _mesh_points(context, meshes):
    with rest_shape(meshes):
        dg = context.evaluated_depsgraph_get()
        dg.update()
        return detect.gather(meshes, dg)


def new_custom_rig(context, objects=None, name="Custom", preset="custom", max_influences=4):
    """Create a modular Rigifier rig from a creature preset (`custom`, `quadruped`, `arachnid`,
    `winged`, `octopus`) without humanoid detection. Every module is immediately editable in
    Adjust Joints (repin, resize joint counts, swap end-effectors or types)."""
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    meshes = list(objects) if objects is not None else character_meshes(context)
    if meshes:
        Vw, Tw = _mesh_points(context, meshes)
        lo, hi = Vw.min(0), Vw.max(0)
        height = max(float(hi[2] - lo[2]), float(np.linalg.norm(hi - lo)) * 0.5, 0.02)
        floor = float(lo[2])
        base_name = max(meshes, key=lambda o: len(o.data.vertices)).name
        home = next((c for c in meshes[0].users_collection
                     if c != context.scene.collection and _included(context.view_layer, c)), None)
    else:
        Vw = Tw = None
        lo, hi = parts.presets_mod.DEFAULT_LO, parts.presets_mod.DEFAULT_HI
        height, floor = float(hi[2] - lo[2]), float(lo[2])
        base_name, home = (name if name != "Custom" else preset.capitalize()), None

    core_bones, preset_mods = parts.presets_mod.build_preset(preset, lo, hi, V=Vw, T=Tw)
    arm = bpy.data.armatures.new(f"{base_name}_rig")
    rig = bpy.data.objects.new(f"{base_name}_rig", arm)
    (home or context.scene.collection).objects.link(rig)
    rig[MARK] = 1
    rig["rf_kind"] = preset
    rig["rf_height"] = height
    rig["rf_floor"] = floor

    context.view_layer.objects.active = rig
    for o in context.selected_objects:
        o.select_set(False)
    rig.select_set(True)
    rig.hide_set(False)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.edit_bones
    rh, rt = core_bones["root"]
    rb = eb.new("root")
    rb.head, rb.tail = Vector(rh), Vector(rt)
    rb.align_roll(Vector((0.0, 0.0, 1.0)))
    rb["rf_z"] = (0.0, 0.0, 1.0)
    rb.use_deform = True
    rb[skeleton.ROLE] = "root"

    bh, bt = core_bones["body"]
    bb = eb.new("body")
    bb.head, bb.tail = Vector(bh), Vector(bt)
    bz = Vector((0.0, 0.0, 1.0)) if abs((bb.tail - bb.head).normalized().z) < 0.7 else Vector((0.0, -1.0, 0.0))
    bb.align_roll(bz)
    bb["rf_z"] = tuple(bz)
    bb.use_deform = True
    bb[skeleton.ROLE] = "body"
    bb.parent = rb

    parts.save(rig, preset_mods)
    if preset_mods:
        parts.build_deform(arm, preset_mods, height)
    bpy.ops.object.mode_set(mode="OBJECT")

    controls.build(context, rig, Vw)
    lines = []
    if meshes:
        lines = skin.skin(context, rig, meshes, max_influences=max_influences)
        _rebuild_sim_colliders(context, rig, meshes)
    short_names = {"quadruped": "Quadruped", "arachnid": "Arachnid", "winged": "Winged",
                   "octopus": "Octopus", "custom": "Custom"}
    short_lbl = short_names.get(preset, preset.capitalize())
    n_bones = sum(1 for b in arm.bones if b.use_deform)
    hint = "Mesh fitted — Adjust Joints" if meshes else "Adjust Joints to fit mesh"
    summary = [f"{short_lbl}: {n_bones} bones, {len(preset_mods)} parts", hint]
    rig["rf_summary"] = "\n".join(summary)
    return rig, summary + lines


def _rebuild_sim_colliders(context, rig, meshes):
    plan = parts.load(rig)
    has_sim = any(m["kind"] in ("hair", "cloth") and m.get("sim", {}).get("use_colliders", True) for m in plan)
    if has_sim and meshes:
        from .modules import sim as sim_mod
        sim_mod.ensure_body_collider(context, rig, meshes)


def rebuild_parts(context, rig, max_influences=4, only_near=None):
    """Recreate every part's bones from the plan, then the controls and the skin."""
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    context.view_layer.objects.active = rig
    controls.strip_constraints(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    rig.data.use_mirror_x = False
    eb = rig.data.edit_bones
    for b in [b for b in eb if str(b.get(skeleton.ROLE, "")).startswith(parts.PREFIX)]:
        eb.remove(b)
    parts.build_deform(rig.data, parts.load(rig), float(rig["rf_height"]))
    bpy.ops.object.mode_set(mode="OBJECT")
    meshes = skinned_meshes(rig)
    V = _mesh_points(context, meshes)[0] if meshes else None
    controls.build(context, rig, V)
    lines = skin.skin(context, rig, meshes, max_influences=max_influences, only_near=only_near) if meshes else []
    _rebuild_sim_colliders(context, rig, meshes)
    return lines


def _rig_centre_x(rig):
    mw = rig.matrix_world
    for bn in ("pelvis", "body", "root"):
        if bn in rig.data.bones:
            return float((mw @ rig.data.bones[bn].head_local).x)
    return float(mw.translation.x)


def _to_rig_space(rig, mods):
    inv = rig.matrix_world.inverted()
    for p in mods:
        p["joints"] = [list(inv @ Vector(j)) for j in p["joints"]]
        if p.get("end_joints"):
            p["end_joints"] = [list(inv @ Vector(j)) for j in p["end_joints"]]
        if "columns" in p:
            p["columns"] = [[list(inv @ Vector(j)) for j in col] for col in p["columns"]]


def add_part(context, rig, tip, name="", max_influences=4, kind="tentacle", segments=0,
             grid_cols=3, spawn=False, mirror=True, parent="", end_effector="none"):
    """Add a custom bone module (trace from mesh at `tip`, or spawn directly at `tip`)."""
    meshes = skinned_meshes(rig)
    cx = _rig_centre_x(rig)
    height = float(rig.get("rf_height", 1.8))
    if spawn or not meshes:
        new = parts.spawn_part(rig, tip, height, cx, kind=kind, name=name, segments=segments,
                               grid_cols=grid_cols, parent=parent, mirror=mirror,
                               end_effector=end_effector)
    else:
        V, T = _mesh_points(context, meshes)
        new = parts.make_part(V, T, tip, height, rig, cx, name=name, kind=kind, segments=segments,
                              grid_cols=grid_cols, mirror=mirror, end_effector=end_effector)
    if not new:
        return None
    _to_rig_space(rig, new)
    plan = parts.load(rig)
    taken = {p["name"] for p in plan}
    base = new[0]["name"]
    k = 2
    while new[0]["name"] in taken:
        for p in new:
            p["name"] = f"{base}{k}"
        k += 1
    parts.save(rig, plan + new)
    lines = rebuild_parts(context, rig, max_influences, {b for p in new for b in parts.bone_names(p)})
    sides = " and ".join(p["side"] for p in new if p["side"])
    segs = len(new[0]["joints"]) - 1
    extra = f"{len(new[0]['columns'])}x{segs}" if new[0]["kind"] == "cloth" else f"{segs} joints"
    return [f"Added {new[0]['kind']} '{new[0]['name']}'" + (f" ({sides})" if sides else "")
            + f", {extra}"] + lines


def remove_part(context, rig, name, max_influences=4):
    plan = [p for p in parts.load(rig) if p["name"] != name]
    parts.save(rig, plan)
    return rebuild_parts(context, rig, max_influences)


def resize_part(context, rig, name, segments, grid_cols=None, max_influences=4):
    """Change the segment/joint count (and cloth columns) of a module and its mirror twin."""
    plan = parts.load(rig)
    changed = []
    out = []
    for p in plan:
        if p["name"] == name or parts.mod_key(p) == name:
            p = parts.resample_module(p, segments, grid_cols=grid_cols)
            changed.append(p)
        out.append(p)
    if not changed:
        return []
    parts.save(rig, out)
    return rebuild_parts(context, rig, max_influences, {b for p in changed for b in parts.bone_names(p)})


def convert_part(context, rig, name, new_kind, max_influences=4):
    """Convert an existing module (and its mirror twin) to another custom bone type."""
    plan = parts.load(rig)
    changed = []
    out = []
    for p in plan:
        if p["name"] == name or parts.mod_key(p) == name:
            p = parts.convert_module(p, new_kind)
            changed.append(p)
        out.append(p)
    if not changed:
        return []
    parts.save(rig, out)
    return rebuild_parts(context, rig, max_influences, {b for p in changed for b in parts.bone_names(p)})


def set_part_bend_back(context, rig, name, bend_back, max_influences=4):
    """Toggle backward hinge bend (digitigrade/mech/insect) on a custom limb module."""
    plan = parts.load(rig)
    changed = False
    for p in plan:
        if (p["name"] == name or parts.mod_key(p) == name) and p["kind"] == "limb":
            p["bend_back"] = bool(bend_back)
            changed = True
    if not changed:
        return []
    parts.save(rig, plan)
    return rebuild_parts(context, rig, max_influences)


def set_part_end_effector(context, rig, name, end_effector, max_influences=4):
    """Switch the end-effector sub-module (`none`, `foot`, `hand`) on a custom limb and its twin."""
    if end_effector not in ("none", "foot", "hand"):
        return []
    plan = parts.load(rig)
    changed = []
    for p in plan:
        if (p["name"] == name or parts.mod_key(p) == name) and p["kind"] == "limb":
            if p.get("end_effector") != end_effector:
                p["end_effector"] = end_effector
                p.pop("end_joints", None)
                changed.append(p)
    if not changed:
        return []
    parts.save(rig, plan)
    return rebuild_parts(context, rig, max_influences, {b for p in changed for b in parts.bone_names(p)})


def set_part_preset(rig, name, preset):
    """Live-update the cloth/hair physics preset on a sim module (and its mirror twin)."""
    from .modules import sim as sim_mod
    for p in parts.load(rig):
        if (p["name"] == name or parts.mod_key(p) == name) and p["kind"] in ("hair", "cloth"):
            sim_mod.set_preset(rig, p, preset)


def bake_part_sim(context, rig, name, frame_start=None, frame_end=None):
    """Bake cloth/hair simulation to FK keyframes for a module (and its mirror twin)."""
    from .modules import sim as sim_mod
    baked = 0
    for p in parts.load(rig):
        if (p["name"] == name or parts.mod_key(p) == name) and p["kind"] in ("hair", "cloth"):
            sim_mod.bake_sim_to_fk(context, rig, p, frame_start, frame_end)
            baked += 1
    return baked


def update_body_collider(context, rig):
    """Rebuild the automatic collision proxy mesh for cloth/hair simulation."""
    meshes = skinned_meshes(rig)
    if not meshes:
        return None
    from .modules import sim as sim_mod
    return sim_mod.ensure_body_collider(context, rig, meshes)
