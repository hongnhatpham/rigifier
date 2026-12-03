"""Export a rigged character the way each engine wants it, with no settings to learn.

Only the deform skeleton goes out, with every action baked (controls and IK are Blender-only).
Names are swapped in for the export and back after, so the Blender file never changes.

Profiles:
- `"AUTO"` (default): uses `"GENERIC"` for custom/creature rigs (`rig.get("rf_kind")` set or no
  `"pelvis"` bone), and `"HUMANOID"` for standard humanoids.
- `"HUMANOID"`:
  - Unity: FBX, FBX Units Scale, no leaf bones, Unity Humanoid names.
  - Unreal: FBX, FBX Units Scale, armature named "Armature" (so `root` is skeleton root), UE names.
  - Godot: GLB with Godot's SkeletonProfileHumanoid names.
- `"GENERIC"`:
  - Preserves readable custom/creature deform bone names (converting `.L`/`.R` to `_l`/`_r`),
    never folds humanoid helper bones, and emits generic skeleton import tips.
"""

from __future__ import annotations

from contextlib import contextmanager
import os

import bpy

from . import motion
from .pipeline import skinned_meshes
from .skeleton import ROLE, engine_name

EXT = {"UNITY": ".fbx", "UNREAL": ".fbx", "GODOT": ".glb"}


def default_path(rig, engine):
    folder = bpy.path.abspath("//") if bpy.data.filepath else os.path.expanduser("~")
    base = rig.name[:-4] if rig.name.endswith("_rig") else rig.name
    return os.path.join(folder, f"{bpy.path.clean_name(base)}_{engine.lower()}{EXT[engine]}")


def generic_bone_name(name: str) -> str:
    """Engine-friendly deform bone name for custom/creature rigs (`.L`/`.R` -> `_l`/`_r`)."""
    if name.endswith((".L", ".R")):
        return f"{name[:-2]}_{name[-1].lower()}"
    return name


def resolve_profile(rig, profile: str = "AUTO") -> str:
    """Resolve `"AUTO"` into `"GENERIC"` (custom/creature) or `"HUMANOID"`."""
    prof = (profile or "AUTO").upper()
    if prof == "AUTO":
        return "GENERIC" if (rig.get("rf_kind") or "pelvis" not in rig.data.bones) else "HUMANOID"
    if prof not in ("HUMANOID", "GENERIC"):
        raise ValueError(f"Unknown export profile: {profile!r} (expected 'AUTO', 'HUMANOID', or 'GENERIC')")
    return prof


class _Renamed:
    """Swap deform bones (and for Unreal the armature) to engine names, and back on exit."""

    def __init__(self, rig, engine, profile="HUMANOID"):
        self.rig, self.engine, self.profile = rig, engine, profile
        self.bones = []
        self.obj = None
        self.moved = []  # other datablocks renamed out of the way, put back on exit

    def __enter__(self):
        rig = self.rig
        plan = []
        for b in rig.data.bones:
            if not b.use_deform:
                continue
            if self.profile == "GENERIC":
                new = generic_bone_name(b.name)
            else:
                role = b.get(ROLE)
                if not role:
                    continue
                new = engine_name(role, self.engine)
            if new != b.name:
                plan.append((b, b.name, new))
        # Check every target name before touching anything, so a clash never leaves a half-renamed rig.
        moving = {b.name for b, _, _ in plan}
        for _, _, new in plan:
            if new in rig.data.bones and new not in moving:
                raise RuntimeError(f"Bone '{new}' already exists; rename it before exporting.")
        # Two passes through unique temporary names, so swaps never collide.
        for i, (b, _, _) in enumerate(plan):
            b.name = f"__rf_tmp_{i}"
        for b, old, new in plan:
            b.name = new
            self.bones.append((b, old))
        if self.engine == "UNREAL":
            self.obj = (rig.name, rig.data.name)
            for idb in (bpy.data.objects.get("Armature"), bpy.data.armatures.get("Armature")):
                if idb is not None and idb not in (rig, rig.data):
                    self.moved.append((idb, idb.name))
                    idb.name = "Armature_moved_by_rigifier"
            rig.name = "Armature"
            rig.data.name = "Armature"
        return self

    def __exit__(self, *exc):
        for i, (b, _) in enumerate(self.bones):
            b.name = f"__rf_back_{i}"
        for b, old in self.bones:
            b.name = old
        if self.obj:
            self.rig.name, self.rig.data.name = self.obj
        for idb, name in self.moved:
            idb.name = name
        return False


def _sim_proxies(rig):
    """Find Cloth/Hair simulation proxy meshes owned by `rig` (rename-proof via `rf_owner_id`)."""
    rid = rig.get("rf_id")
    proxies = []
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        is_proxy = bool(ob.get("rf_sim_proxy") == 1 or ob.name.startswith("RF_SIM_"))
        if not is_proxy:
            continue
        owner_id = ob.get("rf_owner_id")
        if rid is not None and owner_id is not None:
            owned = (owner_id == rid)
        else:
            owned = (ob.get("rf_owner") == rig.name or ob.parent == rig)
        if owned:
            proxies.append(ob)
    return proxies


@contextmanager
def _warm_sim_caches(context, rig, actions, proxies):
    """Warm up Cloth/Hair simulation caches from `point_cache.frame_start` through each clip's end
    before FBX/GLB bakes deform bone transforms.

    For a single clip, temporarily bakes unbaked point caches over `[min(cache_start, f0), f1]`
    so glTF's `export_rest_position_armature=True` toggle cannot invalidate the dynamic cache, then
    frees the temporary bake and restores original cache ranges on exit.
    """
    if not actions or not proxies:
        yield
        return
    cloth_caches = [
        (ob, md.point_cache)
        for ob in proxies
        for md in ob.modifiers
        if md.type == "CLOTH" and getattr(md, "point_cache", None) is not None
    ]
    if not cloth_caches:
        yield
        return

    ad = rig.animation_data
    nla_tracks = list(ad.nla_tracks) if ad else []
    saved_mutes = [(tr, tr.mute) for tr in nla_tracks]
    saved_ranges = [(ob, pc, pc.frame_start, pc.frame_end, pc.is_baked) for ob, pc in cloth_caches]

    # Collect per-clip (track_or_None, f0, f1) spans from active NLA strips (or actions directly).
    clips = []
    seen_acts = set()
    for tr in nla_tracks:
        if tr.mute:
            continue
        for st in tr.strips:
            if st.action and not st.mute:
                seen_acts.add(st.action)
                clips.append((tr, int(st.frame_start), int(st.frame_end)))
    for act in actions:
        if act not in seen_acts:
            clips.append((None, int(act.frame_range[0]), int(act.frame_range[1])))

    if not clips:
        yield
        return

    temp_baked = []
    try:
        cache_min = min(pc.frame_start for _, pc in cloth_caches)
        if len(clips) == 1:
            _, f0, f1 = clips[0]
            start = min(cache_min, f0)
            for ob, pc in cloth_caches:
                if pc.is_baked:
                    continue
                pc.frame_start = start
                pc.frame_end = max(f1, start + 1)
                context.scene.frame_set(start)
                baked_ok = False
                try:
                    with context.temp_override(scene=context.scene, active_object=ob, point_cache=pc):
                        bpy.ops.ptcache.bake(bake=True)
                    baked_ok = pc.is_baked
                except Exception:  # noqa: BLE001
                    baked_ok = False
                if baked_ok:
                    temp_baked.append((ob, pc))
                else:
                    for f in range(start, f1 + 1):
                        context.scene.frame_set(f)
        else:
            max_end = max(f1 for _, _, f1 in clips)
            for _, pc in cloth_caches:
                if pc.frame_end < max_end:
                    pc.frame_end = max_end
            for clip_idx, (tr, f0, f1) in enumerate(clips):
                if tr is not None:
                    for other_tr, _ in saved_mutes:
                        other_tr.mute = (other_tr != tr)
                start = min(cache_min, f0)
                if clip_idx > 0:
                    for ob, pc in cloth_caches:
                        if not pc.is_baked:
                            pc.frame_start = start
                            ob.update_tag(refresh={"DATA"})
                for f in range(start, f1 + 1):
                    context.scene.frame_set(f)
            for tr, was_muted in saved_mutes:
                tr.mute = was_muted
        yield
    finally:
        for ob, pc in temp_baked:
            try:
                with context.temp_override(scene=context.scene, active_object=ob, point_cache=pc):
                    bpy.ops.ptcache.free_bake()
            except Exception:  # noqa: BLE001
                pass
        for tr, was_muted in saved_mutes:
            tr.mute = was_muted
        for _, pc, c0, c1, _ in saved_ranges:
            if pc.frame_start != c0:
                pc.frame_start = c0
            if pc.frame_end != c1:
                pc.frame_end = c1


def export(context, rig, engine, filepath, animations=True, profile="AUTO"):
    """Write the character for `engine` to `filepath`. Returns a short report."""
    prof = resolve_profile(rig, profile)
    filepath = bpy.path.ensure_ext(bpy.path.abspath(filepath), EXT[engine])
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    meshes = skinned_meshes(rig)
    if not meshes:
        raise RuntimeError("This rig has no skinned meshes to export.")
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    was_testing = motion.is_playing(rig)
    if was_testing:
        motion.stop(context, rig)
    frame = context.scene.frame_current
    hidden = {o: o.hide_get() for o in [rig, *meshes]}
    selected = [o for o in context.selected_objects]
    active = context.view_layer.objects.active
    for o in selected:
        o.select_set(False)
    for o in [rig, *meshes]:
        o.hide_set(False)
        o.select_set(True)
    missed = [o.name for o in [rig, *meshes] if not o.select_get()]
    if missed:
        raise RuntimeError(f"Can't export {', '.join(missed)}: show it in the viewport and include its collection")
    context.view_layer.objects.active = rig
    actions = rig_actions(rig) if animations else []
    shape_keys = any(m.data.shape_keys for m in meshes)
    sim_proxies = _sim_proxies(rig)
    tracks = _clip_tracks(rig, actions)
    folded = None
    # Build animates faces appearing, which no engine plays (at the first frame it shows none):
    # the file gets the whole mesh.
    built = [(m, m.show_viewport, m.show_render) for o in meshes for m in o.modifiers if m.type == "BUILD"]
    for m, _, _ in built:
        m.show_viewport = m.show_render = False
    try:
        if prof == "HUMANOID" and engine in ("UNITY", "GODOT"):
            folded = _fold_twist(rig, meshes)
        with _warm_sim_caches(context, rig, actions, sim_proxies), _Renamed(rig, engine, profile=prof):
            if engine in ("UNITY", "UNREAL"):
                bpy.ops.export_scene.fbx(
                    filepath=filepath,
                    use_selection=True,
                    object_types={"ARMATURE", "MESH"},
                    apply_unit_scale=True,
                    apply_scale_options="FBX_SCALE_UNITS",
                    axis_forward="-Z",
                    axis_up="Y",
                    use_mesh_modifiers=True,
                    mesh_smooth_type="FACE",
                    use_armature_deform_only=True,
                    add_leaf_bones=False,
                    primary_bone_axis="Y",
                    secondary_bone_axis="X",
                    armature_nodetype="NULL",
                    bake_anim=bool(actions),
                    bake_anim_use_all_bones=True,
                    bake_anim_use_nla_strips=True,  # one clip per strip: only this rig's clips
                    bake_anim_use_all_actions=False,
                    bake_anim_force_startend_keying=True,
                    bake_anim_simplify_factor=0.0,
                    path_mode="COPY",
                    embed_textures=True,
                )
            else:
                _gltf_in_metres(context, [rig, *meshes], lambda: bpy.ops.export_scene.gltf(
                    filepath=filepath,
                    export_format="GLB",
                    use_selection=True,
                    export_apply=not shape_keys,
                    export_yup=True,
                    export_skins=True,
                    export_def_bones=True,
                    export_influence_nb=int(rig.get("rf_max_weights", 4)),
                    export_animations=bool(actions),
                    export_animation_mode="NLA_TRACKS",
                    export_force_sampling=True,
                    export_rest_position_armature=True,
                ))
    finally:
        for m, vp, rd in built:
            m.show_viewport, m.show_render = vp, rd
        _unfold_twist(rig, meshes, folded)
        _remove_tracks(rig, tracks)
        context.scene.frame_set(frame)
        for o, h in hidden.items():
            o.hide_set(h)
            o.select_set(False)
        for o in selected:
            o.select_set(True)
        context.view_layer.objects.active = active
    n_bones = sum(1 for b in rig.data.bones if b.use_deform)
    clips = len(actions) if animations else 0
    lines = [f"Exported to {filepath}", f"{os.path.basename(filepath)}: {n_bones} bones, {clips} clip(s)"]
    lines += GENERIC_TIPS[engine] if prof == "GENERIC" else TIPS[engine]
    return lines


def _gltf_in_metres(context, objects, write):
    """glTF is in metres, and Blender's exporter ignores the scene's unit scale: a character modelled
    in centimetres reached Godot 100 times too big (FBX converts it). Rather than leaving a 0.01
    scale on the top node (which kept Godot's Skeleton3D bones in centimetres and added scale tracks),
    temporarily bake the unit scale into the exported armature bones, mesh geometry, and translation
    keyframes while `write` runs, then restore every original value verbatim."""
    from mathutils import Matrix
    k = float(context.scene.unit_settings.scale_length)
    if abs(k - 1.0) <= 1e-9:
        write()
        return
    S = Matrix.Scale(k, 4)
    arms = [o for o in objects if o.type == "ARMATURE"]
    meshes = [o for o in objects if o.type == "MESH"]
    tops = [o for o in objects if o.parent not in objects]

    saved_top_mw = {o: o.matrix_world.copy() for o in tops}
    saved_child_mat = {o: (o.matrix_basis.copy(), o.matrix_parent_inverse.copy()) for o in objects if o not in tops}
    saved_mesh_co = {}
    saved_eb = {}
    saved_pb_loc = {}
    saved_con = []
    saved_fcurves = []
    active = context.view_layer.objects.active
    prev_mode = context.mode
    try:
        # 1. Scale mesh vertex coordinates directly in local space (avoiding duplicate data transforms)
        seen_me = set()
        for m in meshes:
            if m.data in seen_me:
                continue
            seen_me.add(m.data)
            co = [v.co.copy() for v in m.data.vertices]
            sk_co = []
            if m.data.shape_keys:
                for kb in m.data.shape_keys.key_blocks:
                    sk_co.append((kb, [d.co.copy() for d in kb.data]))
            saved_mesh_co[m.data] = (co, sk_co)
            m.data.transform(S)
            if m.data.shape_keys:
                for kb in m.data.shape_keys.key_blocks:
                    for d in kb.data:
                        d.co *= k

        # 2. Scale armature rest bones in edit mode + pose translation/constraint distances
        for ar in arms:
            saved_pb_loc[ar] = {p.name: p.location.copy() for p in ar.pose.bones}
            for p in ar.pose.bones:
                for c in p.constraints:
                    if hasattr(c, "rest_length") and c.rest_length > 0.0:
                        saved_con.append((c, "rest_length", c.rest_length))
                    if hasattr(c, "distance") and c.distance > 0.0:
                        saved_con.append((c, "distance", c.distance))
            context.view_layer.objects.active = ar
            bpy.ops.object.mode_set(mode="EDIT")
            saved_eb[ar] = {b.name: (b.head.copy(), b.tail.copy(), b.roll) for b in ar.data.edit_bones}
            for b in ar.data.edit_bones:
                b.head = b.head * k
                b.tail = b.tail * k
            bpy.ops.object.mode_set(mode="OBJECT")
            for p in ar.pose.bones:
                p.location = p.location * k
            # Scale translation fcurves on every action bound to this armature (active or NLA strips)
            acts = set()
            ad = ar.animation_data
            if ad:
                if ad.action:
                    acts.add(ad.action)
                for tr in ad.nla_tracks:
                    for st in tr.strips:
                        if st.action:
                            acts.add(st.action)
            for act in acts:
                for fc in _action_fcurves(act):
                    if fc.data_path.endswith(".location") or fc.data_path == "location":
                        pts = [(kp.co.y, kp.handle_left.y, kp.handle_right.y) for kp in fc.keyframe_points]
                        saved_fcurves.append((fc, pts))
                        for kp in fc.keyframe_points:
                            kp.co.y *= k
                            kp.handle_left.y *= k
                            kp.handle_right.y *= k
                        fc.update()
        for c, attr, val in saved_con:
            setattr(c, attr, val * k)

        # 3. Scale object translations (never object scale, keeping node scale at 1.0!)
        for o in tops:
            mw = o.matrix_world.copy()
            mw.translation = mw.translation * k
            o.matrix_world = mw
        for o in objects:
            if o not in tops:
                mb = o.matrix_basis.copy()
                mpi = o.matrix_parent_inverse.copy()
                mb.translation = mb.translation * k
                mpi.translation = mpi.translation * k
                o.matrix_basis = mb
                o.matrix_parent_inverse = mpi

        if active is not None:
            context.view_layer.objects.active = active
        context.view_layer.update()
        write()
    finally:
        for fc, pts in saved_fcurves:
            for kp, (cy, ly, ry) in zip(fc.keyframe_points, pts):
                kp.co.y, kp.handle_left.y, kp.handle_right.y = cy, ly, ry
            fc.update()
        for c, attr, val in saved_con:
            setattr(c, attr, val)
        for ar, eb_map in saved_eb.items():
            context.view_layer.objects.active = ar
            bpy.ops.object.mode_set(mode="EDIT")
            for name, (hd, tl, rl) in eb_map.items():
                b = ar.data.edit_bones.get(name)
                if b is not None:
                    b.head, b.tail, b.roll = hd, tl, rl
            bpy.ops.object.mode_set(mode="OBJECT")
        for ar, pb_map in saved_pb_loc.items():
            for name, loc in pb_map.items():
                p = ar.pose.bones.get(name)
                if p is not None:
                    p.location = loc
        for me, (co, sk_co) in saved_mesh_co.items():
            for v, p in zip(me.vertices, co):
                v.co = p
            for kb, pts in sk_co:
                for d, p in zip(kb.data, pts):
                    d.co = p
            me.update()
        for o, (mb, mpi) in saved_child_mat.items():
            o.matrix_basis = mb
            o.matrix_parent_inverse = mpi
        for o, mw in saved_top_mw.items():
            o.matrix_world = mw
        if active is not None:
            context.view_layer.objects.active = active
        if prev_mode != "OBJECT" and active is not None:
            try:
                bpy.ops.object.mode_set(mode=prev_mode)
            except Exception:
                pass
        context.view_layer.update()


def _group(ob, name):
    vg = ob.vertex_groups.get(name)
    if vg is None:
        return {}
    return {v.index: g.weight for v in ob.data.vertices for g in v.groups if g.group == vg.index}


# Helper bones folded away for engines that retarget onto a humanoid profile: each one's skin goes
# to these bones in these shares. The shoulder helper turns half of the arm's swing, so half to the
# clavicle and half to the upper arm gives back the same blend (chest 1-f, arm f).
FOLDS = (("forearm_twist", (("forearm", 1.0),)), ("upperarm_twist", (("upperarm", 1.0),)),
         ("upperarm_swing", (("clavicle", 0.5), ("upperarm", 0.5))))


def _fold_twist(rig, meshes):
    """Engines that retarget onto a humanoid profile leave extra bones still, so a twist or swing
    helper would pinch retargeted clips: hand its skin to the bones it follows and leave it out of
    the file. Returns what _unfold_twist needs to put every weight back as it was."""
    saved = []
    for s in ("L", "R"):
        for kind, into in FOLDS:
            hb = f"{kind}.{s}"
            into = [(f"{n}.{s}", k) for n, k in into if f"{n}.{s}" in rig.data.bones]
            if hb not in rig.data.bones or not into:
                continue
            rig.data.bones[hb].use_deform = False
            total = sum(k for _, k in into)
            for m in meshes:
                h = _group(m, hb)
                if not h:
                    continue
                before = {n: _group(m, n) for n, _ in into}
                saved.append((m.name, hb, h, before, m.vertex_groups[hb].lock_weight))
                for n, k in into:
                    vg = m.vertex_groups.get(n) or m.vertex_groups.new(name=n)
                    for i, w in h.items():
                        vg.add([i], before[n].get(i, 0.0) + w * k / total, "REPLACE")
                m.vertex_groups.remove(m.vertex_groups[hb])
    return saved


def _unfold_twist(rig, meshes, saved):
    if saved is None:
        return
    by_name = {m.name: m for m in meshes}
    for s in ("L", "R"):
        for kind, _ in FOLDS:
            if f"{kind}.{s}" in rig.data.bones:
                rig.data.bones[f"{kind}.{s}"].use_deform = True
    for mname, hb, h, before, locked in saved:
        m = by_name[mname]
        for n, old in before.items():
            vg = m.vertex_groups[n]
            for i in h:
                if i in old:
                    vg.add([i], old[i], "REPLACE")
                else:
                    vg.remove([i])
        vg = m.vertex_groups.new(name=hb)
        vg.lock_weight = locked
        for i, w in h.items():
            vg.add([i], w, "REPLACE")


def _action_fcurves(act):
    try:
        return [fc for layer in act.layers for strip in layer.strips
                for bag in strip.channelbags for fc in bag.fcurves]
    except AttributeError:  # Blender before slotted actions (4.2 / 4.3)
        return list(getattr(act, "fcurves", []))


def _paths(act):
    return [fc.data_path for fc in _action_fcurves(act)]


def _used_by(ob):
    ad = ob.animation_data
    if not ad:
        return set()
    acts = {ad.action} if ad.action else set()
    acts |= {st.action for tr in ad.nla_tracks if not tr.mute for st in tr.strips if st.action and not st.mute}
    return acts


def _made_for(act, rig):
    """True when one of the action's slots was made for this rig (keyed on it): slot names carry
    the object they were created on."""
    for slot in getattr(act, "slots", []):
        if slot.name_display == rig.name or slot.identifier == "OB" + rig.name:
            return True
    return False


def rig_actions(rig):
    """This rig's clips: the one it plays, the ones on its (unmuted) NLA, and stored clips that were
    keyed on it. Clips made for another character stay out even when bone names match."""
    mine = _used_by(rig)
    others = set()
    for ob in bpy.data.objects:
        if ob.type == "ARMATURE" and ob != rig:
            others |= _used_by(ob)
    names = {b.name for b in rig.data.bones}
    slotted = any(hasattr(a, "slots") for a in bpy.data.actions)
    for act in bpy.data.actions:
        if act in mine or act in others or act.name == motion.ACTION:
            continue
        if slotted:
            claimed = any(_made_for(act, ob) for ob in bpy.data.objects if ob.type == "ARMATURE" and ob != rig)
            fits = any(p.startswith('pose.bones["') and p.split('"')[1] in names for p in _paths(act))
            # Keyed on this rig, or a clip that fits it and no other armature claims (keyed before
            # a rename, or an imported clip stashed on no track).
            if _made_for(act, rig) or (fits and not claimed):
                mine.add(act)
        elif any(p.startswith('pose.bones["') and p.split('"')[1] in names for p in _paths(act)):
            mine.add(act)  # Blender before slotted actions: bone names are all there is to go on
    return sorted((a for a in mine if a.name != motion.ACTION), key=lambda a: a.name)


def _clip_tracks(rig, actions):
    """Temporary NLA tracks, one per clip the rig does not already have on its NLA."""
    ad = rig.animation_data or rig.animation_data_create()
    on_nla = {st.action for tr in ad.nla_tracks for st in tr.strips}
    made = []
    for act in actions:
        if act in on_nla:
            continue
        tr = ad.nla_tracks.new()
        tr.name = act.name
        st = tr.strips.new(act.name, int(act.frame_range[0]), act)
        slots = getattr(act, "slots", ())
        if hasattr(st, "action_slot") and st.action_slot is None and len(slots):
            st.action_slot = slots[0]
        made.append(tr)
    rig["rf_export_action"] = ad.action.name if ad.action else ""
    slot = getattr(ad, "action_slot", None)
    rig["rf_export_slot"] = slot.identifier if slot else ""
    ad.action = None  # the active action would play on top of every strip
    return made


def _remove_tracks(rig, tracks):
    ad = rig.animation_data
    for tr in tracks:
        ad.nla_tracks.remove(tr)
    prev = rig.get("rf_export_action")
    if prev and prev in bpy.data.actions:
        ad.action = bpy.data.actions[prev]
        if hasattr(ad, "action_slot"):
            slots = getattr(ad.action, "slots", ())
            slot = next((sl for sl in slots if sl.identifier == rig.get("rf_export_slot")), None)
            if slot is not None:
                ad.action_slot = slot
            elif ad.action_slot is None and len(slots):
                ad.action_slot = slots[0]
    for k in ("rf_export_action", "rf_export_slot"):
        if k in rig:
            del rig[k]


TIPS = {
    "UNITY": ["Unity: Rig > Animation Type: Humanoid", "Model > tick Bake Axis Conversion"],
    # Twist and shoulder helpers are folded into the bones they follow for Unity and Godot (their
    # retargeting leaves extra bones still, FOLDS) and kept for Unreal, which plays them as keyed.
    "UNREAL": ["Unreal: import as Skeletal Mesh", "UE5: retarget mannequin clips via IK Retargeter"],
    "GODOT": ["Godot: Advanced Import > Skeleton3D", "Bone Map: SkeletonProfileHumanoid"],
}

GENERIC_TIPS = {
    "UNITY": ["Unity: Rig > Animation Type: Generic", "Root node: root (custom skeleton preserved)"],
    "UNREAL": ["Unreal: import as Skeletal Mesh (new Skeleton)", "Custom bones and animations baked"],
    "GODOT": ["Godot: import as Skeleton3D (Generic)", "No BoneMap needed (custom skeleton preserved)"],
}
