"""Export a rigged character the way each engine wants it, with no settings to learn.

Only the deform skeleton goes out, named after the engine's humanoid profile, with every action
baked (controls and IK are Blender-only). Names are swapped in for the export and back after, so
the Blender file never changes.

- Unity: FBX, FBX Units Scale, no leaf bones. In Unity set Rig > Animation Type to Humanoid; the
  avatar maps itself because bones carry Unity's own humanoid names.
- Unreal: FBX, FBX Units Scale, the armature named "Armature" (Unreal drops that node, so the
  real `root` bone is the skeleton root, ready for root motion), UE mannequin bone names.
- Godot: GLB with Godot's SkeletonProfileHumanoid names, so the BoneMap fills itself in.
"""

from __future__ import annotations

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


class _Renamed:
    """Swap deform bones (and for Unreal the armature) to engine names, and back on exit."""

    def __init__(self, rig, engine):
        self.rig, self.engine = rig, engine
        self.bones = []
        self.obj = None
        self.moved = []  # other datablocks renamed out of the way, put back on exit

    def __enter__(self):
        rig = self.rig
        plan = []
        for b in rig.data.bones:
            role = b.get(ROLE)
            if b.use_deform and role:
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


def export(context, rig, engine, filepath, animations=True):
    """Write the character for `engine` to `filepath`. Returns a short report."""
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
    tracks = _clip_tracks(rig, actions)
    # If this rig has cloth/hair simulation modules and animations, step through once so the
    # Blender Cloth cache is populated before FBX/GLB bakes deform bone transforms.
    if actions and any(o.get("rf_owner") == rig.name and o.name.startswith("RF_SIM_") for o in bpy.data.objects):
        f0 = min(int(a.frame_range[0]) for a in actions)
        f1 = max(int(a.frame_range[1]) for a in actions)
        for f in range(f0, f1 + 1):
            context.scene.frame_set(f)
    folded = None
    # Build animates faces appearing, which no engine plays (at the first frame it shows none):
    # the file gets the whole mesh.
    built = [(m, m.show_viewport, m.show_render) for o in meshes for m in o.modifiers if m.type == "BUILD"]
    for m, _, _ in built:
        m.show_viewport = m.show_render = False
    try:
        if engine in ("UNITY", "GODOT"):
            folded = _fold_twist(rig, meshes)
        with _Renamed(rig, engine):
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
    lines += TIPS[engine]
    return lines


def _gltf_in_metres(context, objects, write):
    """glTF is in metres, and Blender's exporter ignores the scene's unit scale: a character modelled
    in centimetres reached Godot 100 times too big (FBX converts it). The exported objects' tops are
    scaled by it while `write` runs, then put back."""
    from mathutils import Matrix
    k = context.scene.unit_settings.scale_length
    tops = [o for o in objects if o.parent not in objects] if abs(k - 1.0) > 1e-9 else []
    saved = {o: o.matrix_world.copy() for o in tops}
    try:
        for o in tops:
            o.matrix_world = Matrix.Scale(k, 4) @ o.matrix_world
        context.view_layer.update()
        write()
    finally:
        for o, mw in saved.items():
            o.matrix_world = mw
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


def _paths(act):
    try:
        return [fc.data_path for layer in act.layers for strip in layer.strips
                for bag in strip.channelbags for fc in bag.fcurves]
    except AttributeError:  # Blender before slotted actions
        return [fc.data_path for fc in getattr(act, "fcurves", [])]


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
        if hasattr(st, "action_slot") and st.action_slot is None and len(act.slots):
            st.action_slot = act.slots[0]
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
            slot = next((sl for sl in ad.action.slots if sl.identifier == rig.get("rf_export_slot")), None)
            if slot is not None:
                ad.action_slot = slot
            elif ad.action_slot is None and len(ad.action.slots):
                ad.action_slot = ad.action.slots[0]
    for k in ("rf_export_action", "rf_export_slot"):
        if k in rig:
            del rig[k]


TIPS = {
    "UNITY": ["Unity: Rig > Animation Type: Humanoid", "Model > tick Bake Axis Conversion"],
    # Twist and shoulder helpers are folded into the bones they follow for Unity and Godot (their
    # retargeting leaves extra bones still, FOLDS) and kept for Unreal, which plays them as keyed.
    "UNREAL": ["Unreal: import as Skeletal Mesh", "UE mannequin clips retarget by name"],
    "GODOT": ["Godot: Advanced Import > Skeleton3D", "Bone Map: SkeletonProfileHumanoid"],
}
