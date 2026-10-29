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

    def __enter__(self):
        rig = self.rig
        plan = []
        for b in rig.data.bones:
            role = b.get(ROLE)
            if b.use_deform and role:
                new = engine_name(role, self.engine)
                if new != b.name:
                    plan.append((b, b.name, new))
        # Two passes through unique temporary names, so swaps never collide.
        for i, (b, _, _) in enumerate(plan):
            b.name = f"__rf_tmp_{i}"
        for b, old, new in plan:
            clash = rig.data.bones.get(new)
            if clash is not None:
                raise RuntimeError(f"Bone '{new}' already exists; rename it before exporting.")
            b.name = new
            self.bones.append((b, old))
        if self.engine == "UNREAL":
            self.obj = (rig.name, rig.data.name)
            for idb in (bpy.data.objects.get("Armature"), bpy.data.armatures.get("Armature")):
                if idb is not None and idb not in (rig, rig.data):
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
    for o in context.selected_objects:
        o.select_set(False)
    for o in [rig, *meshes]:
        o.hide_set(False)
        o.select_set(True)
    context.view_layer.objects.active = rig
    actions = _actions(rig)
    shape_keys = any(m.data.shape_keys for m in meshes)
    try:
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
                    bake_anim=animations and bool(actions),
                    bake_anim_use_all_bones=True,
                    bake_anim_use_nla_strips=False,
                    bake_anim_use_all_actions=True,
                    bake_anim_force_startend_keying=True,
                    bake_anim_simplify_factor=0.0,
                    path_mode="COPY",
                    embed_textures=True,
                )
            else:
                bpy.ops.export_scene.gltf(
                    filepath=filepath,
                    export_format="GLB",
                    use_selection=True,
                    export_apply=not shape_keys,
                    export_yup=True,
                    export_skins=True,
                    export_def_bones=True,
                    export_influence_nb=4,
                    export_animations=animations and bool(actions),
                    export_animation_mode="ACTIONS",
                    export_force_sampling=True,
                    export_rest_position_armature=True,
                )
    finally:
        context.scene.frame_set(frame)
    n_bones = sum(1 for b in rig.data.bones if b.use_deform)
    clips = len(actions) if animations else 0
    lines = [f"Exported to {filepath}", f"{os.path.basename(filepath)}: {n_bones} bones, {clips} clip(s)"]
    lines += TIPS[engine]
    return lines


def _actions(rig):
    """Actions that animate this rig's bones (excluding the test motion)."""
    names = {b.name for b in rig.data.bones}
    out = []
    for act in bpy.data.actions:
        if act.name == motion.ACTION:
            continue
        paths = []
        try:
            for layer in act.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        paths += [fc.data_path for fc in bag.fcurves]
        except AttributeError:  # Blender before slotted actions
            paths = [fc.data_path for fc in getattr(act, "fcurves", [])]
        if any(p.startswith('pose.bones["') and p.split('"')[1] in names for p in paths):
            out.append(act)
    return out


TIPS = {
    "UNITY": ["Unity: Rig > Animation Type: Humanoid", "Model > tick Bake Axis Conversion"],
    "UNREAL": ["Unreal: import as Skeletal Mesh", "UE mannequin clips retarget by name"],
    "GODOT": ["Godot: Advanced Import > Skeleton3D", "Bone Map: SkeletonProfileHumanoid"],
}
