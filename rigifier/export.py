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

from contextlib import contextmanager, ExitStack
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
    if rig.animation_data and rig.animation_data.use_tweak_mode:
        raise RuntimeError("Exit NLA Tweak Mode before exporting")
    motion.stop(context, rig)
    actions = rig_actions(rig) if animations else []
    morphs = any(ob.data.shape_keys for ob in meshes)
    fold = prof == "HUMANOID" and engine in ("UNITY", "GODOT")
    with _selection(context, rig, meshes), _clip_tracks(rig, actions), ExitStack() as stack:
        geometry = _export_meshes(context, rig, meshes, fold, morphs, engine)
        # FBX switches tracks on export copies. glTF must sample cross-mesh drivers on their original IDs.
        if engine != "GODOT":
            skipped = stack.enter_context(geometry)
        stack.enter_context(_warm_sim_caches(context, rig, actions, _sim_proxies(rig)))
        clips, clip_names = stack.enter_context(_takes(rig, meshes, animations, engine))
        if engine == "GODOT":
            skipped = stack.enter_context(geometry)
        with _Renamed(rig, engine, profile=prof):
            if engine in ("UNITY", "UNREAL"):
                bpy.ops.export_scene.fbx(
                    filepath=filepath,
                    use_selection=True,
                    object_types={"ARMATURE", "MESH"},
                    apply_unit_scale=True,
                    apply_scale_options="FBX_SCALE_UNITS",
                    axis_forward="-Z",
                    axis_up="Y",
                    use_mesh_modifiers=not morphs,
                    mesh_smooth_type="FACE",
                    use_armature_deform_only=True,
                    add_leaf_bones=False,
                    primary_bone_axis="Y",
                    secondary_bone_axis="X",
                    armature_nodetype="NULL",
                    bake_anim=bool(clips),
                    bake_anim_use_all_bones=True,
                    bake_anim_use_nla_strips=True,
                    bake_anim_use_all_actions=False,
                    bake_anim_force_startend_keying=True,
                    bake_anim_simplify_factor=0.0,
                    path_mode="COPY",
                    embed_textures=True,
                )
            else:
                gltf_kw = dict(
                    filepath=filepath,
                    export_format="GLB",
                    use_selection=True,
                    export_apply=not morphs,
                    export_yup=True,
                    export_skins=True,
                    export_def_bones=True,
                    export_influence_nb=int(rig.get("rf_max_weights", 4)),
                    export_animations=bool(clips),
                    export_animation_mode="NLA_TRACKS",
                    export_force_sampling=True,
                    export_rest_position_armature=True,
                )
                if abs(float(context.scene.unit_settings.scale_length) - 1.0) > 1e-9:
                    props = bpy.ops.export_scene.gltf.get_rna_type().properties
                    if "export_draco_mesh_compression_enable" in props:
                        gltf_kw["export_draco_mesh_compression_enable"] = False
                clips = _gltf_in_metres(context, filepath, lambda: bpy.ops.export_scene.gltf(**gltf_kw), clip_names)
    n_bones = sum(1 for b in rig.data.bones if b.use_deform)
    lines = [f"Exported to {filepath}", f"{os.path.basename(filepath)}: {n_bones} bones, {clips} clip(s)"]
    if skipped:
        lines.append(f"Shape keys kept. Skipped modifiers on {len(skipped)} mesh(es).")
    lines += GENERIC_TIPS[engine] if prof == "GENERIC" else TIPS[engine]
    return lines


def _scale_glb_in_place(filepath, k, clip_names=None):
    """Bake uniform unit scale `k` directly into a written GLB's mesh vertex positions, morph target
    positions (including sparse accessors), node translations, skin inverseBindMatrices translations,
    and animation translation keyframe buffers using vectorized NumPy views — leaving every node's
    scale at [1, 1, 1] so game engines run physics and root motion directly in metres."""
    import json
    import struct

    with open(filepath, "rb") as f:
        header = f.read(20)
        if len(header) != 20 or header[:4] != b"glTF":
            raise RuntimeError("Blender did not produce a GLB file")
        magic, version, _, length, _ = struct.unpack("<4sIII4s", header)
        gltf = json.loads(f.read(length))
        clips = gltf.get("animations", [])
        scale = abs(k - 1.) > 1e-9
        if not scale and not clip_names:
            return len(clips)
        binary = bytearray(f.read())
    kept = []
    for clip in clips:
        if clip_names and clip.get("name") in clip_names:
            name = clip_names[clip["name"]]
            if name is None:
                continue
            clip["name"] = name
        kept.append(clip)
    if kept:
        gltf["animations"] = kept
    else:
        gltf.pop("animations", None)
    if scale:
        _scale_buffers(gltf, memoryview(binary)[8:], k)
    data = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    data += b" " * (-len(data) % 4)
    with open(filepath, "wb") as f:
        f.write(struct.pack("<4sIII4s", magic, version, 20 + len(data) + len(binary), len(data), b"JSON"))
        f.write(data)
        f.write(binary)
    return len(kept)


def _scale_buffers(gltf, bin_buf, k):
    import numpy as np
    from numpy.lib.stride_tricks import as_strided

    exts_req = set(gltf.get("extensionsRequired", [])) | set(gltf.get("extensionsUsed", []))
    unsupported = exts_req & {"KHR_draco_mesh_compression", "KHR_mesh_quantization", "EXT_meshopt_compression"}
    if unsupported:
        raise RuntimeError(f"Cannot bake unit scale into compressed/quantized GLB ({', '.join(sorted(unsupported))})")
    accessors = gltf.get("accessors", [])
    bviews = gltf.get("bufferViews", [])
    raw_u8 = np.frombuffer(bin_buf, dtype=np.uint8)

    def _scale_buffer_slice(bv_idx, byte_off, count, kind):
        if bv_idx is None or count <= 0:
            return
        bv = bviews[bv_idx]
        base = bv.get("byteOffset", 0) + byte_off
        if kind == "VEC3":
            stride = bv.get("byteStride", 12)
            elem = raw_u8[base : base + (count - 1) * stride + 12]
            arr = as_strided(elem.view(np.float32), shape=(count, 3), strides=(stride, 4))
            arr *= k
        elif kind == "MAT4_TRANS":
            stride = bv.get("byteStride", 64)
            elem = raw_u8[base + 48 : base + (count - 1) * stride + 60]
            arr = as_strided(elem.view(np.float32), shape=(count, 3), strides=(stride, 4))
            arr *= k

    def _scale_accessor(acc_idx, kind):
        if acc_idx is None or not bin_buf:
            return
        acc = accessors[acc_idx]
        if acc.get("componentType") != 5126:  # FLOAT32
            raise RuntimeError(f"Cannot bake unit scale into non-float32 GLB accessor {acc_idx} (type {acc.get('componentType')})")
        count = int(acc["count"])
        if "bufferView" in acc:
            _scale_buffer_slice(acc["bufferView"], acc.get("byteOffset", 0), count, kind)
        sparse = acc.get("sparse")
        if sparse:
            sv = sparse.get("values", {})
            _scale_buffer_slice(sv.get("bufferView"), sv.get("byteOffset", 0), int(sparse.get("count", 0)), kind)
        if kind == "VEC3":
            if "min" in acc:
                acc["min"] = [float(v) * k for v in acc["min"]]
            if "max" in acc:
                acc["max"] = [float(v) * k for v in acc["max"]]

    scaled_vec3 = set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            p_acc = prim.get("attributes", {}).get("POSITION")
            if p_acc is not None and p_acc not in scaled_vec3:
                _scale_accessor(p_acc, "VEC3")
                scaled_vec3.add(p_acc)
            for tgt in prim.get("targets", []):
                tp_acc = tgt.get("POSITION")
                if tp_acc is not None and tp_acc not in scaled_vec3:
                    _scale_accessor(tp_acc, "VEC3")
                    scaled_vec3.add(tp_acc)

    for node in gltf.get("nodes", []):
        if "translation" in node:
            node["translation"] = [float(v) * k for v in node["translation"]]
        if "matrix" in node and len(node["matrix"]) == 16:
            m = list(node["matrix"])
            m[12], m[13], m[14] = float(m[12]) * k, float(m[13]) * k, float(m[14]) * k
            node["matrix"] = m

    scaled_ibm = set()
    for skin_d in gltf.get("skins", []):
        ibm = skin_d.get("inverseBindMatrices")
        if ibm is not None and ibm not in scaled_ibm:
            _scale_accessor(ibm, "MAT4_TRANS")
            scaled_ibm.add(ibm)

    for anim in gltf.get("animations", []):
        samplers = anim.get("samplers", [])
        for ch in anim.get("channels", []):
            if ch.get("target", {}).get("path") == "translation":
                out_acc = samplers[ch["sampler"]].get("output")
                if out_acc is not None and out_acc not in scaled_vec3:
                    _scale_accessor(out_acc, "VEC3")
                    scaled_vec3.add(out_acc)


def _gltf_in_metres(context, filepath, write, clip_names):
    """glTF is in metres, and Blender's exporter ignores the scene's unit scale: a character modelled
    in centimetres reached Godot 100 times too big (FBX converts it). Export at native scale so all
    live Blender constraints/hooks/Spline-IK evaluate identically, then bake `scale_length` cleanly
    into the GLB geometry, bone rest translations, inverseBindMatrices and translation keyframes."""
    k = float(context.scene.unit_settings.scale_length)
    write()
    return _scale_glb_in_place(filepath, k, clip_names)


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


@contextmanager
def _selection(context, rig, meshes):
    scene = context.scene
    layer = context.view_layer
    objects = [rig, *meshes]
    if any(o.name not in layer.objects or o.hide_viewport for o in objects):
        raise RuntimeError("Show the rig and its mesh collections in this view layer before exporting")
    mode = context.mode
    if mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    frame, subframe = scene.frame_current, scene.frame_subframe
    pose = motion.capture_pose(rig)
    shapes = [(block, block.value) for ob in meshes if ob.data.shape_keys
              for block in ob.data.shape_keys.key_blocks]
    hidden = [o for o in objects if o.hide_get()]
    selected = list(context.selected_objects)
    active = layer.objects.active
    try:
        for o in selected:
            o.select_set(False)
        for o in objects:
            o.hide_set(False)
            o.select_set(True)
        missed = [o.name for o in objects if not o.select_get()]
        if missed:
            raise RuntimeError(f"Show and enable selection on {', '.join(missed)} before exporting")
        layer.objects.active = rig
        yield
    finally:
        scene.frame_set(frame, subframe=subframe)
        motion.restore_pose(rig, pose)
        for block, value in shapes:
            if block.value != value:
                block.value = value
        for o in objects:
            o.select_set(False)
        for o in hidden:
            o.hide_set(True)
        for o in selected:
            o.select_set(True)
        layer.objects.active = active
        if mode == "POSE":
            bpy.ops.object.mode_set(mode="POSE")


def _baked_mesh(ob, dg):
    """Evaluate a structural modifier on the basis and every isolated shape."""
    import bmesh
    import numpy as np

    def evaluated():
        dg.update()
        return ob.evaluated_get(dg)

    keys = ob.data.shape_keys
    if not keys:
        return bpy.data.meshes.new_from_object(evaluated(), preserve_all_data_layers=True, depsgraph=dg)
    active, solo = ob.active_shape_key_index, ob.show_only_shape_key
    mesh = ob.data.copy()
    complete = False
    try:
        ob.show_only_shape_key = True
        ob.active_shape_key_index = 0
        # Keep the copy's shape-key datablock with its animation slots, NLA strips and drivers.
        bm = bmesh.new()
        try:
            bm.from_mesh(evaluated().data)
            bm.to_mesh(mesh)
        finally:
            bm.free()
        coords = np.empty(3 * len(mesh.vertices), np.float32)
        indices = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", indices)
        check = np.empty_like(indices)
        for i, block in enumerate(mesh.shape_keys.key_blocks):
            ob.active_shape_key_index = i
            posed = evaluated().data
            if len(posed.loops) == len(indices):
                posed.loops.foreach_get("vertex_index", check)
            if (len(posed.vertices) != len(mesh.vertices) or len(posed.loops) != len(indices)
                    or not np.array_equal(indices, check)):
                raise RuntimeError(f"Mirror changes the seam on {ob.name} in {block.name}. "
                                   "Keep the same vertices on the mirror plane in every shape")
            posed.vertices.foreach_get("co", coords)
            block.data.foreach_set("co", coords)
        complete = True
        return mesh
    finally:
        if not complete:
            bpy.data.meshes.remove(mesh)
        ob.active_shape_key_index, ob.show_only_shape_key = active, solo


@contextmanager
def _export_meshes(context, rig, meshes, fold, morphs, engine):
    """Keep keyed bases intact. Both exporters have one global 'apply modifiers' switch."""
    copies, disabled, skipped = [], [], set()
    helpers = []
    try:
        bake = []
        for ob in meshes:
            extra = []
            if morphs:
                for mod in ob.modifiers:
                    if not mod.show_viewport or mod.type in {"ARMATURE", "BUILD"}:
                        continue
                    # glTF morphs use the base surface. Keep modelling operations such as Mirror
                    # on other meshes without freezing procedural or preview detail into the clip.
                    if ((ob.data.shape_keys and mod.type != "MIRROR")
                            or (engine == "GODOT" and mod.type in {"SUBSURF", "MULTIRES", "NODES"})):
                        skipped.add(ob.name)
                        disabled.append((mod, mod.show_viewport, mod.show_render))
                        mod.show_viewport = mod.show_render = False
                    else:
                        extra.append(mod)
            if extra:
                bake.append(ob)
            for mod in ob.modifiers:
                if mod.type == "BUILD" or (ob in bake and mod.type == "ARMATURE"):
                    disabled.append((mod, mod.show_viewport, mod.show_render))
                    mod.show_viewport = mod.show_render = False
        if bake:
            dg = context.evaluated_depsgraph_get()
            for ob in bake:
                data = _baked_mesh(ob, dg)
                copies.append((ob, ob.data, data, ob.vertex_groups.active_index))
            for mod, vp, rd in disabled:
                if mod.type == "ARMATURE":
                    mod.show_viewport, mod.show_render = vp, rd
        if fold:
            for side in ("L", "R"):
                for kind, targets in FOLDS:
                    bone = rig.data.bones.get(f"{kind}.{side}")
                    into = [(f"{n}.{side}", k) for n, k in targets if f"{n}.{side}" in rig.data.bones]
                    if bone and bone.use_deform and into:
                        helpers.append((bone, into))
                        bone.use_deform = False
            for ob in meshes:
                if ob not in bake and any(b.name in ob.vertex_groups for b, _ in helpers):
                    copies.append((ob, ob.data, ob.data.copy(), ob.vertex_groups.active_index))
        for ob, _, data, _ in copies:
            ob.data = data
            for bone, into in helpers:
                weights = _group(ob, bone.name)
                if not weights:
                    continue
                total = sum(k for _, k in into)
                for name, k in into:
                    vg = ob.vertex_groups.get(name) or ob.vertex_groups.new(name=name)
                    for i, w in weights.items():
                        vg.add([i], w * k / total, "ADD")
                ob.vertex_groups.remove(ob.vertex_groups[bone.name])
        yield skipped
    finally:
        for bone, _ in helpers:
            bone.use_deform = True
        for ob, original, data, active in copies:
            ob.data = original
            ob.vertex_groups.active_index = active
            bpy.data.meshes.remove(data)
        for mod, vp, rd in disabled:
            mod.show_viewport, mod.show_render = vp, rd


def _action_fcurves(act, slot_handle=None):
    try:
        return [fc for layer in act.layers for strip in layer.strips
                for bag in strip.channelbags if slot_handle is None or bag.slot_handle == slot_handle
                for fc in bag.fcurves]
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
    tracked = {s.action for tr in rig.animation_data.nla_tracks for s in tr.strips} if rig.animation_data else set()
    others = set()
    for ob in bpy.data.objects:
        if ob.type == "ARMATURE" and ob != rig:
            others |= _used_by(ob)
    names = {b.name for b in rig.data.bones}
    slotted = any(hasattr(a, "slots") for a in bpy.data.actions)
    for act in bpy.data.actions:
        if act in mine or act in tracked or act in others or motion.is_test_action(act):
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
    return sorted((a for a in mine if not motion.is_test_action(a)), key=lambda a: a.name)


def _playing(tr):
    return not tr.mute and any(not s.mute and s.action for s in tr.strips)


@contextmanager
def _takes(rig, meshes, animations, engine):
    """Pair expressions and body movement by track name, including active actions."""
    if not animations:
        yield 0, {}
        return
    with ExitStack() as stack:
        body_takes = _takes_by_name(rig.animation_data.nla_tracks, layered=engine == "GODOT")
        facial_take = next(iter(body_takes), "Face") if len(body_takes) <= 1 else None
        keys = {ob.data.shape_keys for ob in meshes if ob.data.shape_keys}
        for key in keys:
            if not _used_by(key):
                continue
            ad = key.animation_data
            if ad.use_tweak_mode:
                raise RuntimeError("Exit NLA Tweak Mode before exporting")
            stack.enter_context(_clip_tracks(key, [ad.action] if ad.action else [], track=facial_take))
        faces = [tr for key in keys if key.animation_data for tr in key.animation_data.nla_tracks if _playing(tr)]
        body = [tr for group in body_takes.values() for tr in group]
        names = body_takes.keys() | {tr.name for tr in faces}
        clip_names = {}
        if engine == "GODOT":
            # glTF writes matrix_world back after sampling a mesh track, decomposing its local transform.
            for ob in meshes:
                if ob.data.shape_keys or ob.animation_data:
                    for prop in motion.CHANNELS:
                        stack.callback(setattr, ob, prop, tuple(getattr(ob, prop)))
            # Blender samples muted tracks and refuses to merge default NLA names across objects.
            aliases = {}
            for ob in [rig, *keys, *meshes]:
                ad = ob.animation_data
                if not ad:
                    continue
                if ad.use_tweak_mode:
                    raise RuntimeError("Exit NLA Tweak Mode before exporting")
                # glTF detaches the object's active slot during sampling, including on a mesh.
                if ad.action:
                    stack.callback(setattr, ad, "action_slot", ad.action_slot)
                    stack.callback(setattr, ad, "action", ad.action)
                stack.callback(setattr, ad, "use_nla", ad.use_nla)
                for tr in ad.nla_tracks:
                    if tr.is_solo:
                        stack.callback(setattr, tr, "is_solo", True)
                    stack.callback(setattr, tr, "mute", tr.mute)
                    if not tr.strips:
                        continue
                    if not _playing(tr):
                        stack.callback(setattr, tr, "name", tr.name)
                        tr.name = f"__rf_muted_{tr.as_pointer()}"
                        clip_names[tr.name] = None
                        for st in tr.strips:
                            stack.callback(setattr, st, "mute", st.mute)
                            st.mute = True
                    elif tr.name.startswith(("NlaTrack", "[Action Stash]")):
                        original = tr.name
                        stack.callback(setattr, tr, "name", original)
                        tr.name = aliases.setdefault(original, f"__rf_take_{tr.as_pointer()}")
                        clip_names[tr.name] = original
            if names:
                _gltf_correctives(stack, rig, meshes, keys)
        elif faces:
            stack.enter_context(_fbx_takes(rig, body + faces))
        else:
            names = [s for tr in body for s in tr.strips if s.action and not s.mute]
        yield len(names), clip_names


def _takes_by_name(tracks, *, layered=False):
    """glTF bakes non-replace strips with the preceding track on the same object."""
    groups, current = {}, {}
    for tr in tracks:
        if not tr.strips:
            continue
        if not layered or tr.id_data not in current or all(s.blend_type == "REPLACE" for s in tr.strips):
            current[tr.id_data] = tr.name if _playing(tr) else None
        if current[tr.id_data]:
            groups.setdefault(current[tr.id_data], []).append(tr)
    return groups


def _span(tracks, *, fbx=False):
    # glTF includes muted strips in the range, even though their channels do not play.
    strips = [s for tr in tracks for s in tr.strips if not fbx or (s.action and not s.mute)]
    return min(s.frame_start for s in strips), max(s.frame_end for s in strips)


def _gltf_correctives(stack, rig, meshes, sources):
    """Blender 5.2 samples drivers only on direct rig children, only over the body clip."""
    import numpy as np

    copies = {}
    for ob in meshes:
        keys = ob.data.shape_keys
        if keys and keys.animation_data and keys.animation_data.drivers:
            data = ob.data.copy()
            stack.callback(bpy.data.meshes.remove, data)
            data.shape_keys.animation_data_clear()
            copies[ob] = data
    if not copies:
        return

    scene = bpy.context.scene
    tracks = [tr for ob in [rig, *sources] if ob.animation_data for tr in ob.animation_data.nla_tracks]
    animated = []
    for keys in sources:
        paths = {fc.data_path for tr in tracks if tr.id_data == keys and not tr.mute
                 for st in tr.strips if st.action and not st.mute
                 for fc in _action_fcurves(st.action, st.action_slot_handle) if not fc.mute}
        animated.extend(k for k in keys.key_blocks if k.path_from_id("value") in paths)
    with ExitStack() as restore:
        restore.callback(scene.frame_set, scene.frame_current, subframe=scene.frame_subframe)
        for tr in tracks:
            restore.callback(setattr, tr, "mute", tr.mute)
        for name, take in _takes_by_name(tracks, layered=True).items():
            for tr in tracks:
                tr.mute = tr not in take
            motion._clear_pose(rig)
            for block in animated:
                block.value = 0.
            start, end = _span(take)
            frames = range(int(start), int(end) + 1)
            samples = {ob: np.empty((len(frames), len(data.shape_keys.key_blocks)), np.float32)
                       for ob, data in copies.items()}
            _sample_take(scene, take, frames, samples)
            points = np.empty((len(frames), 2), np.float32)
            points[:, 0] = frames
            for ob, values in samples.items():
                keys = copies[ob].shape_keys
                act = bpy.data.actions.new("RF_Correctives")
                stack.callback(bpy.data.actions.remove, act)
                slot = act.slots.new("KEY", keys.name)
                bag = act.layers.new("Take").strips.new(type="KEYFRAME").channelbags.new(slot)
                for block, weights in zip(list(keys.key_blocks)[1:], values.T[1:]):
                    curve = bag.fcurves.new(block.path_from_id("value"))
                    curve.keyframe_points.add(len(frames))
                    points[:, 1] = weights
                    curve.keyframe_points.foreach_set("co", points.ravel())
                    curve.update()
                tr = keys.animation_data_create().nla_tracks.new()
                tr.name = name
                tr.strips.new(name, frames.start, act).action_slot = slot
    for ob, data in copies.items():
        stack.callback(setattr, ob, "data", ob.data)
        ob.data = data


def _sample_take(scene, take, frames, samples):
    """glTF holds each owner's boundary pose while a longer track continues."""
    with ExitStack() as restore:
        spans = {}
        for owner in {tr.id_data for tr in take}:
            start, end = map(int, _span([tr for tr in take if tr.id_data == owner]))
            ad = owner.animation_data
            restore.callback(setattr, ad, "use_nla", ad.use_nla)
            if start > frames.start:
                scene.frame_set(start)
                ad.use_nla = False
            spans[ad] = range(start, end + 1)
        for i, frame in enumerate(frames):
            for ad, span in spans.items():
                if ad.use_nla != (frame in span):
                    ad.use_nla = frame in span
            scene.frame_set(frame)
            for ob, values in samples.items():
                ob.data.shape_keys.key_blocks.foreach_get("value", values[i])


@contextmanager
def _fbx_takes(rig, tracks):
    """FBX isolates object strips only. Select the matching shape tracks for each take."""
    takes = _takes_by_name(tracks)
    with ExitStack() as stack:
        nla = rig.animation_data.nla_tracks
        take = bpy.data.actions.new("RF_Export")
        stack.callback(bpy.data.actions.remove, take)
        take.slots.new("OBJECT", rig.name)
        for tr in tracks:
            stack.callback(setattr, tr, "mute", tr.mute)
            tr.mute = True
        # FBX takes the clip name from the strip. Blender makes strip names unique across tracks.
        for tr in nla:
            for st in tr.strips:
                if st.name in takes:
                    stack.callback(setattr, st, "name", st.name)
                    st.name = f"__rf_source_{st.as_pointer()}"
        markers = {}
        for name, group in takes.items():
            start, end = _span(group, fbx=True)
            tr = nla.new()
            stack.callback(nla.remove, tr)
            marker = tr.strips.new(name, int(start), take)
            marker.frame_end = end
            markers[name] = marker

        exporting = bpy.context.scene

        def select_take(scene):
            if scene != exporting:
                return
            current = next((n for n, marker in markers.items() if not marker.mute), None)
            for tr in tracks:
                mute = tr.name != current
                if tr.mute != mute:
                    tr.mute = mute

        handlers = bpy.app.handlers.frame_change_pre
        handlers.append(select_take)
        stack.callback(handlers.remove, select_take)
        yield


@contextmanager
def _clip_tracks(rig, actions, *, track=None):
    """Bake each clip with its own slot. Never play the active action over the NLA."""
    ad = rig.animation_data or rig.animation_data_create()
    original, slot = ad.action, ad.action_slot
    enabled = ad.use_nla
    solo = next((tr for tr in ad.nla_tracks if tr.is_solo), None)
    on_nla = {(st.action, st.action_slot) for tr in ad.nla_tracks if not tr.mute
              for st in tr.strips if st.action and not st.mute}
    made = []
    try:
        if actions or on_nla:
            ad.use_nla = True
            if solo:
                solo.is_solo = False
        for act in actions:
            chosen = slot if act == original else next((s for s in act.slots if s.identifier == "OB" + rig.name), None)
            if any(a == act and (chosen is None or chosen == s) for a, s in on_nla):
                continue
            tr = ad.nla_tracks.new()
            made.append(tr)
            tr.name = track or act.name
            st = tr.strips.new(act.name, int(act.frame_range[0]), act)
            if chosen is not None:
                st.action_slot = chosen
            elif st.action_slot is None:
                st.action_slot = next((s for s in act.slots if s.target_id_type == "OBJECT"), None)
        ad.action = None
        yield
    finally:
        for tr in made:
            ad.nla_tracks.remove(tr)
        ad.action = original
        if original:
            ad.action_slot = slot
        ad.use_nla = enabled
        if solo:
            solo.is_solo = True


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
