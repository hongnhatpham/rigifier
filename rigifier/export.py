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
                gltf_kw = dict(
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
                )
                if abs(float(context.scene.unit_settings.scale_length) - 1.0) > 1e-9:
                    props = bpy.ops.export_scene.gltf.get_rna_type().properties
                    if "export_draco_mesh_compression_enable" in props:
                        gltf_kw["export_draco_mesh_compression_enable"] = False
                _gltf_in_metres(context, filepath, lambda: bpy.ops.export_scene.gltf(**gltf_kw))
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


def _scale_glb_in_place(filepath, k):
    """Bake uniform unit scale `k` directly into a written GLB's mesh vertex positions, morph target
    positions (including sparse accessors), node translations, skin inverseBindMatrices translations,
    and animation translation keyframe buffers using vectorized NumPy views — leaving every node's
    scale at [1, 1, 1] so game engines run physics and root motion directly in metres."""
    import json
    import struct
    import numpy as np
    from numpy.lib.stride_tricks import as_strided

    with open(filepath, "rb") as f:
        data = f.read()
    if len(data) < 20 or data[:4] != b"glTF":
        return
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    pos = 12
    jlen, _ = struct.unpack_from("<I4s", data, pos)
    pos += 8
    gltf = json.loads(data[pos : pos + jlen].decode("utf-8"))
    pos += jlen
    exts_req = set(gltf.get("extensionsRequired", [])) | set(gltf.get("extensionsUsed", []))
    unsupported = exts_req & {"KHR_draco_mesh_compression", "KHR_mesh_quantization", "EXT_meshopt_compression"}
    if unsupported:
        raise RuntimeError(f"Cannot bake unit scale into compressed/quantized GLB ({', '.join(sorted(unsupported))})")
    bin_buf = bytearray()
    has_bin = False
    if pos + 8 <= len(data):
        blen, btype = struct.unpack_from("<I4s", data, pos)
        if btype == b"BIN\x00":
            has_bin = True
            bin_buf = bytearray(data[pos + 8 : pos + 8 + blen])

    accessors = gltf.get("accessors", [])
    bviews = gltf.get("bufferViews", [])
    raw_u8 = np.frombuffer(bin_buf, dtype=np.uint8) if has_bin else None

    def _scale_buffer_slice(bv_idx, byte_off, count, kind):
        if bv_idx is None or raw_u8 is None or count <= 0:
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
        if acc_idx is None or not has_bin:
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

    del raw_u8
    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (-len(jbytes)) % 4
    jbytes += b" " * jpad
    bpad = (-len(bin_buf)) % 4
    if has_bin and bpad:
        bin_buf += b"\x00" * bpad
    new_total = 12 + 8 + len(jbytes) + ((8 + len(bin_buf)) if has_bin else 0)
    with open(filepath, "wb") as f:
        f.write(struct.pack("<4sII", magic, version, new_total))
        f.write(struct.pack("<I4s", len(jbytes), b"JSON"))
        f.write(jbytes)
        if has_bin:
            f.write(struct.pack("<I4s", len(bin_buf), b"BIN\x00"))
            f.write(bin_buf)


def _gltf_in_metres(context, filepath, write):
    """glTF is in metres, and Blender's exporter ignores the scene's unit scale: a character modelled
    in centimetres reached Godot 100 times too big (FBX converts it). Export at native scale so all
    live Blender constraints/hooks/Spline-IK evaluate identically, then bake `scale_length` cleanly
    into the GLB geometry, bone rest translations, inverseBindMatrices and translation keyframes."""
    k = float(context.scene.unit_settings.scale_length)
    write()
    if abs(k - 1.0) > 1e-9 and os.path.exists(filepath):
        _scale_glb_in_place(filepath, k)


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
