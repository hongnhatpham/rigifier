"""Round-trip a facial morph on a character with a subdivision preview."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bpy

from rigifier import export, motion, pipeline, skin
from rigifier.skeleton import engine_name


def half_mesh(rig, name, morph):
    data = bpy.data.meshes.new(name)
    data.from_pydata([(0, 0, 1), (.25, 0, 1), (.25, 0, 1.1), (0, 0, 1.1)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    ob.vertex_groups.new(name="pelvis").add([0, 1, 2, 3], 1.0, "REPLACE")
    ob.modifiers.new("Mirror", "MIRROR")
    skin._hook(ob, rig)
    if morph:
        ob.shape_key_add(name="Basis")
        key = ob.shape_key_add(name="Lift", from_mix=False)
        key.data[2].co.z += .03
        key.value = .4
    return ob


def tracks(owner):
    ad = owner.animation_data
    return (ad.action, ad.action_slot, ad.use_nla,
            [(tr.name, tr.mute, tr.is_solo, [(s.name, s.action, s.action_slot, s.mute, s.scale, s.use_reverse)
                                           for s in tr.strips]) for tr in ad.nla_tracks])


def push_track(ad, name):
    track = ad.nla_tracks.new()
    track.name = name
    strip = track.strips.new(name, int(ad.action.frame_range[0]), ad.action)
    strip.action_slot = ad.action_slot
    ad.action = None
    return track, strip


def follow_root(rig, block):
    driver = block.driver_add("value").driver
    var = driver.variables.new()
    var.type = "TRANSFORMS"
    target = var.targets[0]
    target.id = rig
    target.bone_target = "c_root"
    target.transform_type = "LOC_X"
    target.transform_space = "LOCAL_SPACE"
    driver.expression = f"5*{var.name}"
    return driver


def curves(actions, path, frames):
    return {a.name.split("|")[-1]: tuple(round(fc.evaluate(f), 4) for f in frames)
            for a in actions for fc in export._action_fcurves(a) if fc.data_path == path and fc.array_index == 0}


class TestExport(unittest.TestCase):
    def fresh_scene(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        original = str(folder / "base.blend")
        bpy.ops.wm.save_as_mainfile(filepath=original)
        self.addCleanup(bpy.ops.wm.open_mainfile, filepath=original, load_ui=False)
        return folder, next(o for o in bpy.context.scene.objects if pipeline.is_rig(o))

    def test_nested_corrective(self):
        from io_scene_gltf2.blender.exp.animation import tracks as gltf

        ctx = bpy.context
        folder, rig = self.fresh_scene()
        band = half_mesh(rig, "Band", False)
        band.location.x = .15
        band.rotation_euler.z = .35
        band.scale.y = .8
        pad = half_mesh(rig, "Pad", True)
        pad.parent = band
        pad.matrix_parent_inverse.translation.y = .13
        pad.location.z = .05
        pad.keyframe_insert("location", frame=1)
        lift = pad.data.shape_keys.key_blocks["Lift"]
        follow_root(rig, lift)
        root = rig.pose.bones["c_root"]
        ad = rig.animation_data
        for name, blend in (("NlaTrack", "REPLACE"), ("Extra", "ADD")):
            for frame, x in ((1, 0.), (7, .1), (13, 0.)):
                root.location.x = x
                root.keyframe_insert("location", frame=frame)
            _, strip = push_track(ad, name)
            strip.blend_type = blend
        ctx.scene.frame_set(4)
        state = pad.matrix_parent_inverse.copy(), pad.matrix_basis.copy(), pad.matrix_world.copy()
        expected = state[2] @ lift.data[2].co
        path = str(folder / "nested.glb")
        ids = (bpy.data.objects, bpy.data.actions, bpy.data.meshes, bpy.data.shape_keys)
        before = tuple(map(set, ids))
        clips = tracks(rig), tracks(pad)
        bake = gltf.bake_animation

        def interrupt(*args, **kwargs):
            if kwargs.get("mode") == "KEY":
                raise RuntimeError("Interrupted during morph sampling")
            return bake(*args, **kwargs)

        with patch.object(gltf, "bake_animation", interrupt), self.assertRaisesRegex(RuntimeError, "Interrupted"):
            export.export(ctx, rig, "GODOT", path)
        self.assertEqual(tuple(map(set, ids)), before)
        self.assertEqual((tracks(rig), tracks(pad)), clips)
        self.assertEqual(ctx.scene.frame_current, 4)
        self.assertAlmostEqual(lift.value, .5, places=4)
        report = export.export(ctx, rig, "GODOT", path)
        self.assertIn("1 clip(s)", report[1])
        self.assertEqual(tuple(map(set, ids)), before)
        self.assertEqual((tracks(rig), tracks(pad)), clips)
        self.assertEqual(pad.parent, band)
        self.assertEqual((pad.matrix_parent_inverse, pad.matrix_basis, pad.matrix_world), state)
        self.assertAlmostEqual(lift.value, .5, places=4)
        bpy.ops.import_scene.gltf(filepath=path)
        result = next(o for o in set(bpy.data.objects) - before[0]
                      if o.type == "MESH" and o.name.startswith("Pad"))
        self.assertEqual(result.data.shape_keys.animation_data.action.name, "NlaTrack")
        for frame, value in ((1, 0.), (4, .5), (7, 1.), (13, 0.)):
            ctx.scene.frame_set(frame)
            self.assertAlmostEqual(result.data.shape_keys.key_blocks["Lift"].value, value, places=4)
        ctx.scene.frame_set(7)
        posed = result.evaluated_get(ctx.evaluated_depsgraph_get())
        expected.x += .2
        self.assertLess(min((posed.matrix_world @ v.co - expected).length for v in posed.data.vertices), .0001)

    def test_corrective_clip_boundaries(self):
        ctx = bpy.context
        folder, rig = self.fresh_scene()
        brow = half_mesh(rig, "Brow", True)
        keys = brow.data.shape_keys
        follow_root(rig, keys.key_blocks["Lift"])
        smile = brow.shape_key_add(name="Smile", from_mix=False)
        smile.data[1].co.y += .04
        blend = brow.shape_key_add(name="Blend", from_mix=False)
        blend.data[1].co.z += .04
        driver = follow_root(rig, blend)
        face = driver.variables.new()
        face.targets[0].id_type = "KEY"
        face.targets[0].id = keys
        face.targets[0].data_path = smile.path_from_id("value")
        driver.expression = f"({driver.expression}+{face.name})/2"
        root = rig.pose.bones["c_root"]
        for name, axis, end in (("Walk", 0, .2), ("Wave", 1, .1), ("Bend", 0, .2), ("Lean", 0, .1),
                                ("Mute", 0, .2), ("Extra", 0, .1)):
            for frame, x in ((2, 0.), (7, end)):
                root.location[axis] = x
                root.keyframe_insert("location", index=axis, frame=frame)
                if name == "Walk":
                    smile.value = x * 3
                    smile.keyframe_insert("value", frame=frame + 5)
            for ad in (rig.animation_data, keys.animation_data):
                if ad.action:
                    track, strip = push_track(ad, name)
                    strip.extrapolation = "NOTHING"
                    if name == "Extra":
                        strip.blend_type = "ADD"
                    track.mute = name == "Mute"
                    if name in ("Bend", "Lean"):
                        if name == "Bend":
                            track = ad.nla_tracks.new()
                            track.mute = True
                        tail = track.strips.new("Tail", 9, strip.action)
                        tail.action_slot = strip.action_slot
                        tail.blend_type = "ADD" if name == "Bend" else "REPLACE"
                        tail.mute = name == "Lean"
        fixed = brow.shape_key_add(name="Fixed", from_mix=False)
        fixed.data[2].co.y += .01
        fixed.value = .42
        action = keys.animation_data.nla_tracks[0].strips[0].action
        unused = action.slots.new("KEY", "Other")
        bag = action.layers[0].strips[0].channelbags.new(unused)
        bag.fcurves.new(fixed.path_from_id("value")).keyframe_points.insert(7, .9)
        ctx.scene.frame_set(4)
        path = str(folder / "takes.glb")
        actions = set(bpy.data.actions)
        state = tracks(rig), tracks(keys)
        export.export(ctx, rig, "GODOT", path)
        self.assertEqual((tracks(rig), tracks(keys)), state)
        bpy.ops.import_scene.gltf(filepath=path)
        imported = set(bpy.data.actions) - actions
        root_path = f'pose.bones["{engine_name("root", "GODOT")}"].location'
        body = curves(imported, root_path, (2, 7, 12))
        lift = curves(imported, 'key_blocks["Lift"].value', (2, 7, 12))
        self.assertEqual(set(body), {"Walk", "Wave", "Bend", "Lean"})
        self.assertEqual(curves(imported, 'key_blocks["Fixed"].value', (7,)), {name: (.42,) for name in body})
        self.assertEqual(lift, {name: tuple(5 * x for x in values) for name, values in body.items()})
        self.assertEqual(curves(imported, 'key_blocks["Smile"].value', (12,)),
                         {"Walk": (.6,), "Wave": (0.,), "Bend": (0.,), "Lean": (0.,)})
        self.assertEqual(curves(imported, 'key_blocks["Blend"].value', (7, 12))["Walk"], (.5, .8))

    def test_cross_mesh_driver(self):
        ctx = bpy.context
        folder, rig = self.fresh_scene()
        source = half_mesh(rig, "Brow", True)
        source.parent = half_mesh(rig, "Band", False)
        source.rotation_mode = "XYZ"
        source.rotation_euler = (4., .2, -3.5)
        keys = source.data.shape_keys
        smile = keys.key_blocks["Lift"]
        smile.name = "Smile"
        dest = half_mesh(rig, "Cheek", True)
        dest.parent = source
        driver = dest.data.shape_keys.key_blocks["Lift"].driver_add("value").driver
        var = driver.variables.new()
        target = var.targets[0]
        target.id_type = "KEY"
        target.id = keys
        target.data_path = smile.path_from_id("value")
        driver.expression = var.name
        ad = keys.animation_data_create()
        for name, a, b in (("Walk", .2, .8), ("Talk", .9, .1)):
            for frame, value in ((2, a), (13, b)):
                smile.value = value
                smile.keyframe_insert("value", frame=frame)
            push_track(ad, name)
        ctx.scene.frame_set(4)
        before = tuple(source.rotation_euler), target.id, tracks(keys)
        actions = set(bpy.data.actions)
        path = str(folder / "face.glb")
        export.export(ctx, rig, "GODOT", path)
        self.assertEqual((tuple(source.rotation_euler), target.id, tracks(keys)), before)
        bpy.ops.import_scene.gltf(filepath=path)
        imported = set(bpy.data.actions) - actions
        for shape in ("Smile", "Lift"):
            self.assertEqual(curves(imported, f'key_blocks["{shape}"].value', (2, 13)),
                             {"Walk": (.2, .8), "Talk": (.9, .1)})

    def test_animated_shapes(self):
        context = bpy.context
        with tempfile.TemporaryDirectory() as folder:
            original = str(Path(folder) / "base.blend")
            bpy.ops.wm.save_as_mainfile(filepath=original)
            try:
                for mode in ("strip", "active", "muted", "face_only", "disabled", "plain"):
                    bpy.ops.wm.open_mainfile(filepath=original, load_ui=False)
                    rig = next(o for o in context.scene.objects if pipeline.is_rig(o))
                    brow = half_mesh(rig, "Brow", True)
                    if mode == "plain":
                        brow.modifiers.remove(brow.modifiers["Mirror"])
                    key = brow.data.shape_keys
                    lift = key.key_blocks["Lift"]
                    root = rig.pose.bones["c_root"]
                    for frame, value in ((10, 0.), (20, 1.)):
                        lift.value = value
                        lift.keyframe_insert("value", frame=frame)
                    if mode == "face_only":
                        track = rig.animation_data.nla_tracks.new()
                        dummy = bpy.data.actions.new("Muted")
                        dummy.slots.new("OBJECT", rig.name)
                        track.strips.new("Muted", 1, dummy).mute = True
                    else:
                        for frame, x in ((1, 0.), (10, .1)):
                            root.location.x = x
                            root.keyframe_insert("location", frame=frame)
                    ad = key.animation_data
                    if mode in ("strip", "muted", "disabled", "plain"):
                        track = ad.nla_tracks.new()
                        track.name = rig.animation_data.action.name
                        strip = track.strips.new("Lift", 10, ad.action)
                        strip.action_slot = ad.action_slot
                        if mode != "muted":
                            ad.action = None
                            ad.use_nla = mode not in ("disabled", "plain")
                        else:
                            track.mute = strip.use_reverse = True
                            strip.scale = 2.
                    context.scene.frame_set(15)
                    source = str(Path(folder) / "shapes.blend")
                    bpy.ops.wm.save_as_mainfile(filepath=source)
                    for engine, ext in export.EXT.items():
                        with self.subTest(mode=mode, engine=engine):
                            bpy.ops.wm.open_mainfile(filepath=source, load_ui=False)
                            rig = next(o for o in context.scene.objects if pipeline.is_rig(o))
                            key = bpy.data.objects["Brow"].data.shape_keys
                            lift = key.key_blocks["Lift"]
                            if not key.animation_data.use_nla:
                                lift.value = .71
                            state = tracks(key), tracks(rig), lift.value
                            path = str(Path(folder) / (engine + ext))
                            actions = set(bpy.data.actions)
                            report = export.export(context, rig, engine, path)
                            self.assertIn("1 clip(s)", report[1])
                            self.assertEqual(set(bpy.data.actions), actions)
                            self.assertEqual((tracks(key), tracks(rig), lift.value), state)
                            before = set(bpy.data.objects)
                            if ext == ".glb":
                                bpy.ops.import_scene.gltf(filepath=path)
                            else:
                                bpy.ops.import_scene.fbx(filepath=path)
                            if mode != "face_only":
                                root_path = f'pose.bones["{engine_name("root", engine)}"].location'
                                body = curves(set(bpy.data.actions) - actions, root_path, (1, 10, 20))
                                self.assertEqual(list(body.values()), [(0., .1, .1)])
                            brow = next(o for o in bpy.data.objects if o not in before and
                                        o.type == "MESH" and o.name.startswith("Brow"))
                            for frame, value in ((10, 0.), (15, .5), (20, 1.)):
                                if mode == "face_only" and ext == ".fbx":
                                    frame -= 9
                                context.scene.frame_set(frame)
                                self.assertAlmostEqual(brow.data.shape_keys.key_blocks["Lift"].value, value, places=4)
                            context.scene.frame_set(15)
            finally:
                bpy.ops.wm.open_mainfile(filepath=original, load_ui=False)

    def test_distinct_takes(self):
        ctx = bpy.context
        with tempfile.TemporaryDirectory() as folder:
            original = str(Path(folder) / "base.blend")
            bpy.ops.wm.save_as_mainfile(filepath=original)
            try:
                for body in (True, False):
                    bpy.ops.wm.open_mainfile(filepath=original, load_ui=False)
                    rig = next(o for o in ctx.scene.objects if pipeline.is_rig(o))
                    brow = half_mesh(rig, "Brow", True)
                    keys = brow.data.shape_keys
                    lift = keys.key_blocks["Lift"]
                    root = rig.pose.bones["c_root"]
                    if body:
                        corrective = brow.shape_key_add(name="Follow", from_mix=False)
                        corrective.data[1].co.y += .05
                        follow_root(rig, corrective)
                    for name, first in (("Jump", 0.), ("Duck", 1.)):
                        for frame, value in ((1, first), (12, 1. - first)):
                            lift.value = value
                            lift.keyframe_insert("value", frame=frame)
                            if body:
                                root.location.x = .2 * value
                                root.keyframe_insert("location", frame=frame)
                        if body:
                            lift.value = .25
                            lift.keyframe_insert("value", frame=16)
                        for obj in ([rig, keys] if body else [keys]):
                            push_track(obj.animation_data, name)
                    ctx.scene.frame_set(5)
                    source = str(Path(folder) / "takes.blend")
                    bpy.ops.wm.save_as_mainfile(filepath=source)
                    for engine, ext in export.EXT.items():
                        with self.subTest(body=body, engine=engine):
                            bpy.ops.wm.open_mainfile(filepath=source, load_ui=False)
                            rig = next(o for o in ctx.scene.objects if pipeline.is_rig(o))
                            path = str(Path(folder) / (engine + ext))
                            actions = set(bpy.data.actions)
                            keys = bpy.data.objects["Brow"].data.shape_keys
                            handlers = list(bpy.app.handlers.frame_change_pre)
                            state = tracks(keys), tracks(rig)
                            report = export.export(ctx, rig, engine, path)
                            self.assertEqual(set(bpy.data.actions), actions)
                            self.assertEqual(handlers, bpy.app.handlers.frame_change_pre)
                            self.assertEqual((tracks(keys), tracks(rig)), state)
                            if ext == ".glb":
                                bpy.ops.import_scene.gltf(filepath=path)
                            else:
                                bpy.ops.import_scene.fbx(filepath=path)
                            imported = set(bpy.data.actions) - actions
                            face = curves(imported, 'key_blocks["Lift"].value', (1, 12))
                            self.assertEqual(face, {"Jump": (0., 1.), "Duck": (1., 0.)})
                            if body:
                                self.assertEqual(curves(imported, 'key_blocks["Follow"].value', (1, 12)), face)
                                self.assertEqual(curves(imported, 'key_blocks["Lift"].value', (16,)),
                                                 {"Jump": (.25,), "Duck": (.25,)})
                                root_path = f'pose.bones["{engine_name("root", engine)}"].location'
                                self.assertEqual(curves(imported, root_path, (1, 12)),
                                                 {"Jump": (0., .2), "Duck": (.2, 0.)})
                            self.assertIn("2 clip(s)", report[1])
            finally:
                bpy.ops.wm.open_mainfile(filepath=original, load_ui=False)

    def test_morphs(self):
        context = bpy.context
        _, rig = self.fresh_scene()
        body = max(pipeline.skinned_meshes(rig), key=lambda ob: len(ob.data.vertices))
        if body.data.shape_keys is None:
            body.shape_key_add(name="Basis")
        shape = body.shape_key_add(name="Smile", from_mix=False)
        i = max(range(len(shape.data)), key=lambda j: shape.data[j].co.z)
        shape.data[i].co.x += .02
        sub = body.modifiers.new("Render detail", "SUBSURF")
        sub.levels = 1
        collar = half_mesh(rig, "Collar", True)
        half_mesh(rig, "Tab", False)
        data = collar.data
        group_state = [(g.name, g.lock_weight) for g in body.vertex_groups]
        active = body.vertex_groups.active_index
        with tempfile.TemporaryDirectory() as folder:
            for engine, ext in export.EXT.items():
                with self.subTest(engine=engine):
                    path = str(Path(folder) / (engine + ext))
                    motion.hold(context, rig, "reach")
                    export.export(context, rig, engine, path, animations=False)
                    self.assertFalse(motion.is_playing(rig))
                    self.assertTrue(sub.show_render and sub.show_viewport)
                    self.assertEqual(collar.data, data)
                    self.assertAlmostEqual(data.shape_keys.key_blocks["Lift"].value, .4)
                    self.assertEqual(group_state, [(g.name, g.lock_weight) for g in body.vertex_groups])
                    self.assertEqual(active, body.vertex_groups.active_index)
                    before = set(bpy.data.objects)
                    if ext == ".glb":
                        bpy.ops.import_scene.gltf(filepath=path)
                    else:
                        bpy.ops.import_scene.fbx(filepath=path)
                    shapes = [ob.data.shape_keys for ob in bpy.data.objects if ob not in before
                              and ob.type == "MESH" and ob.data.shape_keys]
                    self.assertTrue(any("Smile" in s.key_blocks for s in shapes))
                    keys = next(s.key_blocks for s in shapes if "Smile" in s.key_blocks)
                    distance = max((a.co-b.co).length for a, b in zip(keys["Smile"].data, keys[0].data))
                    self.assertAlmostEqual(distance, .02, places=4)
                    imported = [ob for ob in bpy.data.objects if ob not in before and ob.type == "MESH"]
                    for name in ("Collar", "Tab"):
                        panel = next(ob for ob in imported if ob.name.startswith(name))
                        x = [v.co.x for v in panel.data.vertices]
                        self.assertAlmostEqual(max(x) - min(x), .5, places=4)
                    keys = next(s.key_blocks for s in shapes if "Lift" in s.key_blocks)
                    moved = [b.co.x for a, b in zip(keys[0].data, keys["Lift"].data)
                             if (a.co - b.co).length > .025]
                    self.assertLess(min(moved), 0)
                    self.assertGreater(max(moved), 0)

            data.shape_keys.key_blocks["Lift"].data[0].co.x += .1
            collar.active_shape_key_index = 1
            collar.show_only_shape_key = True
            body.hide_set(True)
            objects = set(bpy.data.objects)
            meshes = set(bpy.data.meshes)
            selected = set(context.selected_objects)
            with self.assertRaisesRegex(RuntimeError, "Mirror"):
                export.export(context, rig, "UNITY", str(Path(folder) / "bad.fbx"))
            self.assertEqual(collar.data, data)
            self.assertEqual(collar.active_shape_key_index, 1)
            self.assertTrue(collar.show_only_shape_key)
            self.assertEqual(objects, set(bpy.data.objects))
            self.assertEqual(meshes, set(bpy.data.meshes))
            self.assertEqual(selected, set(context.selected_objects))
            self.assertTrue(body.hide_get() and sub.show_viewport)
            self.assertTrue(all(m.show_viewport for m in collar.modifiers))
