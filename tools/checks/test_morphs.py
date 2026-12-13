"""Round-trip a facial morph on a character with a subdivision preview."""

from pathlib import Path
import tempfile
import unittest

import bpy

from rigifier import export, motion, pipeline, skin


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


class TestExport(unittest.TestCase):
    def test_morphs(self):
        context = bpy.context
        rig = next(o for o in context.scene.objects if pipeline.is_rig(o))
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
