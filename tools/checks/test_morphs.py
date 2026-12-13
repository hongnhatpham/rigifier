"""Round-trip a facial morph on a character with a subdivision preview."""

from pathlib import Path
import tempfile
import unittest

import bpy

from rigifier import export, motion, pipeline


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
        with tempfile.TemporaryDirectory() as folder:
            for engine, ext in export.EXT.items():
                with self.subTest(engine=engine):
                    path = str(Path(folder) / (engine + ext))
                    motion.hold(context, rig, "reach")
                    export.export(context, rig, engine, path, animations=False)
                    self.assertFalse(motion.is_playing(rig))
                    self.assertTrue(sub.show_render and sub.show_viewport)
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
