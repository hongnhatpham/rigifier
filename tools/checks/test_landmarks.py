"""Compare the two entry points, including a .blend saved during joint placement."""

from pathlib import Path
import tempfile
import unittest

import bpy
from mathutils import Matrix, Vector
import numpy as np

from dev import FIXTURES
from rigifier import pipeline, skin


def open_character():
    bpy.ops.wm.open_mainfile(filepath=str(Path(FIXTURES) / "male_stylized.blend"), load_ui=False)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in bpy.context.view_layer.objects:
        o.select_set(o in meshes)
    bpy.context.view_layer.objects.active = meshes[0]
    return meshes


def snapshot(rig):
    names, _ = skin.deform_columns(rig)
    return ({n: np.array(rig.data.bones[n].matrix_local) for n in names},
            [skin._read(o, names) for o in pipeline.skinned_meshes(rig)])


class TestLandmarks(unittest.TestCase):
    def test_cancel(self):
        meshes = open_character()
        for ob in meshes:
            if ob.parent not in meshes:
                ob.matrix_world = Matrix.Rotation(np.pi, 4, "Z") @ ob.matrix_world
        bpy.context.view_layer.update()
        before = [o.matrix_world.copy() for o in meshes]
        bpy.ops.rigifier.rig(review=True)
        self.assertTrue(any(o.matrix_world != m for o, m in zip(meshes, before)))
        self.assertEqual(bpy.context.mode, "EDIT_ARMATURE")
        self.assertFalse(bpy.ops.rigifier.export.poll())
        bpy.ops.rigifier.cancel_review()
        for ob, start in zip(meshes, before):
            np.testing.assert_allclose(ob.matrix_world, start, atol=1e-6)
            self.assertIsNone(pipeline.rig_of(ob))
        self.assertFalse(any(pipeline.reviewing(o) for o in bpy.context.scene.objects))

    def test_build(self):
        def adjust():
            rig = bpy.context.active_object
            rig.data.use_mirror_x = False
            for name in ("forearm.L", "shin.R"):
                rig.data.edit_bones[name].head += Vector((.003, -.004, .017)) * rig["rf_height"]

        meshes = open_character()
        before = [list(o.vertex_groups.keys()) for o in meshes]
        bpy.ops.rigifier.rig(review=True)
        bones = bpy.context.active_object.data.edit_bones
        for side in "LR":
            self.assertAlmostEqual(bones["pelvis"].head.z, bones["thigh." + side].head.z)
        self.assertEqual(before, [list(o.vertex_groups.keys()) for o in meshes])
        self.assertTrue(all(pipeline.rig_of(o) is None for o in meshes))
        adjust()
        bpy.ops.object.mode_set(mode="OBJECT")
        meshes[0].name = "Renamed"
        with tempfile.TemporaryDirectory() as folder:
            file = str(Path(folder) / "pins.blend")
            bpy.ops.wm.save_as_mainfile(filepath=file)
            bpy.ops.wm.open_mainfile(filepath=file, load_ui=False)
            bpy.context.view_layer.objects.active = bpy.data.objects["Renamed"]
            bpy.ops.rigifier.apply_joints(pose_after=True)
            self.assertEqual(bpy.context.mode, "POSE")
            actual, weights = snapshot(bpy.context.active_object)

        open_character()
        bpy.ops.rigifier.rig()
        bpy.ops.rigifier.edit_joints()
        adjust()
        bpy.ops.rigifier.apply_joints(pose_after=True)
        expected, reference = snapshot(bpy.context.active_object)
        self.assertEqual(actual.keys(), expected.keys())
        for name in actual:
            np.testing.assert_allclose(actual[name], expected[name], atol=1e-6)
        self.assertEqual(len(weights), len(reference))
        for current, baseline in zip(weights, reference):
            np.testing.assert_allclose(current, baseline, atol=1e-6)
