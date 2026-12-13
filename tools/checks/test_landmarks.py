"""Compare the two entry points, including a .blend saved during joint placement."""

from pathlib import Path
import tempfile
import unittest

import bpy
from mathutils import Matrix, Vector
import numpy as np

from dev import FIXTURES
from rigifier import pipeline, skin


def open_character(name="male_stylized"):
    bpy.ops.wm.open_mainfile(filepath=str(Path(FIXTURES) / f"{name}.blend"), load_ui=False)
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
    def test_scene_position(self):
        def fitted(name, offset):
            meshes = open_character(name)
            body = max(meshes, key=lambda o: len(o.data.vertices))
            for ob in meshes:
                if ob.parent not in meshes:
                    ob.location += Vector(offset)
            bpy.context.view_layer.update()
            transforms = [np.array(ob.matrix_world) for ob in meshes]
            rig, _ = pipeline.rig_character(bpy.context, meshes)
            names, _ = skin.deform_columns(rig)
            before = skin._read(body, names)
            pipeline.edit_joints(bpy.context, rig)
            rig.data.edit_bones["shin.L"].head.z += .02 * rig["rf_height"]
            pipeline.apply_joints(bpy.context, rig)
            for ob, placement in zip(meshes, transforms):
                np.testing.assert_allclose(np.array(ob.matrix_world), placement, atol=1e-6)
            return before, skin._read(body, names)

        for name in ("male_stylized", "goblin"):
            original = fitted(name, (0., 0., 0.))
            for offset in ((1.5, 0., 0.), (1.5, -2.5, .5)):
                with self.subTest(name=name, offset=offset):
                    for base, shifted in zip(original, fitted(name, offset)):
                        np.testing.assert_allclose(base, shifted, atol=.002)

    def test_rigid_pad(self):
        for review in (True, False):
            with self.subTest(review=review):
                meshes = open_character()
                body = max(meshes, key=lambda o: len(o.data.vertices))
                points = skin._original_verts(body)
                h = np.ptp(points[:, 2])
                x, z = .053 * h, .291 * h
                front = points[(abs(points[:, 2] - z) < .01 * h) & (abs(points[:, 0] - x) < .06 * h), 1].min()
                bpy.ops.mesh.primitive_cube_add(size=.035 * h, location=(x, front - .02 * h, z))
                pad = bpy.context.active_object
                rig, _ = pipeline.rig_character(bpy.context, meshes + [pad], review=review)
                if not review:
                    pipeline.edit_joints(bpy.context, rig)
                rig.data.use_mirror_x = False
                knee = rig.data.edit_bones["shin.L"]
                start = knee.head.copy()
                knee.head.z += .045 * h
                pipeline.apply_joints(bpy.context, rig)
                names, _ = skin.deform_columns(rig)
                np.testing.assert_array_equal(skin._read(pad, names)[:, names.index("shin.L")], 1.)
                pipeline.edit_joints(bpy.context, rig)
                rig.data.use_mirror_x = False
                rig.data.edit_bones["shin.L"].head = start
                pipeline.apply_joints(bpy.context, rig)
                np.testing.assert_array_equal(skin._read(pad, names)[:, names.index("thigh.L")], 1.)

    def test_wrist_cuff(self):
        reference, _ = pipeline.rig_character(bpy.context, open_character())
        h = reference["rf_height"]
        hand = reference.data.bones["hand.L"]
        wrist = reference.matrix_world @ hand.head_local
        toward = (hand.tail_local - hand.head_local).normalized()
        forearm = reference.data.bones["forearm.L"]
        away = (forearm.head_local - forearm.tail_local).normalized()
        for review in (False, True):
            for axis, offset, shift, bones in ((toward, .016, .04, ("forearm.L", "forearm_twist.L")),
                                               (away, .02, .045, ("hand.L",))):
                with self.subTest(review=review, bones=bones):
                    meshes = open_character()
                    center = wrist + h * (axis * offset + Vector((0, .028, 0)))
                    bpy.ops.mesh.primitive_cube_add(size=.015 * h, location=center)
                    cuff = bpy.context.active_object
                    rig, _ = pipeline.rig_character(bpy.context, meshes + [cuff], review=review)
                    if not review:
                        pipeline.edit_joints(bpy.context, rig)
                    rig.data.use_mirror_x = False
                    rig.data.edit_bones["hand.L"].head += axis * (shift * h)
                    pipeline.apply_joints(bpy.context, rig)
                    np.testing.assert_allclose(skin._read(cuff, bones).sum(1), 1., atol=.001)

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
