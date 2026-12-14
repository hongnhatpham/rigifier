"""Check actual vertex groups through Apply Joints and saving a file."""

from pathlib import Path
import tempfile
import unittest

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

from dev import DATA
from rigifier import bind, folds, parts, pipeline, skin, snap
from rigifier.modules import base, sim


def character():
    rig = next(o for o in bpy.context.scene.objects if pipeline.is_rig(o))
    body = max(pipeline.skinned_meshes(rig), key=lambda ob: len(ob.data.vertices))
    return rig, body


def knee(rig, target):
    bpy.context.view_layer.objects.active = rig
    bpy.ops.rigifier.edit_joints()
    rig.data.use_mirror_x = False
    bones = rig.data.edit_bones
    bones["thigh.L"].tail = bones["shin.L"].head = target
    bpy.ops.rigifier.apply_joints()


class TestEditing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.file = str(Path(folder.name) / "character.blend")
        bpy.ops.wm.save_as_mainfile(filepath=cls.file)

    def setUp(self):
        bpy.ops.wm.open_mainfile(filepath=self.file, load_ui=False)

    def test_resculpt_and_reskin(self):
        """An edit that keeps the same topology must give the same result as a fresh solve."""
        rig, body = character()
        points, faces = skin._evaluated(body, bpy.context.evaluated_depsgraph_get())
        self.addCleanup(setattr, skin, "LIGHT", skin.LIGHT)
        skin.LIGHT = len(points) // 3

        def project():
            mesh = skin._lighter(bpy.context, points, faces)
            samples, _ = mesh["mesh"]
            height = samples[:, 2] / rig["rf_height"]
            return skin.blend(mesh, np.column_stack([height, 1. - height]), points, faces)

        original = project()
        points[points[:, 2].argmax(), 2] += .05 * rig["rf_height"]
        edited = project()
        self.assertGreater(np.max(abs(original - edited)), .01)
        skin.clear_proxy()
        np.testing.assert_array_equal(edited, project())

    def test_crease_and_area_gradients(self):
        points = np.array([[0., 0., 0.], [1., 1., .5], [.3, .8, .9], [.2, -.4, .1]])
        for measure, count in ((folds._area, 3), (folds._bend, 4)):
            indices = np.arange(count)[None]
            _, gradient = measure(points, indices, gradient=True)
            for i in range(count):
                for axis in range(3):
                    step = np.zeros_like(points)
                    step[i, axis] = 1e-6
                    slope = (measure(points + step, indices) - measure(points - step, indices)) / 2e-6
                    self.assertAlmostEqual(gradient[0, i, axis], slope[0], places=6)

    def test_adjust_and_pose(self):
        rig, body = character()
        bpy.context.view_layer.objects.active = body
        bpy.ops.rigifier.pose()
        self.assertEqual(bpy.context.active_object, rig)
        self.assertEqual(rig.mode, "POSE")
        bpy.ops.rigifier.edit_joints()
        bones = rig.data.edit_bones
        start = bones["shin.L"].head.copy()
        target = start + Vector((0, -.01, .02))
        bones["shin.L"].head = target
        bpy.ops.rigifier.reset_pins()
        self.assertLess((bones["shin.L"].head - start).length, 1e-6)
        self.assertLess((bones["thigh.L"].tail - start).length, 1e-6)
        bones["shin.L"].head = target
        bpy.ops.rigifier.apply_joints(pose_after=True)
        self.assertEqual(rig.mode, "POSE")
        self.assertLess((rig.data.bones["thigh.L"].tail_local - target).length, 1e-6)
        bpy.ops.rigifier.edit_joints()
        bones = rig.data.edit_bones
        bones["shin.L"].head = start
        bpy.ops.rigifier.reset_pins()
        self.assertLess((bones["shin.L"].head - target).length, 1e-6)
        bpy.ops.rigifier.apply_joints(pose_after=True)
        bpy.ops.rigifier.pose()
        self.assertEqual(rig.mode, "OBJECT")

    def test_keep_animation_inputs(self):
        rig, _ = character()
        ctx, pb = bpy.context, rig.pose.bones
        snap.switch_space(ctx, rig, "c_hand_ik.R", 2)
        snap.switch_space(ctx, rig, "c_arm_pole.R", 2)
        snap.switch_space(ctx, rig, "c_knee_pole.L", 1)
        pb["c_hand_ik.R"].rotation_mode = "XYZ"
        pb["c_hand_ik.R"].rotation_euler.z = .24
        pb["c_hand_ik.R"]["stretch"] = .75
        pb["c_hand_ik.R"].location.y += .087
        pb["c_hand_ik.L"]["ik"] = 0.
        pb["c_forearm_fk.L"].rotation_euler.x = -1.32
        pb["c_hand_pose.L"]["fist"] = .62
        pb["c_hips"].location.x = .03
        pb["c_foot_ik.R"]["roll"] = .3
        rig.update_tag()
        ctx.view_layer.update()
        before = {p.name: np.array(p.matrix) for p in pb if p.bone.use_deform}
        start = rig.data.bones["shin.L"].head_local.copy()
        knee(rig, start)
        for name, m in before.items():
            np.testing.assert_allclose(rig.pose.bones[name].matrix, m, atol=2e-5)
        knee(rig, start + Vector((0, 0, .02)))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "posed.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            rig, _ = character()
            pb = rig.pose.bones
            self.assertEqual(pb["c_hand_ik.R"]["space"], 2)
            self.assertEqual(pb["c_arm_pole.R"]["space"], 2)
            self.assertEqual(pb["c_knee_pole.L"]["space"], 1)
            self.assertEqual(pb["c_hand_ik.R"].rotation_mode, "XYZ")
            self.assertAlmostEqual(pb["c_hand_ik.R"]["stretch"], .75)
            self.assertEqual(pb["c_hand_ik.L"]["ik"], 0.)
            self.assertAlmostEqual(pb["c_hand_pose.L"]["fist"], .62)
            self.assertAlmostEqual(pb["c_foot_ik.R"]["roll"], .3)
            self.assertAlmostEqual(pb["c_hips"].location.x, .03)
            for name in ("hand.L", "hand.R", "foot.R"):
                np.testing.assert_allclose(pb[name].matrix, before[name], atol=2e-5)

    def test_repin(self):
        rig, body = character()
        names = [b.name for b in rig.data.bones if b.use_deform]
        start = rig.data.bones["shin.L"].head_local.copy()
        shift = Vector((0, 0, 0.02 * rig["rf_height"]))
        W = skin._read(body, names)
        knee(rig, start + shift)
        moved = skin._read(body, names)
        delta = (moved != W).any(1)
        self.assertTrue(delta.any())
        points = skin._original_verts(body)
        self.assertFalse(delta[points[:, 2] > rig.data.bones["pelvis"].tail_local.z].any())
        self.assertFalse(delta[W[:, names.index("shin.R")] > 0].any())
        np.testing.assert_array_equal(moved.sum(1), 1.)
        self.assertLessEqual((moved > 0).sum(1).max(), 4)

        rig.name, body.name = "Character", "Suit"
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "repin.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            rig, body = character()
            knee(rig, start)
            np.testing.assert_array_equal(skin._read(body, names), W)
            knee(rig, start + shift * 0.5)
            knee(rig, start + shift)
            np.testing.assert_array_equal(skin._read(body, names), moved)

            a, b = (names.index(n) for n in ("thigh.L", "shin.L"))
            i = int(np.flatnonzero(delta & (moved[:, a] > .1) & (moved[:, b] > .1))[0])
            for j, step in ((a, .00013), (b, -.00013)):
                body.vertex_groups[names[j]].add([i], float(moved[i, j] + step), "REPLACE")
            paint = skin._read(body, names)[i]
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            rig, body = character()
            for f in (0.75, 0, 3, 0):
                knee(rig, start + shift * f)
                np.testing.assert_array_equal(skin._read(body, names)[i], paint)
            body.vertex_groups["shin.L"].lock_weight = True
            locked = skin._read(body, names)[:, b]
            knee(rig, start - shift)
            np.testing.assert_array_equal(skin._read(body, names)[:, b], locked)

    def test_normalize_then_adjust(self):
        rig, body = character()
        names, _ = skin.deform_columns(rig)
        start = rig.data.bones["shin.L"].head_local.copy()
        for offset in (0., .02):
            if offset:
                knee(rig, start + Vector((0, 0, offset * rig["rf_height"])))
            pipeline.activate(bpy.context, body)
            weights = skin._read(body, names)
            bpy.ops.object.vertex_group_normalize_all(group_select_mode="BONE_DEFORM", lock_active=False)
            np.testing.assert_array_equal(skin._read(body, names), weights)
            np.testing.assert_array_equal(weights.sum(1), 1.)

    def test_restore_older_bind(self):
        rig, body = character()
        names, _ = skin.deform_columns(rig)
        start = rig.data.bones["shin.L"].head_local.copy()
        weights = skin._read(body, names)
        band = (weights[:, names.index("shin.L")] > 0) & (weights[:, names.index("thigh.L")] > 0)
        for i in np.flatnonzero(band):
            for j in np.flatnonzero(weights[i]):
                body.vertex_groups[names[j]].add([int(i)], round(float(weights[i, j]), 3), "REPLACE")
        bind.remember(rig, pipeline.skinned_meshes(rig), names)
        before = skin._read(body, names)
        knee(rig, start + Vector((0, 0, .02 * rig["rf_height"])))
        self.assertFalse(np.array_equal(skin._read(body, names)[band], before[band]))
        knee(rig, start)
        np.testing.assert_array_equal(skin._read(body, names), before)

    def test_changed_accessory(self):
        rig, body = character()
        names, _ = skin.deform_columns(rig)
        piece = min(pipeline.skinned_meshes(rig), key=lambda ob: len(ob.data.vertices))
        bm = bmesh.new()
        bm.from_mesh(piece.data)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bmesh.ops.delete(bm, geom=[next(iter(bm.faces))], context="FACES_ONLY")
        bm.to_mesh(piece.data)
        bm.free()
        before = skin._read(piece, names)
        W = skin._read(body, names)
        start = rig.data.bones["shin.L"].head_local.copy()
        knee(rig, start + Vector((0, 0, .02 * rig["rf_height"])))
        np.testing.assert_array_equal(skin._read(piece, names), before)
        self.assertTrue((skin._read(body, names) != W).any())
        knee(rig, start)
        np.testing.assert_array_equal(skin._read(body, names), W)

    def test_apply_smaller_limit(self):
        rig, body = character()
        names, _ = skin.deform_columns(rig)
        start = rig.data.bones["shin.L"].head_local.copy()
        knee(rig, start + Vector((0, 0, .02 * rig["rf_height"])))
        before = skin._read(body, names)
        self.assertGreater((before > 0).sum(1).max(), 2)
        for limit in (2, 4):
            pipeline.edit_joints(bpy.context, rig)
            pipeline.apply_joints(bpy.context, rig, limit)
            weights = skin._read(body, names)
            self.assertLessEqual((weights > 0).sum(1).max(), limit)
            self.assertTrue((weights.sum(1) > 0).all())
            self.assertEqual(rig["rf_max_weights"], limit)
        np.testing.assert_array_equal(weights, before)

    def test_layer_names(self):
        path = Path(DATA) / "tnc" / "tnc_bk.blend"
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.visible_get()]
        rig, _ = pipeline.rig_character(bpy.context, meshes)
        names, _ = skin.deform_columns(rig)
        chain = bpy.data.objects["belt_chain_and_buckle"]
        original = skin._read(chain, names)
        pipeline.edit_joints(bpy.context, rig)
        for side in "LR":
            rig.data.edit_bones["thigh." + side].head.z = rig["rf_floor"] + .5 * rig["rf_height"]
        pipeline.apply_joints(bpy.context, rig)
        np.testing.assert_array_equal(skin._read(chain, names), original)
        target = rig.data.bones["shin.L"].head_local + Vector((0, 0, .02 * rig["rf_height"]))
        knee(rig, target)
        for i, ob in enumerate(meshes):
            ob.name = f"Piece {len(meshes) - i:03}"
        before = {o.name: skin._read(o, names) for o in meshes}
        with tempfile.TemporaryDirectory() as d:
            saved = str(Path(d) / "renamed.blend")
            bpy.ops.wm.save_as_mainfile(filepath=saved)
            bpy.ops.wm.open_mainfile(filepath=saved, load_ui=False)
            rig, _ = character()
            knee(rig, target)
            for name, weights in before.items():
                np.testing.assert_array_equal(skin._read(bpy.data.objects[name], names), weights)

    def test_moved_spline(self):
        rig, _ = character()
        rig.matrix_world = Matrix.Translation((.19, -.07, .023)) @ Matrix.Rotation(.35, 4, "Z")
        bpy.context.view_layer.update()
        root = rig.data.bones["pelvis"].head_local
        joints = [list(root + Vector((.01 * i, .1 * i, -.013 * i * i))) for i in range(6)]
        parts.save(rig, [parts.normalize({"name": "tail", "kind": "tentacle", "joints": joints,
                                         "parent": "pelvis", "handles": 3})])
        pipeline.rebuild_parts(bpy.context, rig)
        for _ in range(2):
            bpy.context.view_layer.update()
            for i in range(1, 6):
                p = rig.pose.bones[f"tail_{i:02d}"]
                self.assertLess((p.tail - p.bone.tail_local).length, .0001)
            rig.location.x += .4
        ctx = bpy.context
        for name, value in (("c_hips", (0, -.3, -.25)), ("c_tail_ik_03", (.2, .15, .25))):
            p = rig.pose.bones[name]
            p.location = value
            p.keyframe_insert("location", frame=1)
        ctx.scene.frame_set(1)
        knee(rig, rig.data.bones["shin.L"].head_local + Vector((0, 0, .02)))
        rig.animation_data.action = None
        for p in rig.pose.bones:
            p.matrix_basis = Matrix.Identity(4)
        rig.update_tag()
        ctx.view_layer.update()
        for i in range(1, 6):
            p = rig.pose.bones[f"tail_{i:02d}"]
            self.assertLess((p.tail - p.bone.tail_local).length, .0001)

    def test_cape_is_not_part_of_the_body_collider(self):
        rig, _ = character()
        rig.data.bones["hand.L"][base.MOD_KIND] = "cloth"
        bpy.ops.mesh.primitive_cube_add(size=.2)
        mesh = bpy.context.object
        body = mesh.vertex_groups.new(name="spine_02")
        cape = mesh.vertex_groups.new(name="hand.L")
        body.add([0, 1, 2, 3], 1., "REPLACE")
        body.add([4, 5, 6, 7], .75, "REPLACE")
        cape.add([4, 5, 6, 7], .25, "REPLACE")

        def collider():
            shell = sim.ensure_body_collider(bpy.context, rig, [mesh])
            return np.array([v.co for v in shell.data.vertices])

        before = collider()
        for vertex in list(mesh.data.vertices)[4:]:
            vertex.co.z += 1
        np.testing.assert_array_equal(collider(), before)

    def test_parts(self):
        rig, body = character()
        names, _ = skin.deform_columns(rig)
        W = skin._read(body, names)
        i = int(W[:, names.index("pelvis")].argmax())
        for j in np.flatnonzero(W[i]):
            body.vertex_groups[names[j]].remove([i])
        for name, value in (("pelvis", .71513), ("spine_01", .28487)):
            body.vertex_groups[name].add([i], value, "REPLACE")
        paint = skin._read(body, names)[i]
        tip = rig.matrix_world @ rig.data.bones["pelvis"].head_local
        tip.y += .12 * rig["rf_height"]
        pipeline.add_part(bpy.context, rig, tip, "Tail", kind="limb", spawn=True, segments=2, mirror=False)
        part = parts.load(rig)[0]["name"]
        np.testing.assert_array_equal(skin._read(body, names)[i], paint)
        pipeline.resize_part(bpy.context, rig, part, 3)
        np.testing.assert_array_equal(skin._read(body, names)[i], paint)
        pipeline.remove_part(bpy.context, rig, part)
        np.testing.assert_array_equal(skin._read(body, names)[i], paint)
        self.assertTrue(skin._read(body, names).any(1).all())

    def test_locked_empty(self):
        rig, body = character()
        names, _ = skin.deform_columns(rig)
        W = skin._read(body, names)
        i, j = map(int, np.flatnonzero(W[:, names.index("shin.L")] == 1)[:2])
        group = body.vertex_groups["shin.L"]
        group.remove([i])
        group.add([j], .31123, "REPLACE")
        group.lock_weight = True
        before = skin._read(body, names)[:, names.index("shin.L")]
        pipeline.reskin(bpy.context, rig)
        after = skin._read(body, names)
        np.testing.assert_array_equal(after[:, names.index("shin.L")], before)
        np.testing.assert_array_equal(after[before == 1], W[before == 1])
        np.testing.assert_allclose(after.sum(1), 1., atol=1e-7)
        self.assertLessEqual((after > 0).sum(1).max(), 4)

    def test_normalize_with_locked_group(self):
        rig, body = character()
        names, _ = skin.deform_columns(rig)
        group = body.vertex_groups["shin.L"]
        weights = skin._read(body, names)
        rows = np.flatnonzero(weights[:, names.index("shin.L")] > 0)
        group.add(rows.tolist(), .333, "REPLACE")
        group.lock_weight = True
        pipeline.reskin(bpy.context, rig)
        pipeline.activate(bpy.context, body)
        before = skin._read(body, names)
        np.testing.assert_array_equal(before[rows, names.index("shin.L")], np.float32(.333))
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="BONE_DEFORM", lock_active=False)
        np.testing.assert_array_equal(skin._read(body, names), before)

    def test_lock_order(self):
        rig, body = character()
        names, _ = skin.deform_columns(rig)
        rows = [0, 1]
        for group in body.vertex_groups:
            group.remove(rows)
        locks = sorted(("pelvis", "thigh.L", "shin.L"), key=names.index)
        for i, order in enumerate((locks, reversed(locks))):
            for name in order:
                group = body.vertex_groups[name]
                group.add([i], (.12, .17, .04)[locks.index(name)], "REPLACE")
                group.lock_weight = True
        pipeline.reskin(bpy.context, rig)
        pipeline.activate(bpy.context, body)
        before = skin._read(body, names)
        np.testing.assert_allclose(before[rows].sum(1), 1., atol=1e-7)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="BONE_DEFORM", lock_active=False)
        np.testing.assert_array_equal(skin._read(body, names), before)
