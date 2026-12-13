"""Protect slotted and unkeyed animation while looking at the skin."""

import json
from pathlib import Path
import tempfile
import unittest

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

from rigifier import export, motion, pipeline, skin_check


def snapshot(rig):
    ad = rig.animation_data
    scene = bpy.context.scene
    animation = (ad.action.name, ad.action_slot_handle, ad.use_nla,
                 scene.frame_start, scene.frame_end, scene.frame_current, scene.frame_subframe,
                 scene.use_preview_range, scene.frame_preview_start, scene.frame_preview_end)
    visible = tuple((c.name, c.is_visible, c.is_solo) for c in rig.data.collections_all)
    channels = [x for p in rig.pose.bones if p.name.startswith("c_")
                for k in ("location", "rotation_quaternion", "rotation_euler", "scale") for x in getattr(p, k)]
    return (animation, visible), channels + [rig.pose.bones["c_hand_ik.L"]["ik"], rig.pose.bones["c_foot_ik.L"]["roll"]]


class TestPreview(unittest.TestCase):
    def test_reach_clearance(self):
        ctx = bpy.context
        rig = next(o for o in ctx.scene.objects if pipeline.is_rig(o))
        hands = [rig.pose.bones["hand." + s] for s in "LR"]
        try:
            motion.start(ctx, rig)
            reach = motion.KEYS[motion.POSES.index("reach")]
            for f in range(reach - 10, reach + 11):
                ctx.scene.frame_set(f)
                left, right = (p.head.lerp(p.tail, .5) for p in hands)
                self.assertGreater(left.x - right.x, .1 * rig["rf_height"], f)
            motion.hold(ctx, rig, "reach")
            self.assertAlmostEqual(rig.pose.bones["c_forearm_fk.L"].rotation_euler.x,
                                   np.deg2rad(-95), places=5)
        finally:
            motion.stop(ctx, rig)

    def test_clipping(self):
        ctx = bpy.context
        rig = next(o for o in ctx.scene.objects if pipeline.is_rig(o))
        h = rig["rf_height"]
        motion.hold(ctx, rig, "sit")
        thigh = rig.pose.bones["thigh.L"]
        tip = thigh.head.lerp(thigh.tail, .3)
        knee = thigh.tail.copy()
        motion.stop(ctx, rig)
        thigh = rig.data.bones["thigh.L"]
        pieces, hidden = [], []
        try:
            for name, center, width in (("pelvis", tip, .08), ("pelvis", tip, .02),
                                        ("pelvis", knee, .12), ("thigh.L", thigh.tail_local, .025),
                                        ("thigh.L", thigh.head_local.lerp(thigh.tail_local, .3), .025)):
                mesh = bpy.data.meshes.new("Pad")
                bm = bmesh.new()
                bmesh.ops.create_cube(bm, size=width * h, matrix=Matrix.Translation(center))
                bm.to_mesh(mesh)
                bm.free()
                ob = bpy.data.objects.new("Pad", mesh)
                ctx.scene.collection.objects.link(ob)
                pieces.append(ob)
                ob.matrix_world = rig.matrix_world
                ob.vertex_groups.new(name=name).add(list(range(8)), 1., "REPLACE")
                ob.modifiers.new("Rig", "ARMATURE").object = rig
            for ob in pipeline.skinned_meshes(rig):
                if ob not in pieces and ob.visible_get():
                    hidden.append(ob)
                    ob.hide_set(True)
            ctx.view_layer.update()
            skin_check.scan(ctx, rig)
            result = rig[motion.STATE]["checks"]
            self.assertFalse(result["arms_up"].get("clip"))
            self.assertGreater(result["sit"]["clip"], .02)
            self.assertLess(result["sit"]["clip"], .04)
            self.assertEqual(result["sit"]["joint"], "thigh.L")
            self.assertEqual(result["sit"]["clip_mesh"], pieces[-1].name)
            self.assertEqual(result["sit"]["clip_target"], pieces[0].name)
            self.assertEqual(len(result["sit"]["lines"]), 8 * 6)
            motion.stop(ctx, rig)
            pieces[-1].hide_set(True)
            skin_check.scan(ctx, rig)
            self.assertFalse(any(hit.get("clip") for hit in rig[motion.STATE]["checks"].values()))
            motion.stop(ctx, rig)

            # The moving pad passes through a buckle halfway into the sit, then clears it.
            pieces[-1].hide_set(False)
            start = thigh.head_local.lerp(thigh.tail_local, .45)
            mid = thigh.head_local + Matrix.Rotation(-np.pi / 4, 3, "X") @ (start - thigh.head_local)
            pieces[0].data.transform(Matrix.Translation(mid - tip))
            pieces[-1].data.transform(Matrix.Translation(.15 * (thigh.tail_local - thigh.head_local)))
            pieces[1].hide_set(True)
            ctx.view_layer.update()
            bpy.ops.rigifier.check_skin()
            self.assertFalse(rig[motion.STATE]["checks"]["sit"].get("clip"))
            bpy.ops.rigifier.check_skin(pose="bends")
            bpy.ops.rigifier.check_skin(pose="sit")
            self.assertGreater(skin_check.current(rig)["clip"], .01)
            self.assertEqual(skin_check.current(rig)["joint"], "thigh.L")
            leg = rig.pose.bones["thigh.L"]
            self.assertLess((leg.head.lerp(leg.tail, .45) - mid).length, 1e-5)
            bpy.ops.rigifier.check_skin(pose="sit", percent=100)
            self.assertFalse(skin_check.current(rig).get("clip"))
            bpy.ops.rigifier.check_skin(pose="sit", percent=50)
            self.assertGreater(skin_check.current(rig)["clip"], .01)
        finally:
            motion.stop(ctx, rig)
            for ob in hidden:
                ob.hide_set(False)
            for ob in pieces:
                bpy.data.meshes.remove(ob.data, do_unlink=True)

    def test_clear_headgear(self):
        self.check_clearance("arms_up", "forearm.L", "head")

    def test_clear_chest(self):
        self.check_clearance("reach", "hand.L", "spine_03")

    def test_modified_shell(self):
        for pose, parent in (("reach", "spine_03"), ("arms_up", "head")):
            for modifier in ("SUBSURF", "MIRROR"):
                with self.subTest(pose=pose, modifier=modifier):
                    self.check_clearance(pose, "hand.L", parent, modifier)

    def check_clearance(self, pose, bone, parent, modifier=None):
        ctx = bpy.context
        rig = next(o for o in ctx.scene.objects if pipeline.is_rig(o))
        motion.hold(ctx, rig, pose)
        arm = rig.pose.bones[bone]
        target = arm.head.lerp(arm.tail, .5)
        motion.stop(ctx, rig)
        me = bpy.data.meshes.new("Pad")
        bm = bmesh.new()
        size = .13 if pose == "arms_up" else .046
        bmesh.ops.create_cube(bm, size=size * rig["rf_height"], matrix=Matrix.Translation(target))
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new("Pad", me)
        ctx.scene.collection.objects.link(ob)
        ob.matrix_world = rig.matrix_world
        ob.vertex_groups.new(name=parent).add(list(range(8)), 1., "REPLACE")
        if modifier:
            mod = ob.modifiers.new("Shell", modifier)
            if modifier == "SUBSURF":
                mod.levels = 2
        ob.modifiers.new("Rig", "ARMATURE").object = rig
        try:
            ctx.view_layer.update()
            skin_check.scan(ctx, rig)
            hit = rig[motion.STATE]["checks"][pose]
            self.assertEqual(hit.get("overlap"), "LR" if modifier == "MIRROR" else "L")
            self.assertGreaterEqual(len(hit["lines"]), 6)
            motion.stop(ctx, rig)
            for hidden in (False, True):
                ob.hide_set(hidden)
                motion.start(ctx, rig)
                ctx.scene.frame_set(motion.KEYS[motion.POSES.index(pose)])
                center = arm.head.lerp(arm.tail, .5)
                if hidden and pose == "arms_up":
                    self.assertLess((center - target).length, .0001)
                else:
                    self.assertGreater((center - target).length, .1 * rig["rf_height"])
                motion.stop(ctx, rig)
            skin_check.scan(ctx, rig)
            self.assertFalse(rig[motion.STATE]["checks"][pose].get("overlap"))
        finally:
            motion.stop(ctx, rig)
            bpy.data.meshes.remove(me, do_unlink=True)

    def test_sliding_cuff(self):
        points = np.array([[x * .006, y, 0.] for y in (0., .0005) for x in range(4)])
        edges = np.array([(i, i + 1) for i in (0, 1, 2, 4, 5, 6)])
        contacts = skin_check._contacts(points, edges, 1.)[:2]
        at_rest = skin_check._distances(points, *contacts)
        points[4:, 0] += .006
        slid = skin_check._distances(points, *contacts)
        np.testing.assert_allclose((slid - at_rest).min(1), 0., atol=1e-8)
        points[4:, 1] += .01
        lifted = skin_check._distances(points, *contacts)
        np.testing.assert_allclose((lifted - at_rest).min(1), np.full(4, .01), atol=1e-8)

    def test_split_seam(self):
        ctx = bpy.context
        rig = next(o for o in ctx.scene.objects if pipeline.is_rig(o))
        arm = rig.data.bones["upperarm.L"]
        a = arm.head_local.lerp(arm.tail_local, .7)
        b = a + arm.x_axis * .01
        c = a + arm.y_axis * .01
        pieces = []
        try:
            for name, tip in [("pelvis", c), ("upperarm.L", 2 * a - c)]:
                me = bpy.data.meshes.new("Cuff")
                me.from_pydata([a, b, tip], [], [(0, 1, 2)])
                ob = bpy.data.objects.new("Cuff", me)
                ctx.scene.collection.objects.link(ob)
                pieces.append(ob)
                ob.matrix_world = rig.matrix_world
                ob.vertex_groups.new(name=name).add([0, 1, 2], 1., "REPLACE")
                ob.modifiers.new("Rig", "ARMATURE").object = rig
            ctx.view_layer.update()
            skin_check.scan(ctx, rig)
            report = rig[motion.STATE]["checks"]["arms_up"]
            self.assertGreaterEqual(report["gaps"], 2)
            self.assertGreater(report["gap"], .05)
            self.assertGreaterEqual(len(report["lines"]), 12)
            motion.stop(ctx, rig)
            pieces[0].hide_set(True)
            skin_check.scan(ctx, rig)
            self.assertEqual(rig[motion.STATE]["checks"]["arms_up"]["gaps"], 0)
        finally:
            motion.stop(ctx, rig)
            for ob in pieces:
                bpy.data.meshes.remove(ob.data, do_unlink=True)

    def test_preview(self):
        ctx = bpy.context
        rig = next(o for o in ctx.scene.objects if pipeline.is_rig(o))
        ad = rig.animation_data
        scene = ctx.scene
        scene.frame_start, scene.frame_end = 10, 127
        scene.frame_set(37, subframe=.75)
        scene.frame_preview_start, scene.frame_preview_end = 23, 88
        scene.use_preview_range = True
        ad.action = bpy.data.actions.new("RF_TestMotion")
        ad.action.slots.new("OBJECT", "A different character")
        ad.action_slot = ad.action.slots.new("OBJECT", rig.name)
        hand = rig.pose.bones["c_hand_ik.L"]
        hand.location.x = .052
        hand.keyframe_insert("location", frame=37)
        hand.location.x = .06
        hand.keyframe_insert("location", frame=41)
        scene.frame_set(37, subframe=.75)
        hand["ik"] = .43
        rig.pose.bones["c_foot_ik.L"]["roll"] = .34
        rig.pose.bones["c_head"].rotation_quaternion = (.9, .2, .1, .05)
        rig.data.collections[0].is_solo = True
        ctx.view_layer.update()
        state, controls = snapshot(rig)

        def restored():
            after, values = snapshot(rig)
            self.assertEqual(after, state)
            np.testing.assert_allclose(values, controls, atol=1e-6)
            self.assertFalse(any(motion.is_test_action(a) for a in bpy.data.actions))
            self.assertIn(rig.animation_data.action, export.rig_actions(rig))

        with tempfile.TemporaryDirectory() as folder:
            filename = str(Path(folder) / "preview.blend")
            for check in (None, "scan", "bends"):
                if check:
                    bpy.ops.rigifier.check_skin(pose=check)
                    for key in motion.TEST_POSES:
                        bpy.ops.rigifier.check_skin(pose=key, percent=50 if check == "bends" else 100)
                        self.assertIsNotNone(skin_check.current(rig))
                        self.assertEqual(ctx.scene.frame_current, 37)
                else:
                    bpy.ops.rigifier.test_motion()
                    scene.frame_set(23)
                self.assertTrue(motion.is_playing(rig))
                self.assertFalse(any(c.is_visible_effectively for c in rig.data.collections_all))
                rig.name = "Renamed"
                bpy.ops.wm.save_as_mainfile(filepath=filename)
                bpy.ops.wm.open_mainfile(filepath=filename, load_ui=False)
                rig = bpy.data.objects["Renamed"]
                if check == "bends":
                    self.assertEqual(rig[motion.STATE]["percent"], 50)
                    self.assertIsNotNone(skin_check.current(rig))
                bpy.ops.rigifier.test_motion()
                restored()

            for check in (False, True):
                if check:
                    skin_check.scan(ctx, rig)
                else:
                    motion.start(ctx, rig)
                glb = Path(folder) / "preview.glb"
                export.export(ctx, rig, "GODOT", str(glb), animations=True)
                raw = glb.read_bytes()
                data = json.loads(raw[20:20 + int.from_bytes(raw[12:16], "little")])
                self.assertEqual([a["name"] for a in data["animations"]], ["RF_TestMotion"])
                restored()

        other = rig.copy()
        other.data = rig.data.copy()
        ctx.scene.collection.objects.link(other)
        motion.start(ctx, rig)
        motion.start(ctx, other)
        self.assertFalse(motion.is_playing(rig))
        motion.stop(ctx, other)
        restored()

        motion.start(ctx, rig)
        clip = rig.animation_data.action
        clip.name = "Walk study"
        motion.stop(ctx, rig)
        self.assertEqual(rig.animation_data.action, clip)
        self.assertFalse(motion.is_test_action(clip))
        self.assertIn(clip, export.rig_actions(rig))
