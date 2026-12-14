"""Exercise animation controls and keyed switches on an actual Blender rig."""

from pathlib import Path
import tempfile
import unittest

import bpy
from mathutils import Quaternion, Vector
import numpy as np

from rigifier import fit, motion, picker, pipeline


class TestControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name)
        bpy.ops.wm.save_as_mainfile(filepath=str(cls.path / "rig.blend"))

    def setUp(self):
        self.open("rig.blend")

    def open(self, file):
        bpy.ops.wm.open_mainfile(filepath=str(self.path / file), load_ui=False)
        self.rig = next(o for o in bpy.context.scene.objects if pipeline.is_rig(o))
        bpy.context.view_layer.objects.active = self.rig
        self.pb = self.rig.pose.bones
        self.h = self.rig["rf_height"]

    def update(self):
        self.rig.update_tag()
        bpy.context.view_layer.update()

    def arm(self, side="L"):
        return np.array([[p.head, p.tail, p.head + p.x_axis * p.length] for p in
                         (self.pb[f"{n}.{side}"] for n in ("clavicle", "upperarm", "forearm", "hand"))])

    def test_picker_silhouettes(self):
        maps = picker.maps(self.rig)
        for tab in ("BODY", "FACE", "HAND_L", "HAND_R"):
            with self.subTest(tab=tab):
                mask = maps[tab].mask
                self.assertTrue(0 < mask.sum() < mask.size)

    def test_keep_clips(self):
        ctx = bpy.context
        hand = self.pb["c_hand_ik.L"]
        hand.keyframe_insert("location", frame=1)
        hand.location.x = .2
        hand.keyframe_insert("location", frame=12)
        original = self.rig.animation_data.action.name
        motion.start(ctx, self.rig)
        self.rig.animation_data.action.name = "Study"
        motion.stop(ctx, self.rig)
        bpy.ops.wm.save_as_mainfile(filepath=str(self.path / "study.blend"))
        self.open("study.blend")
        self.assertEqual(self.rig.animation_data.action.name, "Study")
        self.assertIn(original, bpy.data.actions)
        self.assertEqual(tuple(bpy.data.actions[original].frame_range), (1., 12.))
        motion.start(ctx, self.rig)
        self.rig.animation_data.action = bpy.data.actions[original]
        motion.stop(ctx, self.rig)
        self.assertGreater(bpy.data.actions["Study"].users, 0)

    def test_revise_switch(self):
        scene = bpy.context.scene
        self.pb["c_spine_03"].rotation_quaternion = Quaternion((0, 0, 1), .65)
        hand = self.pb["c_hand_ik.L"]
        self.update()
        m = hand.matrix.copy()
        m.translation = self.pb["upperarm.L"].head + Vector((.12, -.18, .22)) * self.h
        hand.matrix = m
        self.update()
        scene.frame_set(9)
        before = self.arm()
        scene.frame_set(10)
        scene.tool_settings.use_keyframe_insert_auto = True
        for space in (1, 2):
            bpy.ops.rigifier.space(bone="c_arm_pole.L", value=space)
        scene.frame_set(9)
        self.assertEqual(self.pb["c_arm_pole.L"]["space"], 0)
        np.testing.assert_allclose(self.arm(), before, atol=.0001 * self.h)

    def test_feet_in_squat(self):
        ctx = bpy.context
        for s in "LR":
            self.pb[f"c_foot_ik.{s}"]["space"] = 1
            self.pb[f"c_knee_pole.{s}"]["space"] = 2
        self.update()
        for play in (False, True):
            with self.subTest(play=play):
                if play:
                    motion.start(ctx, self.rig)
                    ctx.scene.frame_set(motion.KEYS[motion.POSES.index("squat")])
                else:
                    motion.hold(ctx, self.rig, "squat")
                try:
                    for s in "LR":
                        foot = self.pb[f"foot.{s}"]
                        self.assertLess((foot.head - foot.bone.head_local).length, .0001 * self.h)
                        leg = self.pb[f"shin.{s}"]
                        self.assertGreater((leg.head - leg.bone.head_local).length, .05 * self.h)
                finally:
                    motion.stop(ctx, self.rig)
                self.assertEqual(self.pb["c_foot_ik.L"]["space"], 1)
                self.assertEqual(self.pb["c_knee_pole.R"]["space"], 2)

    def test_reach_predictions(self):
        ctx, rig = bpy.context, self.rig
        sk = fit.Skeleton(rig)
        try:
            for follow in (0., .25, 1.):
                self.pb["c_clavicle.L"]["follow"] = follow
                self.update()
                reach = next(p for p in fit.compound_poses(sk, rig) if sk.index["hand.L"] in p)
                posed = sk.posed(reach)
                motion.hold(ctx, rig, "reach")
                for side in "LR":
                    for role in ("clavicle", "upperarm", "upperarm_swing", "upperarm_twist",
                                 "forearm", "forearm_twist", "hand"):
                        name = f"{role}.{side}"
                        actual = np.array(rig.matrix_world @ self.pb[name].matrix)
                        np.testing.assert_allclose(posed[sk.index[name]], actual, atol=1e-5, err_msg=name)
        finally:
            motion.stop(ctx, rig)

    def test_planted_leg_predictions(self):
        ctx, rig = bpy.context, self.rig
        pipeline.edit_joints(ctx, rig)
        rig.data.use_mirror_x = False
        rig.data.edit_bones["shin.L"].head.x += .016 * self.h
        pipeline.apply_joints(ctx, rig)
        sk = fit.Skeleton(rig)
        try:
            for kind in ("squat", "twist"):
                values = motion._pose(rig, kind)
                pose = {}
                for side in "LR":
                    turn = fit._planted_leg(rig, side, values)
                    for key, rot in zip(("thigh.", "shin.", "foot."), turn):
                        pose[sk.index[key + side]] = rot
                predicted = sk.skinning(pose)
                motion.hold(ctx, rig, kind)
                shift = np.array(rig.matrix_world @ rig.pose.bones["pelvis"].head) - sk.head[sk.index["pelvis"]]
                for side in "LR":
                    for bone in ("thigh.", "shin.", "foot."):
                        i = sk.index[bone + side]
                        end = (predicted[i] @ np.r_[sk.tail[i], 1])[:3] + shift
                        actual = np.array(rig.matrix_world @ rig.pose.bones[bone + side].tail)
                        self.assertLess(np.linalg.norm(end - actual), .0001 * self.h, (kind, bone, side))
        finally:
            motion.stop(ctx, rig)

    def test_pole_spaces(self):
        self.pb["c_hips"].location.z = -.075
        self.pb["c_spine_03"].rotation_quaternion = Quaternion((0, 0, 1), .37)
        self.update()
        for side in ("L", "R"):
            for joint, torso, end in (("arm", "c_spine_03", "hand"), ("knee", "c_pelvis", "foot")):
                pole = self.pb[f"c_{joint}_pole.{side}"]
                tip = self.pb[f"{end}.{side}"]
                for value, name in ((1, torso), (2, f"c_{end}_ik.{side}"), (0, "c_root")):
                    start, pose = pole.matrix.copy(), tip.matrix.copy()
                    bpy.ops.rigifier.space(bone=pole.name, value=value)
                    np.testing.assert_allclose(pole.matrix, start, atol=1e-5)
                    np.testing.assert_allclose(tip.matrix, pose, atol=1e-5)
                    parent = self.pb[name]
                    local = parent.matrix.inverted() @ start
                    parent.rotation_quaternion = Quaternion((0, 0, 1), .19) @ parent.rotation_quaternion
                    self.update()
                    np.testing.assert_allclose(pole.matrix, parent.matrix @ local, atol=1e-5)
        self.assertIsNone(self.rig.animation_data.action)

    def test_arm_stretch(self):
        self.pb["c_root"].scale = (1.4,) * 3
        self.update()
        for side in ("L", "R"):
            hand = self.pb[f"c_hand_ik.{side}"]
            self.assertEqual(hand["stretch"], 0.)
            self.assertEqual(self.pb[f"c_foot_ik.{side}"]["stretch"], 1.)
            bpy.ops.rigifier.space(bone=f"c_arm_pole.{side}", value=2)
            start = self.pb[f"upperarm.{side}"].head.copy()
            m = hand.matrix.copy()
            m.translation = start + 1.12 * (m.translation - start)
            hand.matrix = m
            self.update()
            wrist = self.pb[f"hand.{side}"]
            self.assertGreater((hand.head - wrist.head).length, .01 * self.h)
            hand["stretch"] = 1.
            self.update()
            self.assertLess((hand.head - wrist.head).length, .0001 * self.h)
            np.testing.assert_allclose(wrist.matrix.to_scale(), [1.4] * 3, atol=1e-5)
            pose = self.arm(side)
            for value in (0, 1):
                bpy.ops.rigifier.ik_fk(limb="arm", side=side, value=value)
                np.testing.assert_allclose(self.arm(side), pose, atol=.0001 * self.h)

    def test_animated_switch(self):
        scene, ad = bpy.context.scene, self.rig.animation_data
        ad.action = bpy.data.actions.new("Reach")
        ad.action.slots.new("OBJECT", "Other")
        ad.action_slot = ad.action.slots.new("OBJECT", self.rig.name)
        hand = self.pb["c_hand_ik.L"]
        hand.keyframe_insert("location", frame=1)
        self.pb["c_spine_02"].rotation_quaternion = Quaternion((0, 1, 0), -.45)
        self.update()
        m = hand.matrix.copy()
        m.translation = self.pb["upperarm.L"].head + Vector((.12, -.18, .22)) * self.h
        hand.matrix = m
        hand.keyframe_insert("location", frame=12)
        scene.frame_set(11)
        prior = self.arm()
        scene.frame_set(12)
        pose = self.arm()
        scene.tool_settings.use_keyframe_insert_auto = True
        bpy.ops.rigifier.ik_fk(limb="arm", side="L", value=0)
        np.testing.assert_allclose(self.arm(), pose, atol=.0001 * self.h)
        scene.frame_set(18)
        self.pb["c_forearm_fk.L"].rotation_euler.x = -1.1
        self.pb["c_forearm_fk.L"].keyframe_insert("rotation_euler")
        self.update()
        bent = self.arm()
        scene.tool_settings.use_keyframe_insert_auto = False
        bpy.ops.rigifier.ik_fk(limb="arm", side="L", value=1)
        bpy.ops.wm.save_as_mainfile(filepath=str(self.path / "take.blend"))
        self.open("take.blend")
        for frame, expected, ik in ((11, prior, 1.), (12, pose, 0.), (18, bent, 1.)):
            bpy.context.scene.frame_set(frame)
            self.assertEqual(self.pb["c_hand_ik.L"]["ik"], ik)
            self.assertEqual(self.pb["c_hand_ik.L"].hide, not ik)
            self.assertEqual(self.pb["c_hand_fk.L"].hide, bool(ik))
            self.assertFalse(self.pb["c_hand_ik.R"].hide)
            self.assertTrue(self.pb["c_hand_fk.R"].hide)
            np.testing.assert_allclose(self.arm(), expected, atol=.0001 * self.h)
        for fc in self.rig.animation_data.drivers:
            self.assertTrue(fc.driver.is_valid, fc.data_path)
            if fc.driver.type == "SCRIPTED":
                self.assertTrue(fc.driver.is_simple_expression, fc.data_path)
