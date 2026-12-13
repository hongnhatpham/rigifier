"""Check clip selection and playback by importing the file into an empty Blender scene."""

from pathlib import Path
import tempfile
import unittest

import bpy

import bl
from rigifier import export, pipeline


class TestClips(unittest.TestCase):
    def test_active_slot(self):
        ctx = bpy.context
        rig = next(o for o in ctx.scene.objects if pipeline.is_rig(o))
        ad = rig.animation_data
        ad.action = act = bpy.data.actions.new("Step")
        root = rig.pose.bones["c_root"]
        for name, step in [("Other", -.14), (rig.name, .2)]:
            ad.action_slot = slot = act.slots.new("OBJECT", name)
            root.location.x = 0.
            root.keyframe_insert("location", frame=1)
            root.location.x = step
            root.keyframe_insert("location", frame=12)
        expected = bl._pose_positions(rig, "UNITY", [1, 5, 12])
        track = ad.nla_tracks.new()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "step.fbx")
            for solo in (False, True):
                with self.subTest(solo=solo):
                    ad.use_nla = track.is_solo = solo
                    ctx.scene.frame_set(1)
                    export.export(ctx, rig, "UNITY", path)
                    self.assertEqual((ad.action, ad.action_slot, ad.use_nla, track.is_solo), (act, slot, solo, solo))
                    self.assertEqual(len(ad.nla_tracks), 1)
                    result = bl._reimport(path, expected)
                    self.assertEqual(result["clips"], 1)
                    self.assertLess(result["pose_error_mm"], .1)
            track.is_solo = False
            track.mute = True
            track.strips.new("Step", 1, act).action_slot = slot
            path = str(Path(folder) / "step.glb")
            export.export(ctx, rig, "GODOT", path)
            self.assertTrue(track.mute)
            self.assertEqual((ad.action, ad.action_slot), (act, slot))
            result = bl._reimport(path, bl._pose_positions(rig, "GODOT", [1, 5, 12]))
            self.assertEqual(result["clips"], 1)
            self.assertLess(result["pose_error_mm"], .1)
