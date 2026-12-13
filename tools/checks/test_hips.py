"""The bottom of the shorts is a knee landmark, even with a second leg surface inside."""

from pathlib import Path
import unittest

import bpy
import numpy as np

from dev import DATA
from rigifier import detect


class TestHipPlacement(unittest.TestCase):
    def test_shorts(self):
        for name in ("tnc_solo", "tnc_full", "tnc_bk", "tnc_gen"):
            bpy.ops.wm.open_mainfile(filepath=str(Path(DATA) / "tnc" / (name + ".blend")), load_ui=False)
            meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.visible_get()]
            V, T = detect.gather(meshes, bpy.context.evaluated_depsgraph_get())
            variants = [V]
            if name == "tnc_solo":
                variants.append(V * [-.1, .1, .1] + [3, -2, 7])
            for points in variants:
                with self.subTest(character=name, height=np.ptp(points[:, 2])):
                    joints, _ = detect.detect(points, T, fingers=False)
                    floor = points[:, 2].min()
                    height = np.ptp(points[:, 2])
                    for side in ("L", "R"):
                        hip = (joints[f"hip.{side}"][2] - floor) / height
                        knee = (joints[f"knee.{side}"][2] - floor) / height
                        self.assertTrue(.45 < hip < .54, hip)
                        self.assertTrue(.23 < knee < .31, knee)
