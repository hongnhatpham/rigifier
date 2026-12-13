"""Place hips at the body's joints, including long shorts and articulated legs."""

from pathlib import Path
import unittest

import bmesh
import bpy
from mathutils import Matrix
import numpy as np

from dev import DATA
from rigifier import detect, hinges, pipeline


class TestHipPlacement(unittest.TestCase):
    def test_articulated_legs(self):
        mesh = bmesh.new()
        for x in (-.085, .085):
            for z in (.51, .29):
                bmesh.ops.create_icosphere(mesh, subdivisions=2, radius=.04,
                                           matrix=Matrix.Translation((x, 0, z)))
            for z, length in ((.40, .18), (.135, .27)):
                bmesh.ops.create_cube(mesh, size=1, matrix=Matrix.Translation((x, 0, z))
                                      @ Matrix.Diagonal((.034, .034, length, 1)))
        bmesh.ops.create_cube(mesh, size=1, matrix=Matrix.Translation((0, 0, .51))
                              @ Matrix.Diagonal((.13, .03, .03, 1)))
        bmesh.ops.triangulate(mesh, faces=list(mesh.faces))
        mesh.verts.index_update()
        vertices = np.array([v.co[:] for v in mesh.verts])
        triangles = np.array([[v.index for v in f.verts] for f in mesh.faces])
        mesh.free()
        pieces = detect._components(len(vertices), triangles)
        for scale, offset in ((1, 0), (.1, 3)):
            points = vertices * scale + offset
            result = hinges.sockets(points, triangles, pieces, offset, offset + .05 * scale,
                                    offset + .75 * scale, scale)
            self.assertIsNotNone(result)
            joints, mounts, part, _ = result
            self.assertEqual(set(mounts), {"pelvis", "thigh.L", "thigh.R", "shin.L", "shin.R"})
            for side, x in (("L", .085), ("R", -.085)):
                for name, z in (("hip", .51), ("knee", .29)):
                    np.testing.assert_allclose((joints[name + "." + side] - offset) / scale,
                                               [x, 0, z], atol=1e-6)
                for name, z in (("thigh", .40), ("shin", .135)):
                    link = vertices[np.isin(part, mounts[name + "." + side])]
                    self.assertTrue((np.sign(link[:, 0]) == np.sign(x)).all())
                    self.assertLess(link[:, 2].min(), z)
                    self.assertGreater(link[:, 2].max(), z)

        # Four identical balls without a shaft linking one hip and knee are decoration.
        vertices[(vertices[:, 0] > 0) & (vertices[:, 2] > .3) & np.isclose(abs(vertices[:, 1]), .017), 1] += .2
        self.assertIsNone(hinges.sockets(vertices, triangles, pieces, 0, .05, .75, 1))

    def test_rigid_casings_after_edit(self):
        from evals.rig import measure

        meshes, _, _ = measure.load_artist(str(Path(DATA) / "yardstick/BrainStem.glb"))
        ctx = bpy.context
        rig, _ = pipeline.rig_character(ctx, meshes, review=True)
        h = rig["rf_height"]
        knee = rig.data.edit_bones["shin.L"]
        knee.head.z += .02 * h
        adjusted = knee.head.copy()
        pipeline.apply_joints(ctx, rig)
        np.testing.assert_allclose(rig.data.bones["shin.L"].head_local, adjusted, atol=1e-6)
        poses = ("arms_up", "reach", "squat")
        results = measure.deform(rig, meshes, h, poses)
        for pose in poses:
            with self.subTest(pose=pose):
                self.assertEqual(results[pose]["rigid_bent"], 0)
                self.assertEqual(results[pose]["gaps"], 0)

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
