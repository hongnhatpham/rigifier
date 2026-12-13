"""Check coverage where the artist cut away skin inside the clothes."""

from pathlib import Path
import unittest

import bpy
from mathutils import Vector
import numpy as np

from dev import DATA
from rigifier import motion, pipeline, skin


def rim(body):
    me = body.data
    me.calc_loop_triangles()
    triangles = np.empty((len(me.loop_triangles), 3), np.int32)
    me.loop_triangles.foreach_get("vertices", triangles.ravel())
    return skin.borders(len(me.vertices), triangles)


def separation(context, inner, outer, rows, signed=False):
    dg = context.evaluated_depsgraph_get()
    inside, outside = inner.evaluated_get(dg), outer.evaluated_get(dg)
    inverse = outside.matrix_world.inverted_safe()
    distances = []
    for p in skin._original_verts(inside)[rows]:
        point = Vector(p)
        local = inverse @ point
        hit, near, normal, _ = outside.closest_point_on_mesh(local)
        if not hit:
            raise AssertionError(f"No surface on {outer.name}")
        distance = (outside.matrix_world @ near - point).length
        distances.append(-distance if signed and normal.dot(local - near) < 0 else distance)
    return np.asarray(distances)


class TestClothing(unittest.TestCase):
    def test_coverage_after_moving_pins(self):
        bpy.ops.wm.open_mainfile(filepath=str(Path(DATA) / "tnc/tnc_solo.blend"), load_ui=False)
        ctx = bpy.context
        meshes = [o for o in ctx.scene.objects if o.type == "MESH" and o.visible_get()]
        rig, _ = pipeline.rig_character(ctx, meshes, review=True)
        h = rig["rf_height"]
        rig.data.use_mirror_x = False
        bones = rig.data.edit_bones
        for side, sign in (("L", 1), ("R", -1)):
            shoulder = bones["upperarm." + side]
            delta = Vector((sign * .094 * h, shoulder.head.y, .762 * h)) - shoulder.head
            shoulder.head += delta
            bones["forearm." + side].head += .46 * delta
            bones["thigh." + side].head.z = .5 * h
            bones["shin." + side].head.z = .27 * h
        pipeline.apply_joints(ctx, rig)
        body = bpy.data.objects["tnc"]
        shirt = bpy.data.objects["tnc_tank_top"]
        shorts = bpy.data.objects["tnc_shorts"]
        belt = bpy.data.objects["tnc_belt"]
        z = skin._original_verts(body)[:, 2] / h
        cut = rim(body) & (z > .64) & (z < .78)
        waist = rim(shorts) & (skin._original_verts(shorts)[:, 2] > .5 * h)
        self.assertTrue(cut.any())
        self.assertTrue(waist.any())
        try:
            motion.hold(ctx, rig, "rest")
            chest = separation(ctx, body, shirt, cut)
            waistband = separation(ctx, shorts, belt, waist)
            for pose in motion.TEST_POSES:
                with self.subTest(pose=pose):
                    motion.hold(ctx, rig, pose)
                    clearance = separation(ctx, body, shirt, cut, signed=True)
                    self.assertLess((abs(clearance) - chest).max(), .004 * h)
                    self.assertLess(clearance.max(), .00025 * h)
                    self.assertLess((separation(ctx, shorts, belt, waist) - waistband).max(), .004 * h)
        finally:
            motion.stop(ctx, rig)
