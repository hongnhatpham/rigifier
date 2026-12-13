"""Check coverage where the artist cut away skin inside the clothes."""

from math import radians
from pathlib import Path
import unittest

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from dev import DATA
from rigifier import fit, motion, pipeline, skin


def triangles_of(body):
    me = body.data
    me.calc_loop_triangles()
    triangles = np.empty((len(me.loop_triangles), 3), np.int32)
    me.loop_triangles.foreach_get("vertices", triangles.ravel())
    return triangles


def rim(body):
    return skin.borders(len(body.data.vertices), triangles_of(body))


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
    def test_legs_clear_gown(self):
        from evals.rig import measure, nudge

        ctx = bpy.context
        meshes, answer, _ = measure.load_artist(str(Path(DATA) / "new/oga_bartender.blend"))
        rig, _ = pipeline.rig_character(ctx, meshes)
        h = rig["rf_height"]
        body, = meshes
        points, faces = skin._original_verts(body), triangles_of(body)
        welded, tri, inv, valid = skin.weld(points, faces, 1e-4 * h, only=skin.borders(len(points), faces))
        parts = skin._groups(len(welded), fit._edges(tri[valid]))[inv]
        # This character's dress joins the torso. Both shins and shoes are separate islands.
        dress = parts == np.bincount(parts).argmax()
        z = (points[:, 2] - points[:, 2].min()) / h
        cloth = faces[(dress & (z < .55))[faces].all(1)]
        legs = faces[(~dress & (z < .4))[faces].all(1)]
        self.assertTrue(len(cloth) and len(legs))
        for edited in (False, True):
            if edited:
                trials = nudge._trials(rig, {"height": h, "answer": answer}, {"trials": ["artist"]})
                nudge._apply(rig, dict(trials)["artist"], h)
            drivers = [fc.driver for fc in rig.animation_data.drivers if "skirt_" in fc.data_path]
            self.assertTrue(drivers and all(d.is_simple_expression for d in drivers))

            def check(pose):
                with self.subTest(edited=edited, pose=pose):
                    obj = body.evaluated_get(ctx.evaluated_depsgraph_get())
                    verts = skin._original_verts(obj).tolist()
                    skirt = BVHTree.FromPolygons(verts, cloth.tolist(), all_triangles=True)
                    feet = BVHTree.FromPolygons(verts, legs.tolist(), all_triangles=True)
                    self.assertEqual(len(skirt.overlap(feet)), 0)

            try:
                for pose in ("sit", "twist", "squat", "step"):
                    motion.hold(ctx, rig, pose)
                    check(pose)
                for label, left, right, spread in (
                        ("stride", (33, 18), (-19, 55), 10),
                        ("heel up", (18, 110), (0, 0), 0),
                        ("wide seat", (85, 111), (91, 105), 18)):
                    for side, angles, sign in (("L", left, -1), ("R", right, 1)):
                        name = "thigh." + side
                        lift = motion._local(rig, name, (1, 0, 0), -radians(angles[0]))
                        sideward = motion._local(rig, name, (0, 1, 0), sign * radians(spread))
                        knee = motion._local(rig, "shin." + side, (1, 0, 0), radians(angles[1]))
                        rig.pose.bones["c_thigh_fk." + side].matrix_basis = (sideward @ lift).to_matrix().to_4x4()
                        rig.pose.bones["c_shin_fk." + side].matrix_basis = knee.to_matrix().to_4x4()
                    rig.update_tag()
                    ctx.view_layer.update()
                    check(label)
            finally:
                motion.stop(ctx, rig)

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
