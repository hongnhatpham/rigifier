"""Runs inside Blender for tools/dev.py: build fixtures, rig them, render checks, export.

    blender -b --factory-startup --python tools/bl.py -- <command> <json args>
"""

import json
import math
import os
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Matrix, Vector, Quaternion

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from rigifier import controls, export, motion, pipeline  # noqa: E402


def log(*a):
    print("[bl]", *a, flush=True)


# --- fixtures ----------------------------------------------------------------------------------

BUNDLE_SETS = {
    "male_realistic": "Body Male - Realistic",
    "female_realistic": "Body Female - Realistic",
    "female_stylized": "Body Female - Stylized",
    "male_stylized": "Body Male - Stylized",
    "male_blockout": "Body Male - Primitve (Realistic)",
    "female_blockout": "Body Female - Primitive (Stylized)",
}


def _keep_only(objs):
    keep = set(objs)
    for o in list(bpy.data.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    scene = bpy.context.scene
    for o in keep:
        o.animation_data_clear()
        if o.name not in scene.collection.objects:
            scene.collection.objects.link(o)
        for c in list(o.users_collection):
            if c != scene.collection:
                c.objects.unlink(o)
        o.hide_set(False)
        o.hide_viewport = False
        o.hide_render = False
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    bpy.ops.outliner.orphans_purge(do_recursive=True)


def _centre(objs):
    pts = np.array([o.matrix_world @ Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box])
    lo, hi = pts.min(0), pts.max(0)
    shift = Vector((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    for o in objs:
        if o.parent is None:
            o.location += shift


def fixtures(a):
    out = a["out"]
    os.makedirs(out, exist_ok=True)
    for name, coll in BUNDLE_SETS.items():
        bpy.ops.wm.open_mainfile(filepath=a["bundle"], load_ui=False)
        objs = [o for o in bpy.data.collections[coll].all_objects if o.type == "MESH"]
        _keep_only(objs)
        _centre(objs)
        path = os.path.join(out, name + ".blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        log(name, len(objs), "objects", tuple(round(d, 3) for d in _dims(objs)))
    for name, glb in a.get("glbs", {}).items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=glb)
        objs = [o for o in bpy.data.objects if o.type == "MESH"]
        for o in list(bpy.data.objects):
            if o.type != "MESH":
                if o.type != "EMPTY":
                    bpy.data.objects.remove(o, do_unlink=True)
        for o in objs:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
            for m in list(o.modifiers):
                o.modifiers.remove(m)
            o.vertex_groups.clear()
        for o in list(bpy.data.objects):
            if o.type == "EMPTY":
                bpy.data.objects.remove(o, do_unlink=True)
        _centre(objs)
        path = os.path.join(out, name + ".blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        log(name, len(objs), "objects", tuple(round(d, 3) for d in _dims(objs)))


def _dims(objs):
    pts = np.array([o.matrix_world @ Vector(c) for o in objs if o.type == "MESH" for c in o.bound_box])
    return pts.max(0) - pts.min(0)


# --- rendering ---------------------------------------------------------------------------------


def _bone_viz(rig):
    """Octahedral sticks for the deform bones, as a mesh the renderer can see."""
    V, F = [], []
    for b in rig.data.bones:
        if not b.use_deform:
            continue
        h, t = rig.matrix_world @ b.head_local, rig.matrix_world @ b.tail_local
        d = t - h
        ln = d.length
        if ln < 1e-6:
            continue
        m = b.matrix_local.to_3x3()
        x, z = (rig.matrix_world.to_3x3() @ m.col[0]).normalized(), (rig.matrix_world.to_3x3() @ m.col[2]).normalized()
        r = 0.1 * ln
        mid = h + d * 0.1
        i = len(V)
        V += [h, mid + x * r, mid + z * r, mid - x * r, mid - z * r, t]
        F += [(i, i + 1, i + 2), (i, i + 2, i + 3), (i, i + 3, i + 4), (i, i + 4, i + 1),
              (i + 5, i + 2, i + 1), (i + 5, i + 3, i + 2), (i + 5, i + 4, i + 3), (i + 5, i + 1, i + 4)]
    me = bpy.data.meshes.new("viz")
    me.from_pydata([tuple(v) for v in V], [], F)
    ob = bpy.data.objects.new("viz_bones", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.color = (1.0, 0.25, 0.1, 1.0)
    return ob


def _camera(view, lo, hi, res_long=900):
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
    cam.data.type = "ORTHO"
    c = (lo + hi) / 2
    size = hi - lo
    if view == "front":
        cam.location = (c[0], lo[1] - 10, c[2])
        cam.rotation_euler = (math.pi / 2, 0, 0)
        w, h = size[0], size[2]
    elif view == "side":
        cam.location = (hi[0] + 10, c[1], c[2])
        cam.rotation_euler = (math.pi / 2, 0, math.pi / 2)
        w, h = size[1], size[2]
    elif view == "three":
        d = 12
        cam.location = (c[0] + d * 0.6, c[1] - d * 0.8, c[2] + d * 0.15)
        cam.rotation_euler = (math.radians(82), 0, math.radians(37))
        w, h = max(size[0], size[1]) * 1.1, size[2]
    w, h = max(w, 0.2 * h), h
    cam.data.ortho_scale = max(w, h) * 1.08
    cam.data.clip_end = 100
    scene.render.resolution_x = int(res_long * min(1, w / h) * 1.08) if w < h else res_long
    scene.render.resolution_y = res_long if w < h else int(res_long * h / w * 1.08)


def _render(path, xray=None, transparent=False):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "OBJECT"
    sh.show_xray = xray is not None
    if xray is not None:
        sh.xray_alpha = xray
    scene.render.film_transparent = transparent
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def _load(path):
    img = bpy.data.images.load(path)
    a = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)
    bpy.data.images.remove(img)
    return a


def _save(a, path):
    h, w = a.shape[:2]
    img = bpy.data.images.new("out", w, h, alpha=True)
    img.pixels.foreach_set(a.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def _row(images, pad=8):
    h = max(i.shape[0] for i in images)
    out = []
    for i in images:
        p = np.ones((h, i.shape[1] + pad, 4), np.float32)
        p[h - i.shape[0]:, :i.shape[1]] = i
        out.append(p)
    return np.concatenate(out, 1)


def _over(top, bottom):
    a = top[..., 3:4]
    o = bottom.copy()
    o[..., :3] = top[..., :3] * a + bottom[..., :3] * (1 - a)
    o[..., 3] = 1
    return o


def joint_sheet(rig, meshes, path, tmp):
    viz = _bone_viz(rig)
    for m in meshes:
        m.color = (0.75, 0.75, 0.78, 1)
    pts = np.array([m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box])
    lo, hi = pts.min(0), pts.max(0)
    imgs = []
    for view in ("front", "side"):
        _camera(view, lo, hi)
        viz.hide_render = True
        rig.hide_render = True
        _render(os.path.join(tmp, f"m_{view}.png"), xray=0.45)
        for m in meshes:
            m.hide_render = True
        viz.hide_render = False
        _render(os.path.join(tmp, f"b_{view}.png"), transparent=True)
        for m in meshes:
            m.hide_render = False
        imgs.append(_over(_load(os.path.join(tmp, f"b_{view}.png")), _load(os.path.join(tmp, f"m_{view}.png"))))
    _save(_row(imgs), path)
    bpy.data.objects.remove(viz, do_unlink=True)


def hand_sheet(rig, meshes, path, tmp):
    """Close-up of the left hand seen from the back of the hand, mesh ghosted, bones on top."""
    viz = _bone_viz(rig)
    hand = rig.data.bones["hand.L"]
    mw = rig.matrix_world
    w = mw @ hand.head_local
    tips = [mw @ b.tail_local for b in rig.data.bones if b.use_deform and b.name.endswith("_03.L")]
    far = max(tips, key=lambda p: (p - w).length) if tips else mw @ hand.tail_local
    c = (w + far) / 2
    size = (far - w).length * 1.6 + 0.02
    n = (mw.to_3x3() @ hand.matrix_local.to_3x3().col[2]).normalized()
    imgs = []
    for k, look in enumerate((n, Vector((0, -1, 0)))):
        scene = bpy.context.scene
        cam = scene.camera
        cam.data.type = "ORTHO"
        cam.location = c + look * 3
        cam.rotation_euler = (-look).to_track_quat("-Z", "Y").to_euler()
        cam.data.ortho_scale = size
        scene.render.resolution_x = scene.render.resolution_y = 600
        viz.hide_render = True
        _render(os.path.join(tmp, f"hm{k}.png"), xray=0.5)
        for m in meshes:
            m.hide_render = True
        viz.hide_render = False
        _render(os.path.join(tmp, f"hb{k}.png"), transparent=True)
        for m in meshes:
            m.hide_render = False
        imgs.append(_over(_load(os.path.join(tmp, f"hb{k}.png")), _load(os.path.join(tmp, f"hm{k}.png"))))
    _save(_row(imgs), path)
    bpy.data.objects.remove(viz, do_unlink=True)


def pose_sheet(rig, meshes, path, tmp, view="front"):
    keys, poses = motion.start(bpy.context, rig)
    for m in meshes:
        m.color = (0.75, 0.72, 0.68, 1)
    bpy.context.view_layer.update()
    pts = np.array([m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box])
    lo, hi = pts.min(0), pts.max(0)
    h = hi[2] - lo[2]
    lo2, hi2 = lo - Vector((0.15 * h, 0.15 * h, 0)), hi + Vector((0.15 * h, 0.15 * h, 0.25 * h))
    imgs = []
    for f, kind in zip(keys, poses):
        if kind == "rest" and f != keys[0]:
            continue
        bpy.context.scene.frame_set(f)
        for v in ((view,) if kind != "squat" else (view, "side")):
            _camera(v, lo2, hi2, 700)
            p = os.path.join(tmp, f"pose_{f}_{v}.png")
            _render(p)
            imgs.append(_load(p))
    _save(_row(imgs), path)
    motion.stop(bpy.context, rig)


def closeup_sheet(rig, meshes, path, tmp):
    """Zoomed renders of the joints that break first, each in the pose that stresses it."""
    keys, poses = motion.start(bpy.context, rig)
    frame = dict(zip(poses, keys))
    h = float(rig["rf_height"])
    shots = [("arms_up", "upperarm.L", "front", 0.32), ("arms_up", "upperarm.L", "back", 0.32),
             ("reach", "forearm.L", "three", 0.3), ("reach", "hand.L", "three", 0.16),
             ("squat", "pelvis", "front", 0.36), ("squat", "shin.L", "side", 0.36),
             ("twist", "thigh.L", "three", 0.36)]
    dirs = {"front": Vector((0, -1, 0)), "back": Vector((0, 1, 0)), "side": Vector((1, 0, 0)),
            "three": Vector((0.6, -0.8, 0.15)).normalized()}
    scene = bpy.context.scene
    cam = scene.camera
    imgs = []
    for i, (pose, bone, view, size) in enumerate(shots):
        scene.frame_set(frame[pose])
        bpy.context.view_layer.update()
        c = rig.matrix_world @ rig.pose.bones[bone].head
        d = dirs[view]
        cam.data.type = "ORTHO"
        cam.location = c + d * 5
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        cam.data.ortho_scale = size * h
        scene.render.resolution_x = scene.render.resolution_y = 420
        p = os.path.join(tmp, f"close_{i}.png")
        _render(p)
        imgs.append(_load(p))
    _save(_row(imgs), path)
    motion.stop(bpy.context, rig)


# --- checks ------------------------------------------------------------------------------------


def rest_drift(rig):
    """How far each deform bone's head or tail moves (metres) with no keys at all, with limbs in FK
    and in IK. Distances, not matrix entries: a rotation's entries carry no unit, and on a tiny
    character IK's last 1e-5 rad would read as a jump."""
    out = {}
    for val in (0, 1):
        for limb in ("arm", "leg"):
            controls.set_ik(rig, limb, val)
        bpy.context.view_layer.update()
        worst = 0.0
        name = ""
        for b in rig.data.bones:
            if not b.use_deform:
                continue
            pb = rig.pose.bones[b.name]
            err = max((pb.head - b.head_local).length, (pb.tail - b.tail_local).length)
            if err > worst:
                worst, name = err, b.name
        out["ik" if val else "fk"] = (round(worst, 6), name)
    controls.set_ik(rig, "arm", 0)
    controls.set_ik(rig, "leg", 1)
    bpy.context.view_layer.update()
    return out


def adjust_check(rig):
    """Move both elbows like a user would, rebuild, and measure rest drift; then undo the move."""
    pipeline.edit_joints(bpy.context, rig)
    rig.data.use_mirror_x = False
    for s in ("L", "R"):
        rig.data.edit_bones[f"forearm.{s}"].head += Vector((0, 0.02, -0.01)) * float(rig["rf_height"])
    pipeline.apply_joints(bpy.context, rig)
    drift = rest_drift(rig)
    pipeline.edit_joints(bpy.context, rig)
    rig.data.use_mirror_x = False
    for s in ("L", "R"):
        rig.data.edit_bones[f"forearm.{s}"].head -= Vector((0, 0.02, -0.01)) * float(rig["rf_height"])
    pipeline.apply_joints(bpy.context, rig)
    return drift


def _local(rig, name, axis, angle):
    """A rotation about a world axis, expressed in the bone's own rest frame (a copy of the add-on's,
    so the checks do not depend on code the add-on may change)."""
    R = rig.data.bones[name].matrix_local.to_3x3()
    return Quaternion((R.inverted() @ Vector(axis)).normalized(), angle)


def _clear_pose(rig, keep=()):
    for p in rig.pose.bones:
        if p.name in keep:
            continue
        p.location = Vector()
        p.rotation_quaternion = Quaternion()
        p.rotation_euler = (0, 0, 0)
        p.scale = Vector((1, 1, 1))


def straighten(rig):
    """Adjust Joints as a user who leaves the limbs straight: each knee onto its hip-to-ankle line
    and each elbow onto its shoulder-to-wrist line (as far along as before), then Apply Joints."""
    pipeline.edit_joints(bpy.context, rig)
    rig.data.use_mirror_x = False
    eb = rig.data.edit_bones
    for s in ("L", "R"):
        for upper, lower in (("thigh", "shin"), ("upperarm", "forearm")):
            u, lo = eb[f"{upper}.{s}"], eb[f"{lower}.{s}"]
            a, c = u.head.copy(), lo.tail.copy()
            p = a + (c - a) * ((lo.head - a).dot(c - a) / (c - a).length_squared)
            lo.head = p
            u.tail = p
    pipeline.apply_joints(bpy.context, rig)


def scaled_drift(rig):
    """rest_drift for a rig whose c_root is scaled: each deform bone against its rest position carried
    by c_root (metres in the rig's own space), worst of FK and IK."""
    M = rig.pose.bones["c_root"].matrix @ rig.data.bones["c_root"].matrix_local.inverted()
    worst = 0.0
    for val in (0, 1):
        for limb in ("arm", "leg"):
            controls.set_ik(rig, limb, val)
        bpy.context.view_layer.update()
        for b in rig.data.bones:
            if b.use_deform:
                pb = rig.pose.bones[b.name]
                worst = max(worst, (pb.head - M @ b.head_local).length, (pb.tail - M @ b.tail_local).length)
    controls.set_ik(rig, "arm", 0)
    controls.set_ik(rig, "leg", 1)
    bpy.context.view_layer.update()
    return worst


def bend_check(rig):
    """With the IK targets pulled in (each foot raised a third of the leg, each hand drawn halfway to
    its shoulder), how far each knee goes forward and each elbow back of the line from the limb's
    root to its end, as a share of height: positive is the way the rig's limbs bend (a body's, or
    backwards where the rig says that side's knee or elbow bends back: rf_bend_back)."""
    ctx = bpy.context
    pb, b = rig.pose.bones, rig.data.bones
    h = float(rig["rf_height"])
    _clear_pose(rig)
    controls.set_ik(rig, "arm", 1)
    controls.set_ik(rig, "leg", 1)
    ctx.view_layer.update()
    for s in ("L", "R"):
        leg = b[f"thigh.{s}"].length + b[f"shin.{s}"].length
        m = pb[f"c_foot_ik.{s}"].matrix.copy()
        m.translation += Vector((0, 0, leg / 3))
        pb[f"c_foot_ik.{s}"].matrix = m
        ctx.view_layer.update()
        m = pb[f"c_hand_ik.{s}"].matrix.copy()
        m.translation = m.translation.lerp(pb[f"upperarm.{s}"].head, 0.5)
        pb[f"c_hand_ik.{s}"].matrix = m
        ctx.view_layer.update()
    out = {}
    for s in ("L", "R"):
        for joint, upper, lower, way in (("knee", "thigh", "shin", -1), ("elbow", "upperarm", "forearm", 1)):
            a, c, k = pb[f"{upper}.{s}"].head, pb[f"{lower}.{s}"].tail, pb[f"{upper}.{s}"].tail
            off = k - (a + (c - a) * ((k - a).dot(c - a) / max((c - a).length_squared, 1e-12)))
            back = dict(rig.get("rf_bend_back", {})).get(f"{'leg' if joint == 'knee' else 'arm'}.{s}")  # as the controls decided
            out[f"{joint}.{s}"] = round(way * (-1 if back else 1) * off.y / h, 4)  # positive: the rig's own way
    _clear_pose(rig)
    controls.set_ik(rig, "arm", 0)
    controls.set_ik(rig, "leg", 1)
    ctx.view_layer.update()
    return out


def animator_check(rig, keep=()):
    """Snap IK/FK on posed limbs, switch spaces, roll the foot: report how far things jump (mm).
    `keep`: pose bones it leaves as they are (c_root scaled, for the workflow check)."""
    from rigifier import snap
    ctx = bpy.context
    pb = rig.pose.bones
    h = float(rig["rf_height"])
    mm = lambda a, b: round((a - b).length * 1000, 3)  # noqa: E731
    out = {}
    _clear_pose(rig, keep)
    # Pose FK arms and IK legs away from rest, then snap each way and measure the hand / foot.
    for s, sign in (("L", 1), ("R", -1)):
        pb[f"c_upperarm_fk.{s}"].rotation_quaternion = _local(rig, f"upperarm.{s}", (0, 0, 1), -sign * 0.6)
        pb[f"c_forearm_fk.{s}"].rotation_euler = (-1.0, 0.3, 0)
        pb[f"c_hand_fk.{s}"].rotation_quaternion = _local(rig, f"hand.{s}", (1, 0, 0), 0.4)
        pb[f"c_foot_ik.{s}"].location = (0.05 * h, 0.1 * h, 0.12 * h)
    pb["c_hips"].location = (0, -0.08 * h, 0.03 * h)
    pb["c_spine_02"].rotation_quaternion = _local(rig, "spine_02", (0, 0, 1), 0.4)
    ctx.view_layer.update()
    worst = {}
    switched = []
    for limb, end in (("arm", "hand"), ("leg", "foot")):
        for s in ("L", "R"):
            for to_ik in ((True, False) if limb == "arm" else (False, True)):
                b = f"{end}.{s}"
                ends = lambda p: (p.head.copy(), p.tail.copy(), p.head + p.x_axis * p.length)  # noqa: E731
                before = ends(pb[b])
                snap.snap_limb(ctx, rig, limb, s, to_ik)
                switched.append((pb[f"{'c_hand_ik' if limb == 'arm' else 'c_foot_ik'}.{s}"]["ik"] >= 0.5) == to_ik)
                # How far the hand or foot moves: its head, its tail, and a point off its side, so a
                # turn counts by the distance it carries the bone (a roll about the bone's own axis
                # moves only the side point). A matrix entry has no unit: it read 0.018 "mm" on a
                # 1.7 cm character whose bones moved under 0.001 mm.
                err = max(mm(a, c) for a, c in zip(before, ends(pb[b])))
                key = f"{limb}_{'to_ik' if to_ik else 'to_fk'}"
                worst[key] = max(worst.get(key, 0), err)
    # A leg stretched past its reach (the foot pulled 8% of the leg further), snapped to FK and back:
    # the foot and toe keep their place and size.
    _clear_pose(rig, keep)
    controls.set_ik(rig, "leg", 1)
    ctx.view_layer.update()
    leg = rig.data.bones["thigh.L"].length + rig.data.bones["shin.L"].length
    m = pb["c_foot_ik.L"].matrix.copy()
    m.translation.z -= 0.08 * leg
    pb["c_foot_ik.L"].matrix = m
    ctx.view_layer.update()
    for to_ik in (False, True):
        before = [ends(pb[b]) for b in ("foot.L", "toe.L")]
        snap.snap_limb(ctx, rig, "leg", "L", to_ik)
        after = [ends(pb[b]) for b in ("foot.L", "toe.L")]
        worst[f"leg_stretched_{'to_ik' if to_ik else 'to_fk'}"] = max(mm(a, c) for x, y in zip(before, after)
                                                                      for a, c in zip(x, y))
    # Halfway between IK and FK on that stretched leg, with the FK foot control scaled so the two
    # differ: the foot's size sits halfway between the IK foot's and the FK control's, and takes
    # nothing from the stretched shin. Read as how far that carries the foot's tip (mm).
    pb["c_foot_fk.L"].scale = (1.2, 1.2, 1.2)
    pb["c_foot_ik.L"]["ik"] = 0.5
    rig.update_tag()
    ctx.view_layer.update()
    size = lambda n: sum(pb[n].matrix.to_scale()) / 3  # noqa: E731
    mid = (size("c_foot_fk.L") + size("mch_foot_ik.L")) / 2
    out["blend_scales"] = {"foot": round(size("foot.L"), 5), "fk": round(size("c_foot_fk.L"), 5),
                           "ik": round(size("mch_foot_ik.L"), 5), "shin": round(size("shin.L"), 5)}
    worst["leg_stretched_blend"] = round(abs(size("foot.L") - mid) * rig.data.bones["foot.L"].length * 1000, 3)
    pb["c_foot_fk.L"].scale = (1, 1, 1)
    pb["c_foot_ik.L"]["ik"] = 1.0
    rig.update_tag()
    ctx.view_layer.update()
    out["snap"] = worst
    out["snap_switched"] = all(switched)
    # Space switches keep the control (and so the hand/head) in place.
    sp = {}
    for ctl, val in (("c_hand_ik.L", 2), ("c_hand_ik.L", 3), ("c_foot_ik.R", 1), ("c_head", 1), ("c_upperarm_fk.L", 1)):
        before = pb[ctl].matrix.copy()
        snap.switch_space(ctx, rig, ctl, val)
        switched.append(int(pb[ctl]["space"]) == val)
        sp[f"{ctl}={val}"] = mm(before.translation, pb[ctl].matrix.translation)
    out["space_jump"] = max(sp.values())
    out["space_jumps"] = sp
    out["space_switched"] = all(switched)
    # An IK hand control in Chest space follows the chest; in Root space it stays put when the chest
    # turns. (The control, not the hand: a nearly straight arm cannot always reach it.)
    snap.snap_limb(ctx, rig, "arm", "L", True)
    for val, name in ((2, "chest"), (0, "root")):
        snap.switch_space(ctx, rig, "c_hand_ik.L", val)
        before = pb["c_hand_ik.L"].matrix.translation.copy()
        q = pb["c_spine_03"].rotation_quaternion.copy()
        pb["c_spine_03"].rotation_quaternion = _local(rig, "spine_03", (0, 0, 1), 0.5)
        ctx.view_layer.update()
        out[f"hand_moves_with_{name}_turn_mm"] = mm(before, pb["c_hand_ik.L"].matrix.translation)
        pb["c_spine_03"].rotation_quaternion = q
        ctx.view_layer.update()
    # Foot roll on a planted IK foot.
    _clear_pose(rig, keep)
    for s in ("L", "R"):
        pb[f"c_foot_ik.{s}"]["ik"] = 1.0
    ctx.view_layer.update()
    foot, toe, ctl = pb["foot.L"], pb["toe.L"], pb["c_foot_ik.L"]

    def pts():
        return {"ankle": foot.head.copy(), "ball": toe.head.copy(), "tip": toe.tail.copy()}

    rest = pts()
    roll, moved = {}, {}
    for name, key, val in (("heel_back", "roll", -0.35), ("ball", "roll", 0.3), ("toe_tip", "roll", 1.0),
                           ("bank_out", "bank", 0.3), ("bank_in", "bank", -0.3)):
        ctl["roll"] = 0.0
        ctl["bank"] = 0.0
        ctl[key] = val
        rig.update_tag()
        ctx.view_layer.update()
        now = pts()
        roll[name] = {k: [round(c * 1000, 1) for c in (now[k] - rest[k])] for k in now}
        moved[name] = round((now["ankle"] - rest["ankle"]).length * 1000, 2)
    ctl["roll"] = 0.0
    ctl["bank"] = 0.0
    ctx.view_layer.update()
    out["roll"] = roll
    out["roll_moves_ankle_mm"] = moved  # a roll that drives nothing moves nothing, and slides nothing
    _clear_pose(rig, keep)
    controls.set_ik(rig, "arm", 0)
    controls.set_ik(rig, "leg", 1)
    for c in ("c_hand_ik.L", "c_hand_ik.R", "c_foot_ik.L", "c_foot_ik.R", "c_head", "c_upperarm_fk.L", "c_upperarm_fk.R"):
        pb[c]["space"] = 0
    ctx.view_layer.update()
    out["simple_drivers"] = all(fc.driver.type != "SCRIPTED" or fc.driver.is_simple_expression
                                for fc in rig.animation_data.drivers)
    return out


def web_check(rig, meshes):
    """Webs, in numbers: in each hard test pose, the share of edges stretched past 2.5x their rest
    length (per mille) and the worst stretch. A web is a run of long stretched triangles."""
    ctx = bpy.context
    keys, poses = motion.start(ctx, rig)
    hide = []
    for m in meshes:  # measure the cage: subdivision would only blur the numbers
        for md in m.modifiers:
            if md.type in ("SUBSURF", "MULTIRES") and md.show_viewport:
                md.show_viewport = False
                hide.append(md)

    def edges_and_lengths():
        out = []
        dg = ctx.evaluated_depsgraph_get()
        for m in meshes:
            me = m.evaluated_get(dg).to_mesh()
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            e = np.empty(len(me.edges) * 2, np.int64)
            me.edges.foreach_get("vertices", e)
            e = e.reshape(-1, 2)
            out.append(np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1))
            m.evaluated_get(dg).to_mesh_clear()
        return np.concatenate(out) if out else np.zeros(0)

    ctx.scene.frame_set(keys[0])
    ctx.view_layer.update()
    rest = np.maximum(edges_and_lengths(), 1e-9)
    res = {}
    for f, kind in zip(keys, poses):
        if kind == "rest":
            continue
        ctx.scene.frame_set(f)
        ctx.view_layer.update()
        ratio = edges_and_lengths() / rest
        res[kind] = {"stretched_permille": round(float((ratio > 2.5).mean() * 1000), 2),
                     "worst": round(float(ratio.max()), 1)}
    for md in hide:
        md.show_viewport = True
    motion.stop(ctx, rig)
    return res


def weight_stats(meshes):
    unweighted = 0
    most = 0
    total = 0
    for m in meshes:
        for v in m.data.vertices:
            n = sum(1 for g in v.groups if g.weight > 0)
            total += 1
            most = max(most, n)
            if n == 0:
                unweighted += 1
    return {"vertices": total, "unweighted": unweighted, "max_influences": most}


def rig(a):
    bpy.ops.wm.open_mainfile(filepath=a["fixture"], load_ui=False)
    out = a["out"]
    tmp = os.path.join(out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    from rigifier import skin
    skin.METHOD = a.get("method", "heat")
    t0 = time.time()
    report = {"fixture": os.path.basename(a["fixture"]), "method": skin.METHOD}
    try:
        r, summary = pipeline.rig_character(bpy.context, meshes, fingers=a.get("fingers", True))
    except Exception as e:  # noqa: BLE001
        report["error"] = f"{type(e).__name__}: {e}"
        report["trace"] = traceback.format_exc()
        json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
        log("FAILED", report["error"])
        log(report["trace"])
        return
    report["seconds"] = round(time.time() - t0, 2)
    report["summary"] = summary
    report["drift"] = rest_drift(r)
    report["weights"] = weight_stats(meshes)
    report["bones"] = sum(1 for b in r.data.bones if b.use_deform)
    report["adjust_drift"] = adjust_check(r)
    report["animator"] = animator_check(r)
    report["webs"] = web_check(r, meshes)
    report["joints"] = {b.name: [round(c, 4) for c in b.head_local] for b in r.data.bones if b.use_deform}
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "rigged.blend"))
    if a.get("render", True):
        joint_sheet(r, meshes, os.path.join(out, "joints.png"), tmp)
        hand_sheet(r, meshes, os.path.join(out, "hand.png"), tmp)
        pose_sheet(r, meshes, os.path.join(out, "poses.png"), tmp)
        closeup_sheet(r, meshes, os.path.join(out, "closeups.png"), tmp)
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    log(json.dumps({k: report[k] for k in ("seconds", "drift", "adjust_drift", "weights", "bones")}))
    log("animator", json.dumps(report["animator"]))
    log("webs", json.dumps(report["webs"]))
    for line in summary:
        log("  ", line)


CHECK_FRAMES = range(1, 75)  # every frame of the test motion


STRETCH_FRAME = 80  # past the test motion: the left foot pulled out of the leg's reach


def _key_stretch(rig):
    """Key the rest pose with the left IK foot control past the leg's full reach at STRETCH_FRAME
    (every control held as it was up to frame 75), so the export check sees a stretched leg: engines that drop the deform bones' scale
    (Unity's Humanoid does) would put the ankle where the unstretched leg ends. Returns the stretch
    (thigh length over its rest length, less one) at that frame."""
    ctl = [p for p in rig.pose.bones if p.name.startswith("c_")]

    def key_all(frame):
        for p in ctl:
            p.keyframe_insert("location", frame=frame)
            p.keyframe_insert({"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
                p.rotation_mode, "rotation_euler"), frame=frame)
            p.keyframe_insert("scale", frame=frame)
            if "ik" in p:
                p.keyframe_insert('["ik"]', frame=frame)

    scene = bpy.context.scene
    scene.frame_set(75)
    key_all(75)  # every control held as the clip left it
    # Then the rest pose, the left leg in IK with its foot pulled 8% of the leg past its reach (the
    # clip may end with the legs in FK, where moving the IK foot stretches nothing).
    _clear_pose(rig)
    pb = rig.pose.bones["c_foot_ik.L"]
    pb["ik"] = 1.0
    pb.location = (0.0, 0.0, 0.0)
    rig.update_tag()  # a custom property set from Python: the drivers run on the next update
    bpy.context.view_layer.update()
    leg = rig.data.bones["thigh.L"].length + rig.data.bones["shin.L"].length
    m = pb.matrix.copy()
    m.translation.z -= 0.08 * leg
    pb.matrix = m
    key_all(STRETCH_FRAME)
    scene.frame_set(STRETCH_FRAME)
    t = rig.pose.bones["thigh.L"]
    return round((t.tail - t.head).length / rig.data.bones["thigh.L"].length - 1, 4)


def _stretch_reference(rig, engine):
    """At STRETCH_FRAME: each exported deform bone's world scale (its three values sorted: files may
    turn a bone's axes) and the stretched leg's deformed skin, to compare with what an engine's
    file plays back. Heads are compared every frame already; FBX keeps no bone length, so a tail is
    checked as the next bone's head or, for a leaf, through the skin it moves.

    Evaluated with the same modifier order the exporter writes (for glTF with shape keys, modifiers
    are not applied; otherwise non-Armature modifiers bake at rest before Armature deforms) and
    sampled on the stretched leg so an unrelated glTF 4-weight clamp at the pelvis does not trigger."""
    from rigifier.skeleton import ROLE, engine_name
    folded = ("forearm_twist", "upperarm_swing", "upperarm_twist", "deltoid", "thigh_swing") if engine in ("UNITY", "GODOT") else ()
    bpy.context.scene.frame_set(STRETCH_FRAME)
    bpy.context.view_layer.update()
    scales = {engine_name(b[ROLE], engine): sorted((rig.matrix_world @ rig.pose.bones[b.name].matrix).to_scale())
              for b in rig.data.bones if b.use_deform and not b[ROLE].startswith(folded)}
    meshes = pipeline.skinned_meshes(rig)
    shape_keys = any(m.data.shape_keys for m in meshes)
    saved = []
    try:
        for m in meshes:
            if engine == "GODOT" and shape_keys:
                for md in m.modifiers:
                    if md.type != "ARMATURE" and md.show_viewport:
                        saved.append(("vis", m, md, md.show_viewport))
                        md.show_viewport = False
            else:
                arms = [i for i, md in enumerate(m.modifiers) if md.type == "ARMATURE"]
                if arms and arms[-1] < len(m.modifiers) - 1:
                    idx = arms[-1]
                    saved.append(("move", m, m.modifiers[idx].name, idx))
                    m.modifiers.move(idx, len(m.modifiers) - 1)
        if saved:
            bpy.context.view_layer.update()
        pts = _deformed_points(meshes)
    finally:
        for rec in reversed(saved):
            if rec[0] == "vis":
                rec[2].show_viewport = rec[3]
            else:
                m, mname, idx = rec[1], rec[2], rec[3]
                m.modifiers.move(list(m.modifiers).index(m.modifiers[mname]), idx)
        if saved:
            bpy.context.view_layer.update()
    if len(pts) and "thigh.L" in rig.pose.bones and "shin.L" in rig.pose.bones:
        hip = np.array(rig.matrix_world @ rig.pose.bones["thigh.L"].head)
        ank = np.array(rig.matrix_world @ rig.pose.bones["shin.L"].tail)
        d = ank - hip
        L = float(np.linalg.norm(d))
        if L > 1e-6:
            u = d / L
            rel = pts - hip
            along = rel @ u
            perp = np.linalg.norm(rel - np.outer(along, u), axis=1)
            leg = (along > 0.05 * L) & (along < 1.35 * L) & (perp < 0.5 * L)
            if leg.sum() >= 20:
                pts = pts[leg]
    return {"frame": STRETCH_FRAME, "scales": scales, "points": pts}


def _deformed_points(meshes):
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for m in meshes:
        ev = m.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        mw = np.array(ev.matrix_world)
        out.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
        ev.to_mesh_clear()
    return np.concatenate(out) if out else np.zeros((0, 3))


def _pose_positions(rig, engine, frames=CHECK_FRAMES):
    """World positions of every exported deform bone head at every frame, keyed by engine name.
    Unity and Godot files fold the helper bones (forearm twist, shoulder and hip swing) into their
    neighbours, so those bones are not expected."""
    from rigifier.skeleton import ROLE, engine_name
    folded = ("forearm_twist", "upperarm_swing", "upperarm_twist", "deltoid", "thigh_swing") if engine in ("UNITY", "GODOT") else ()
    out = {}
    for f in frames:
        bpy.context.scene.frame_set(f)
        out[f] = {engine_name(b[ROLE], engine): np.array(rig.matrix_world @ rig.pose.bones[b.name].head)
                  for b in rig.data.bones if b.use_deform and not b[ROLE].startswith(folded)}
    return out


def do_export(a):
    bpy.ops.wm.open_mainfile(filepath=a["blend"], load_ui=False)
    r = next(o for o in bpy.data.objects if pipeline.is_rig(o))
    results = {}
    for engine in a["engines"]:
        want = ref = stretch = None
        if a.get("keyer"):  # the caller keys its own motion and says which frames it fills
            frames = a["keyer"](r)
            act = r.animation_data.action
            act.name = "TestMotion_export"
            act.use_fake_user = True
            stretch = _key_stretch(r)  # and one frame after it with the left leg stretched
            want = _pose_positions(r, engine, list(frames) + [STRETCH_FRAME])
            ref = _stretch_reference(r, engine)
            bpy.context.scene.frame_set(frames[0])
        elif a.get("motion"):
            motion.start(bpy.context, r)
            act = r.animation_data.action
            act.name = "TestMotion_export"
            act.use_fake_user = True
            stretch = _key_stretch(r)  # one frame past the test motion with the left leg stretched
            want = _pose_positions(r, engine, list(CHECK_FRAMES) + [STRETCH_FRAME])
            ref = _stretch_reference(r, engine)
            bpy.context.scene.frame_set(1)
        path = os.path.join(a["out"], f"character_{engine.lower()}{export.EXT[engine]}")
        lines = export.export(bpy.context, r, engine, path)
        if a.get("motion") or a.get("keyer"):  # export() stopped the motion; the export keeps its own copy
            r.animation_data.action = None
        results[engine] = {"lines": lines, "check": _reimport(path, want, ref)}
        if stretch is not None:
            results[engine]["check"]["leg_stretched"] = stretch  # how far frame STRETCH_FRAME lengthens it
        log(engine, json.dumps(results[engine]["check"]))
        for act in list(bpy.data.actions):
            if act.name.startswith("TestMotion_export"):
                bpy.data.actions.remove(act)
    json.dump(results, open(os.path.join(a["out"], "export.json"), "w"), indent=1)


def _reimport(path, want=None, stretched=None):
    """Load an exported file into an empty scene and describe what an engine would see. `stretched`
    (_stretch_reference): the bones' scale and the deformed skin at the stretched frame."""
    keep = bpy.context.window_manager  # noqa: F841
    scene = bpy.data.scenes.new("check")
    old = bpy.context.window.scene if bpy.context.window else None
    src = old or bpy.context.scene
    # The engine plays the clip at the character's own rate: glTF stores seconds, and importing at
    # the new scene's default 24 fps put every pose of a 30 fps character on the wrong frame.
    scene.render.fps, scene.render.fps_base = src.render.fps, src.render.fps_base
    # And in the character's own units: FBX carries the scene's unit scale (a file in centimetres
    # exports at its real size), so read back into a metre scene it came back 100x too big.
    scene.unit_settings.system = src.unit_settings.system
    scene.unit_settings.scale_length = src.unit_settings.scale_length
    if bpy.context.window:
        bpy.context.window.scene = scene
    before = set(bpy.data.objects)
    acts_before = set(bpy.data.actions)
    if path.endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    arms = [o for o in new if o.type == "ARMATURE"]
    info = {"objects": [f"{o.type}:{o.name}" for o in new][:12]}
    if arms:
        a = arms[0]
        info["armature_scale"] = [round(s, 4) for s in a.matrix_world.to_scale()]
        info["bones"] = len(a.data.bones)
        info["roots"] = [b.name for b in a.data.bones if b.parent is None]
        info["sample_names"] = [b.name for b in a.data.bones][:8]
        pts = [a.matrix_world @ b.head_local for b in a.data.bones]
        zs = [p.z for p in pts]
        info["skeleton_height"] = round(max(zs) - min(zs), 4)
    new_acts = [act for act in bpy.data.actions if act not in acts_before]
    info["clips"] = len(new_acts)
    if arms and want:
        a = arms[0]
        ad = a.animation_data or a.animation_data_create()
        if ad.action not in new_acts and new_acts:
            ad.action = new_acts[0]
            if hasattr(ad, "action_slot") and ad.action_slot is None and ad.action.slots:
                ad.action_slot = ad.action.slots[0]
        info["anim"] = ad.action.name if ad.action else None
        info["missing_bones"] = sorted({n for pos in want.values() for n in pos if n not in a.pose.bones})
        worst, where = 0.0, None
        for f, pos in want.items():
            bpy.context.scene.frame_set(f)
            bpy.context.view_layer.update()
            for name, p in pos.items():
                pb = a.pose.bones.get(name)
                if pb is not None:
                    err = float(np.linalg.norm(np.array(a.matrix_world @ pb.head) - p))
                    if err > worst:
                        worst, where = err, [f, name]
        info["pose_error_mm"] = round(worst * scene.unit_settings.scale_length * 1000, 2)  # real millimetres
        info["pose_error_at"] = where  # [frame, bone]
        if stretched:
            from mathutils.kdtree import KDTree
            bpy.context.scene.frame_set(stretched["frame"])
            bpy.context.view_layer.update()
            serr = max((max(abs(x - y) for x, y in zip(sorted((a.matrix_world @ a.pose.bones[n].matrix).to_scale()), s))
                        for n, s in stretched["scales"].items() if n in a.pose.bones), default=None)
            info["stretch_scale_error"] = None if serr is None else round(serr, 5)
            mesh_new = [o for o in new if o.type == "MESH"]
            P = _deformed_points(mesh_new)
            Q = stretched["points"]
            if len(P) and len(Q):
                tree = KDTree(len(P))
                for i, p in enumerate(P):
                    tree.insert(p, i)
                tree.balance()
                step = max(1, len(Q) // 4000)  # a sample of the original's points
                far = max(tree.find(q)[2] for q in Q[::step])
                info["stretch_skin_error_mm"] = round(far * scene.unit_settings.scale_length * 1000, 2)
    meshes = [o for o in new if o.type == "MESH"]
    info["mesh_groups"] = sum(len(m.vertex_groups) for m in meshes)
    info["skinned_meshes"] = sum(1 for m in meshes if any(md.type == "ARMATURE" and md.object for md in m.modifiers)
                                 and len(m.vertex_groups))
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    for act in new_acts:
        bpy.data.actions.remove(act)
    if bpy.context.window and old:
        bpy.context.window.scene = old
    return info


def variants(a):
    """Fixtures made from a rigged one: T pose (arms lifted level), tiny scale, facing +Y."""
    src = a["rigged"]
    for kind in a.get("kinds", ("tpose", "tiny", "backwards", "legs_together")):
        bpy.ops.wm.open_mainfile(filepath=src, load_ui=False)
        r = next(o for o in bpy.data.objects if pipeline.is_rig(o))
        meshes = pipeline.skinned_meshes(r)
        if kind == "legs_together":  # thighs pressed together: where bone heat bleeds leg to leg
            controls.set_ik(r, "leg", 0)
            for s, sign in (("L", 1), ("R", -1)):
                hip = r.data.bones[f"thigh.{s}"].head_local
                ang = math.atan2(abs(hip.x - r.data.bones["pelvis"].head_local.x) * 0.95,
                                 r.data.bones[f"thigh.{s}"].length + r.data.bones[f"shin.{s}"].length)
                r.pose.bones[f"c_thigh_fk.{s}"].rotation_quaternion = motion._local(
                    r, f"thigh.{s}", (0, sign, 0), ang)
            bpy.context.view_layer.update()
        if kind == "arms_down":  # arms hanging close to the hips, elbows a little bent
            for s, sign in (("L", 1), ("R", -1)):
                d = r.data.bones[f"upperarm.{s}"].vector.normalized()
                ang = math.radians(78) - math.asin(-d.z)
                r.pose.bones[f"c_upperarm_fk.{s}"].rotation_quaternion = motion._local(
                    r, f"upperarm.{s}", (0, sign, 0), ang)
                r.pose.bones[f"c_forearm_fk.{s}"].rotation_euler = (-0.25, 0, 0)
            bpy.context.view_layer.update()
        if kind == "bighead":  # chibi proportions: the head (and its eyes) much bigger
            r.pose.bones["c_head"].scale = (1.7, 1.7, 1.7)
            bpy.context.view_layer.update()
        if kind == "tpose":
            for s, sign in (("L", 1), ("R", -1)):
                d = r.data.bones[f"upperarm.{s}"].vector.normalized()
                ang = math.asin(-d.z)
                r.pose.bones[f"c_upperarm_fk.{s}"].rotation_quaternion = motion._local(
                    r, f"upperarm.{s}", (0, -sign, 0), ang)
            bpy.context.view_layer.update()
        # The answer for joint checks: where the source rig's deform bones sit in this pose.
        bpy.context.view_layer.update()
        answer = {b["rf_role"]: list(r.matrix_world @ r.pose.bones[b.name].head)
                  for b in r.data.bones if b.use_deform and "rf_role" in b}
        dg = bpy.context.evaluated_depsgraph_get()
        for m in meshes:
            baked = kind in ("tpose", "legs_together", "arms_down", "bighead")
            me = bpy.data.meshes.new_from_object(m.evaluated_get(dg)) if baked else m.data.copy()
            mw = m.matrix_world.copy()
            m.parent = None
            m.matrix_world = mw
            for mod in list(m.modifiers):
                if mod.type == "ARMATURE":
                    m.modifiers.remove(mod)
            if baked:
                for mod in list(m.modifiers):
                    m.modifiers.remove(mod)
            m.data = me
            m.vertex_groups.clear()
        bpy.data.objects.remove(r, do_unlink=True)
        for o in list(bpy.data.objects):
            if o.name.startswith("WGT-"):
                bpy.data.objects.remove(o, do_unlink=True)
        if kind == "tiny":
            for m in meshes:
                m.matrix_world = Matrix.Scale(0.01, 4) @ m.matrix_world
        if kind == "backwards":
            for m in meshes:
                m.matrix_world = Matrix.Translation((3, 2, 0)) @ Matrix.Rotation(math.pi, 4, "Z") @ m.matrix_world
        if kind == "tiny":
            answer = {k: list(Matrix.Scale(0.01, 4) @ Vector(v)) for k, v in answer.items()}
        if kind == "backwards":  # the answer turns and moves with the character
            T = Matrix.Translation((3, 2, 0)) @ Matrix.Rotation(math.pi, 4, "Z")
            answer = {k: list(T @ Vector(v)) for k, v in answer.items()}
        if answer:
            bpy.context.scene["rf_answer"] = json.dumps(answer)
        name = a["name"] + "_" + kind
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(a["out"], name + ".blend"))
        log(name)


def _tail_mesh(lo, hi):
    """A tapered tail from the lower back, out and down: a test part the body lacks."""
    import bmesh
    h = hi[2] - lo[2]
    bm = bmesh.new()
    ring = 10
    pts = []
    for i in range(13):
        t = i / 12
        c = Vector((0, hi[1] * 0.55 + t * 0.5 * h, lo[2] + 0.5 * h - t * 0.12 * h + 0.1 * h * t * t))
        r = 0.035 * h * (1 - 0.8 * t)
        pts.append([bm.verts.new(c + Vector((r * math.cos(a), 0, r * math.sin(a))))
                    for a in np.linspace(0, 2 * math.pi, ring, endpoint=False)])
    for a, b in zip(pts, pts[1:]):
        for j in range(ring):
            bm.faces.new((a[j], a[(j + 1) % ring], b[(j + 1) % ring], b[j]))
    bm.faces.new(pts[-1][::-1])
    bm.faces.new(pts[0])
    me = bpy.data.meshes.new("tail")
    bm.to_mesh(me)
    ob = bpy.data.objects.new("tail", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob, None


def parts_check(a):
    """Add parts by 3D cursor: ears on the goblin, a tail on a human. Render joints and curl."""
    out = a["out"]
    tmp = os.path.join(out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    results = {}
    for name, fixture in (("tail", a["human"]), ("ears", a["goblin"])):
        bpy.ops.wm.open_mainfile(filepath=fixture, load_ui=False)
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        pts = np.array([m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box])
        lo, hi = pts.min(0), pts.max(0)
        if name == "tail":
            tail, _ = _tail_mesh(lo, hi)
            meshes.append(tail)
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        r, _ = pipeline.rig_character(bpy.context, meshes)
        V = np.concatenate([np.array([m.matrix_world @ v.co for v in m.data.vertices]) for m in meshes])
        if name == "tail":
            tv = np.array([tail.matrix_world @ v.co for v in tail.data.vertices])
            tip = tv[np.argmax(tv[:, 1])]
        else:  # the goblin's left ear tip: outermost point high on the head
            hz = r.data.bones["head"].head_local.z
            cand = V[V[:, 2] > hz]
            tip = cand[np.argmax(cand[:, 0])]
        t0 = time.time()
        lines = pipeline.add_part(bpy.context, r, tip)
        plan = __import__("rigifier.parts", fromlist=["load"]).load(r)
        results[name] = {"lines": lines, "seconds": round(time.time() - t0, 2),
                         "parts": [(p["name"], p["side"], p["parent"], len(p["joints"]) - 1) for p in plan],
                         "drift": rest_drift(r), "weights": weight_stats(meshes)}
        log(name, json.dumps({k: v for k, v in results[name].items() if k != "lines"}))
        joint_sheet(r, meshes, os.path.join(out, f"part_{name}_joints.png"), tmp)
        first = [p for p in r.pose.bones if p.get("curl") is not None]
        for p in first:
            p["curl"] = 1.2 if name == "tail" else -0.9
        r.update_tag()
        bpy.context.view_layer.update()
        _camera("side" if name == "tail" else "front", lo - Vector((0.3, 0.3, 0)) * (hi[2] - lo[2]),
                hi + Vector((0.3, 0.3, 0.1)) * (hi[2] - lo[2]), 700)
        _render(os.path.join(out, f"part_{name}_curl.png"))
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, f"part_{name}.blend"))
    json.dump(results, open(os.path.join(out, "parts.json"), "w"), indent=1)


def workflow_check(a):
    """Everyday student workflows the council found broken in 0.2, each checked by its outcome."""
    from rigifier import export as rexport
    out = {}
    bpy.ops.wm.open_mainfile(filepath=a["fixture"], load_ui=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    floor = bpy.data.objects.new("floor", bpy.data.meshes.new("floor"))
    floor.data.from_pydata([(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)], [], [(0, 1, 2, 3)])
    bpy.context.scene.collection.objects.link(floor)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    # 1. Nothing selected: the floor is not taken for part of the character.
    picked = pipeline.character_meshes(bpy.context)
    out["floor_skipped"] = floor not in picked
    r, _ = pipeline.rig_character(bpy.context, picked)
    body = max(meshes, key=lambda m: len(m.data.vertices))
    # 2. Re-rig with the rig active rigs only its own meshes.
    bpy.context.view_layer.objects.active = r
    out["rerig_takes_own_meshes"] = set(pipeline.character_meshes(bpy.context)) == set(pipeline.skinned_meshes(r))
    # 2b. Re-skin with nothing moved keeps the skin exactly: the first skin read the meshes before
    # parenting them to the rig and every Re-skin after, 1e-7 m apart, which flipped brain_stem's
    # choices on the edge (72 points to another bone). This body had no choice on that edge, so here
    # it guards the rule; out/partB's parity check showed brain_stem itself.
    def weights():
        return [{g.group: round(g.weight, 6) for g in v.groups} for v in body.data.vertices]

    first = weights()
    pipeline.reskin(bpy.context, r)
    bpy.context.view_layer.objects.active = r
    again = weights()
    out["reskin_keeps_skin"] = first == again
    # 3. A user bone with a constraint, a locked weight group: both survive a re-rig.
    bpy.ops.object.mode_set(mode="EDIT")
    eb = r.data.edit_bones.new("prop_socket")
    eb.head = r.data.edit_bones["hand.R"].tail
    eb.tail = eb.head + Vector((0, -0.1, 0))
    eb.parent = r.data.edit_bones["hand.R"]
    bpy.ops.object.mode_set(mode="OBJECT")
    con = r.pose.bones["prop_socket"].constraints.new("COPY_LOCATION")
    con.name = "user_con"
    head = body.vertex_groups["head"]
    head.lock_weight = True
    before = {v.index: g.weight for v in body.data.vertices for g in v.groups if g.group == head.index}
    # 4. Move the rig (and with it the character), then re-rig: bones must stay on the body.
    r.location = (1.5, 0.7, 0.2)
    bpy.context.view_layer.update()
    rest = {b.name: b.head_local.copy() for b in r.data.bones if b.use_deform}
    pipeline.rig_character(bpy.context, pipeline.skinned_meshes(r))
    moved = max((r.data.bones[n].head_local - p).length for n, p in rest.items() if n in r.data.bones)
    out["rerig_after_move_mm"] = round(moved * 1000, 2)
    out["user_constraint_kept"] = "user_con" in r.pose.bones["prop_socket"].constraints
    head = body.vertex_groups["head"]
    after = {v.index: g.weight for v in body.data.vertices for g in v.groups if g.group == head.index}
    out["locked_group_kept"] = head.lock_weight and max(
        (abs(after.get(i, 0) - w) for i, w in before.items()), default=0) < 0.002
    # 4b. A space switch mid-animation must not make the hand drift on the frames before it.
    from rigifier import snap as rsnap
    scene = bpy.context.scene
    scene.tool_settings.use_keyframe_insert_auto = True
    rsnap.snap_limb(bpy.context, r, "arm", "L", True)
    hand = r.pose.bones["c_hand_ik.L"]
    for f, dz in ((1, 0.0), (20, 0.15)):
        scene.frame_set(f)
        hand.location = (0, 0, dz)
        hand.keyframe_insert("location", frame=f)
    seen = {}
    for f in (10, 19):
        scene.frame_set(f)
        seen[f] = (r.matrix_world @ r.pose.bones["hand.L"].head).copy()
    scene.frame_set(20)
    rsnap.switch_space(bpy.context, r, "c_hand_ik.L", 2)
    drift = 0.0
    for f in (10, 19):
        scene.frame_set(f)
        drift = max(drift, ((r.matrix_world @ r.pose.bones["hand.L"].head) - seen[f]).length)
    out["space_switch_drift_mm"] = round(drift * 1000, 3)
    scene.tool_settings.use_keyframe_insert_auto = False
    test_act = r.animation_data.action
    r.animation_data.action = None
    bpy.data.actions.remove(test_act)  # the check's own keys are not a clip to export
    motion._clear_pose(r)
    # 5. Two characters in one file: each export holds only its own clips.
    motion.start(bpy.context, r)
    mine = r.animation_data.action
    mine.name = "mine_walk"
    mine.use_fake_user = True
    other = r.copy()
    other.data = r.data.copy()
    bpy.context.scene.collection.objects.link(other)
    other.animation_data.action = mine.copy()
    other.animation_data.action.name = "other_dance"
    r.animation_data.action = mine
    clips = [act.name for act in rexport.rig_actions(r)]
    out["export_own_clips_only"] = clips == ["mine_walk"]
    path = os.path.join(a["out"], "two_rigs.glb")

    def groups():
        return {n: rexport._group(body, n) for n in ("forearm.L", "forearm_twist.L")}

    before_groups = groups()
    rexport.export(bpy.context, r, "GODOT", path)  # Godot folds twist bones for the file only
    after_groups = groups()
    out["twist_weights_restored"] = all(
        set(before_groups[n]) == set(after_groups[n])
        and max((abs(before_groups[n][i] - after_groups[n][i]) for i in before_groups[n]), default=0) < 1e-4
        for n in before_groups) and bool(before_groups["forearm_twist.L"])
    import json as _json
    import struct
    with open(path, "rb") as f:
        f.read(12)
        n, _ = struct.unpack("<II", f.read(8))
        anims = [x["name"] for x in _json.loads(f.read(n)).get("animations", [])]
    out["glb_clips"] = anims
    out["active_action_restored"] = r.animation_data.action == mine
    # A stored clip keyed on the other character stays out, even with matching bone names.
    stored = other.animation_data.action
    other.animation_data.action = None
    stored.use_fake_user = True
    for slot in stored.slots:  # as if keyed on the other character (it was copied from this one)
        slot.name_display = other.name
    out["others_stored_clip_excluded"] = stored.name not in [x.name for x in rexport.rig_actions(r)]
    # Unreal export renames this rig to "Armature"; an unrelated "Armature" gets its name back.
    other.name = "Armature"
    rexport.export(bpy.context, r, "UNREAL", os.path.join(a["out"], "ue.fbx"))
    out["other_armature_name_restored"] = other.name == "Armature"
    # A selection that mixes two characters stops with a message and removes nobody's rig.
    other_mesh = body.copy()
    other_mesh.data = body.data.copy()
    bpy.context.scene.collection.objects.link(other_mesh)
    for md in other_mesh.modifiers:
        if md.type == "ARMATURE":
            md.object = other
    try:
        pipeline.rig_character(bpy.context, [body, other_mesh])
        out["mixed_selection_refused"] = False
    except RuntimeError:
        out["mixed_selection_refused"] = True
    out["both_rigs_intact"] = pipeline.rig_of(body) == r and pipeline.rig_of(other_mesh) == other
    # 6. Moving an elbow and a wrist in Edit Joints keeps the twist helper on the forearm's wrist half.
    pipeline.edit_joints(bpy.context, r)
    r.data.use_mirror_x = False
    H = float(r["rf_height"])
    ed = r.data.edit_bones
    ed["forearm.L"].head += Vector((0, 0.03, -0.02)) * H  # drags the connected upper arm's tail
    ed["hand.L"].head += Vector((0, -0.02, 0.01)) * H  # drags the connected forearm's tail
    pipeline.apply_joints(bpy.context, r)
    fa, tw = r.data.bones["forearm.L"], r.data.bones["forearm_twist.L"]
    off = max((tw.head_local - (fa.head_local + fa.tail_local) / 2).length, (tw.tail_local - fa.tail_local).length)
    out["twist_follows_elbow_mm"] = round(off * 1000, 3)
    out["twist_follows_elbow"] = off < 1e-4 * H
    ua, ut = r.data.bones["upperarm.L"], r.data.bones["upperarm_twist.L"]
    off = max((ut.head_local - ua.head_local).length, (ut.tail_local - (ua.head_local + ua.tail_local) / 2).length)
    out["upperarm_twist_follows_elbow_mm"] = round(off * 1000, 3)
    out["upperarm_twist_follows_elbow"] = off < 1e-4 * H
    # 7. Legs and arms left straight in Adjust Joints: the IK still folds knees forward and elbows
    # back, and the controls hold (rest, snaps, space switch, the foot rolled onto its toe tip).
    straighten(r)
    bends = bend_check(r)
    an = animator_check(r)
    tol = 0.1 * H  # mm: 0.1 mm per metre of height
    drift = max(v[0] for v in rest_drift(r).values()) * 1000
    tip = max(abs(c) for c in an["roll"]["toe_tip"]["tip"])
    out["straight_limbs_bends"] = bends
    out["straight_limbs_bend_right"] = min(bends.values()) > 0.02
    out["straight_limbs_controls_mm"] = {"drift": round(drift, 4), "snap": max(an["snap"].values()),
                                         "space": an["space_jump"], "toe_tip": tip}
    out["straight_limbs_controls_hold"] = (drift < tol and max(an["snap"].values()) < tol and an["space_jump"] < tol
                                          and tip < 0.5 * H and an["snap_switched"] and an["space_switched"])
    # 8. Scaled 2x, by c_root (how animators resize a character) and by the rig object: the rest pose
    # holds, the snaps hold and the foot rolls on its pivots. The IK limbs measure their reach as a
    # ratio (controls.build's rulers); measured in rig units they were the wrong length at rest.
    for what, k in (("c_root", 2.0), ("object", 1.0)):  # k: how much the pose's units grow
        _clear_pose(r)
        if what == "c_root":
            r.pose.bones["c_root"].scale = (2, 2, 2)
        else:
            r.scale = (2, 2, 2)
        bpy.context.view_layer.update()
        drift = scaled_drift(r) * 1000
        an = animator_check(r, keep=("c_root",))
        tol = 0.1 * H * k  # 0.1 mm per metre of the body's height in the pose's own units
        tip = max(abs(c) for c in an["roll"]["toe_tip"]["tip"])
        out[f"scaled_{what}_mm"] = {"drift": round(drift, 4), "snap": max(an["snap"].values()),
                                     "space": an["space_jump"], "toe_tip": tip}
        out[f"scaled_{what}_holds"] = (drift < tol and max(an["snap"].values()) < tol and an["space_jump"] < tol
                                       and tip < 0.5 * H * k and an["snap_switched"] and an["space_switched"])
        r.pose.bones["c_root"].scale = (1, 1, 1)
        r.scale = (1, 1, 1)
        bpy.context.view_layer.update()
    # 9. A constraint the user added to an IK control survives Apply Joints and Re-rig (only
    # Rigifier's own constraints, named "rf ...", are rebuilt).
    con = r.pose.bones["c_foot_ik.L"].constraints.new("LIMIT_LOCATION")
    con.name = "user_floor"
    pipeline.edit_joints(bpy.context, r)
    pipeline.apply_joints(bpy.context, r)
    kept_apply = "user_floor" in r.pose.bones["c_foot_ik.L"].constraints
    pipeline.rig_character(bpy.context, pipeline.skinned_meshes(r))
    out["user_control_constraint_kept"] = kept_apply and "user_floor" in r.pose.bones["c_foot_ik.L"].constraints
    if "user_floor" in r.pose.bones["c_foot_ik.L"].constraints:
        r.pose.bones["c_foot_ik.L"].constraints.remove(r.pose.bones["c_foot_ik.L"].constraints["user_floor"])
    # 10. Knees repinned 11 degrees backwards by accident still bend forward (the rig decided its
    # knees bend forward when first built); ticking Knees Bend Back and applying bends them back.
    def knees_back_by(deg):
        pipeline.edit_joints(bpy.context, r)
        r.data.use_mirror_x = False
        ed = r.data.edit_bones
        for s in ("L", "R"):
            th, sh = ed[f"thigh.{s}"], ed[f"shin.{s}"]
            a, c = th.head.copy(), sh.tail.copy()
            k = a + (c - a) * 0.5  # the knee on the hip-ankle line, then pushed back
            k.y += math.tan(math.radians(deg / 2)) * (c - a).length / 2
            sh.head = k
            th.tail = k
        pipeline.apply_joints(bpy.context, r)
        return bend_check(r)

    accidental = knees_back_by(11)
    r["rf_knees_back"] = True
    meant = knees_back_by(11)
    r["rf_knees_back"] = False
    pipeline.edit_joints(bpy.context, r)
    pipeline.apply_joints(bpy.context, r)
    out["knees_kept_forward"] = {k: v for k, v in accidental.items() if k.startswith("knee")}
    out["knee_repinned_back_stays_forward"] = min(accidental["knee.L"], accidental["knee.R"]) > 0.02
    out["knees_bend_back_when_ticked"] = min(meant["knee.L"], meant["knee.R"]) > 0.02  # positive: the rig's own way
    # 11. A mesh parented to another armature's bone (and deformed by it), then Rig Character: it
    # leaves that armature where it stands, keeps one working Armature modifier (this rig's), and
    # the old armature turning no longer moves it.
    old_arm = bpy.data.armatures.new("old_rig")
    old = bpy.data.objects.new("old_rig", old_arm)
    bpy.context.scene.collection.objects.link(old)
    bpy.context.view_layer.objects.active = old
    bpy.ops.object.mode_set(mode="EDIT")
    b = old_arm.edit_bones.new("bone")
    b.head, b.tail = Vector((0, 0, 0)), Vector((0, 0, 0.2 * H))
    bpy.ops.object.mode_set(mode="OBJECT")
    mw = body.matrix_world.copy()
    body.parent, body.parent_type, body.parent_bone = old, "BONE", "bone"
    body.matrix_world = mw
    md = body.modifiers.new("old_skin", "ARMATURE")
    md.object = old
    bpy.context.view_layer.update()
    before = _deformed_points([body])
    pipeline.rig_character(bpy.context, pipeline.skinned_meshes(r))
    bpy.context.view_layer.update()
    rest = _deformed_points([body])
    old.pose.bones["bone"].rotation_mode = "XYZ"
    old.pose.bones["bone"].rotation_euler = (0.5, 0, 0)
    bpy.context.view_layer.update()
    turned = _deformed_points([body])
    working = [m for m in body.modifiers if m.type == "ARMATURE" and m.show_viewport]
    out["other_armature_moved_mm"] = round(float(np.abs(turned - rest).max()) * 1000, 4)
    out["other_armature_left"] = (body.parent == r and len(working) == 1 and working[0].object == r
                                  and float(np.abs(rest - before).max()) < 1e-4 * H
                                  and float(np.abs(turned - rest).max()) < 1e-4 * H
                                  and max(v[0] for v in rest_drift(r).values()) < 1e-4 * H)
    old.pose.bones["bone"].rotation_euler = (0, 0, 0)
    # 12. A mesh under an Empty that hangs from the old armature: it leaves that chain too, and the
    # old armature turning moves it 0 mm.
    empty = bpy.data.objects.new("holder", None)
    bpy.context.scene.collection.objects.link(empty)
    empty.parent = old
    mw = body.matrix_world.copy()
    body.parent = empty
    body.matrix_world = mw
    bpy.context.view_layer.update()
    pipeline.rig_character(bpy.context, pipeline.skinned_meshes(r))
    bpy.context.view_layer.update()
    rest = _deformed_points([body])
    old.rotation_euler = (0.4, 0.3, 0)
    bpy.context.view_layer.update()
    moved = float(np.abs(_deformed_points([body]) - rest).max())
    out["under_empty_moved_mm"] = round(moved * 1000, 4)
    out["under_empty_left"] = body.parent == r and moved < 1e-4 * H
    old.rotation_euler = (0, 0, 0)
    bpy.context.view_layer.update()
    # 13. Skinning that finds nothing to skin puts back what it took: a faceless mesh on the old
    # armature's bone keeps that parent, its place and its Armature modifier.
    me = bpy.data.meshes.new("points")
    me.from_pydata([(0, 0, 0.5 * H), (0.1 * H, 0, 0.5 * H)], [], [])
    pts = bpy.data.objects.new("points", me)
    bpy.context.scene.collection.objects.link(pts)
    pts.parent, pts.parent_type, pts.parent_bone = old, "BONE", "bone"
    pm = pts.modifiers.new("old_skin", "ARMATURE")
    pm.object = old
    bpy.context.view_layer.update()
    before_mw = pts.matrix_world.copy()
    from rigifier import skin as rskin
    try:
        rskin.skin(bpy.context, r, [pts])
        refused = False
    except RuntimeError:
        refused = True
    bpy.context.view_layer.update()
    out["nothing_to_skin_restores"] = (refused and pts.parent == old and pts.parent_type == "BONE"
                                       and pts.parent_bone == "bone" and pm.show_viewport and pm.show_render
                                       and max(abs(x - y) for r1, r2 in zip(pts.matrix_world, before_mw)
                                               for x, y in zip(r1, r2)) < 1e-6)
    # 14. Each side follows its own rest bend at a first build (an asymmetric character: one knee
    # bent back, the other not), and Re-rig Character decides afresh.
    pipeline.edit_joints(bpy.context, r)
    r.data.use_mirror_x = False
    ed = r.data.edit_bones
    th, sh = ed["thigh.L"], ed["shin.L"]
    a0, c0 = th.head.copy(), sh.tail.copy()
    k = a0 + (c0 - a0) * 0.5
    k.y += math.tan(math.radians(25)) * (c0 - a0).length / 2  # the left knee about 50 degrees back
    sh.head = k
    th.tail = k
    pipeline.forget_bends(r)  # as at a first build: nothing decided yet
    pipeline.apply_joints(bpy.context, r)
    sides = {k: bool(v) for k, v in dict(r.get("rf_bend_back", {})).items()}
    bends = bend_check(r)
    out["asymmetric_sides"] = sides
    out["asymmetric_each_own_way"] = (sides.get("leg.L") is True and sides.get("leg.R") is False
                                      and min(bends["knee.L"], bends["knee.R"]) > 0.02
                                      and not r["rf_knees_back"])
    r["rf_bend_back"] = {"leg.L": True, "leg.R": True, "arm.L": True, "arm.R": True}  # an old mesh's decisions
    r["rf_knees_back"] = r["rf_knees_back_built"] = True
    pipeline.rig_character(bpy.context, pipeline.skinned_meshes(r))
    sides = {k: bool(v) for k, v in dict(r.get("rf_bend_back", {})).items()}
    out["rerig_decides_afresh"] = not any(sides.values()) and not r["rf_knees_back"] and min(bend_check(r).values()) > 0.02
    # 15. The rig itself hangs under another armature: Re-skin leaves a mesh already on the rig as it
    # is (parent, parent inverse, place); the walk up its parents stops at the rig.
    home = r.matrix_world.copy()
    r.location = (0.3 * H, 0.1 * H, 0.0)  # moved since the mesh was parented (it follows, as a child)
    bpy.context.view_layer.update()
    mw = r.matrix_world.copy()
    r.parent = old
    r.matrix_world = mw
    bpy.context.view_layer.update()
    keep = (body.parent, body.matrix_parent_inverse.copy(), body.matrix_world.copy())
    pipeline.reskin(bpy.context, r)
    bpy.context.view_layer.objects.active = r
    bpy.context.view_layer.update()
    same = lambda A, B: max(abs(x - y) for r1, r2 in zip(A, B) for x, y in zip(r1, r2)) < 1e-7  # noqa: E731
    out["rig_under_armature_reskin_keeps"] = (body.parent == keep[0] == r and same(body.matrix_parent_inverse, keep[1])
                                              and same(body.matrix_world, keep[2]))
    r.parent = None
    r.matrix_world = home
    log("workflow", json.dumps(out))
    json.dump(out, open(os.path.join(a["out"], "workflow.json"), "w"), indent=1)


def _artist_weights(meshes, arm):
    """Per mesh: vertices x artist bones weight matrix, plus the artist bone list."""
    bones = [b.name for b in arm.data.bones if b.use_deform] or [b.name for b in arm.data.bones]
    col = {n: j for j, n in enumerate(bones)}
    out = {}
    for m in meshes:
        W = np.zeros((len(m.data.vertices), len(bones)))
        gi = {g.index: col.get(g.name) for g in m.vertex_groups}
        for v in m.data.vertices:
            for g in v.groups:
                j = gi.get(g.group)
                if j is not None:
                    W[v.index, j] = g.weight
        s = W.sum(1, keepdims=True)
        out[m.name] = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
    return bones, out


def _hops(arm, bones):
    """Bone-to-bone distance in the artist hierarchy (number of parent/child steps)."""
    idx = {n: i for i, n in enumerate(bones)}
    n = len(bones)
    adj = [[] for _ in range(n)]
    for b in arm.data.bones:
        if b.name in idx and b.parent is not None:
            p = b.parent
            while p is not None and p.name not in idx:
                p = p.parent
            if p is not None:
                adj[idx[b.name]].append(idx[p.name])
                adj[idx[p.name]].append(idx[b.name])
    H = np.full((n, n), 99, int)
    for s0 in range(n):
        H[s0, s0] = 0
        frontier = [s0]
        while frontier:
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if H[s0, v] == 99:
                        H[s0, v] = H[s0, u] + 1
                        nxt.append(v)
            frontier = nxt
    return H


def yardstick(a):
    """Score Rigifier's weights against an artist's: import a rigged character, keep its weights as
    the answer, strip its rig, rig it with each method, compare per vertex."""
    from rigifier import skin as rskin
    results = {}
    for method in a["methods"]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=a["fbx"]) if a["fbx"].lower().endswith(".fbx") else             bpy.ops.import_scene.gltf(filepath=a["fbx"])
        arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        meshes = [o for o in bpy.data.objects if o.type == "MESH" and any(md.type == "ARMATURE" for md in o.modifiers)]
        if not arms or not meshes:
            log("no rigged mesh in", a["fbx"])
            return
        art = arms[0]
        if art.animation_data:
            art.animation_data.action = None
        for pbn in art.pose.bones:
            pbn.matrix_basis.identity()
        bpy.context.view_layer.update()
        bones, Wart = _artist_weights(meshes, art)
        mw = art.matrix_world
        aseg = [(np.array(mw @ art.data.bones[n].head_local), np.array(mw @ art.data.bones[n].tail_local)) for n in bones]
        H = _hops(art, bones)
        # Strip the artist rig: meshes keep their rest shape and lose the answer.
        for m in meshes:
            mwm = m.matrix_world.copy()
            m.parent = None
            m.matrix_world = mwm
            for md in list(m.modifiers):
                if md.type == "ARMATURE":
                    m.modifiers.remove(md)
            m.vertex_groups.clear()
        for o in list(bpy.data.objects):
            if o.type not in ("MESH",):
                bpy.data.objects.remove(o, do_unlink=True)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        rskin.METHOD = method
        t0 = time.time()
        r, _ = pipeline.rig_character(bpy.context, meshes)
        secs = time.time() - t0
        # Each of our bones stands for the artist bone nearest its middle.
        ours = [b.name for b in r.data.bones if b.use_deform and b.get("rf_role") != "root"]
        rmw = r.matrix_world
        def seg_dist(p, h, t):
            d = t - h
            return np.linalg.norm(p - (h + np.clip((p - h) @ d / max(d @ d, 1e-12), 0, 1) * d))

        to_art = {}
        for n in ours:
            b = r.data.bones[n]
            mid = np.array(rmw @ ((b.head_local + b.tail_local) / 2))
            to_art[n] = int(np.argmin([seg_dist(mid, h, t) for h, t in aseg]))
        err, match, bleed, nv = 0.0, 0, 0, 0
        for m in meshes:
            W = np.zeros((len(m.data.vertices), len(bones)))
            gi = {g.index: g.name for g in m.vertex_groups}
            for v in m.data.vertices:
                for g in v.groups:
                    nm = gi[g.group]
                    if nm in to_art:
                        W[v.index, to_art[nm]] += g.weight
            s = W.sum(1, keepdims=True)
            W = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
            A = Wart[m.name]
            ok = A.sum(1) > 0
            err += 0.5 * np.abs(W[ok] - A[ok]).sum()
            match += int((W[ok].argmax(1) == A[ok].argmax(1)).sum())
            dom = A[ok].argmax(1)
            far = H[dom] >= 2
            bleed += int(((W[ok] >= 0.05) & far).any(1).sum())
            nv += int(ok.sum())
        results[method] = {"seconds": round(secs, 1), "dominant_match": round(match / max(nv, 1), 3),
                           "weight_error": round(err / max(nv, 1), 3), "bleed": round(bleed / max(nv, 1), 4),
                           "vertices": nv, "artist_bones": len(bones), "our_bones": len(ours)}
        log("yardstick", os.path.basename(a["fbx"]), method, json.dumps(results[method]))
    return results


JOINT_OF = {"upperarm": "shoulder", "forearm": "elbow", "hand": "wrist", "thigh": "hip", "shin": "knee",
            "foot": "ankle", "toe": "ball", "clavicle": "clavicle", "head": "head", "neck": "neck", "pelvis": "hips"}


def joints_check(a):
    """Detect joints on a fixture whose answer is known (scene['rf_answer']) and report the error of
    each joint as a share of the character's height."""
    from rigifier import detect
    out = {}
    for fx in a["fixtures"]:
        bpy.ops.wm.open_mainfile(filepath=fx, load_ui=False)
        ans = bpy.context.scene.get("rf_answer")
        if not ans:
            continue
        ans = json.loads(ans)
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        V, T = detect.gather(meshes, bpy.context.evaluated_depsgraph_get())
        try:
            J, info = detect.detect(V, T)
        except Exception as e:  # noqa: BLE001
            out[os.path.basename(fx)] = {"error": str(e)}
            continue
        H = info["height"]
        errs = {}
        for role, p in ans.items():
            base, _, side = role.partition(".")
            jn = JOINT_OF.get(base)
            if jn is None:
                continue
            key = f"{jn}.{side}" if side else jn
            if jn in ("hip", "knee"):  # a Rigifier rig posed the variants: their hips and knees are its guess
                continue                # (unscored in evals/rig too, 2026-11-10)
            if key in J:
                errs[key] = round(float(np.linalg.norm(np.array(J[key]) - np.array(p))) / H, 4)
        worst = sorted(errs.items(), key=lambda kv: -kv[1])[:4]
        out[os.path.basename(fx)] = {"mean": round(float(np.mean(list(errs.values()))), 4), "worst": worst}
        log("joints", os.path.basename(fx), json.dumps(out[os.path.basename(fx)]))
    return out


# --- orientation -------------------------------------------------------------------------------
# Copies of a suite character turned, laid down and edited; Rig Character's turning steps
# (pipeline.orient, no skinning) must stand each one up head first, facing -Y, its left on +X.

def _axis(v):
    """'+X', '-Z', ...: the world axis a direction runs along most."""
    k = int(np.argmax(np.abs(v)))
    return ("+" if v[k] > 0 else "-") + "XYZ"[k]


def _snap(v):
    out = np.zeros(3)
    k = int(np.argmax(np.abs(v)))
    out[k] = np.sign(v[k])
    return out


def _body_frame(answer):
    """The character's own axes from its true joints, snapped to world axes: columns its left, its
    back and its up. Without joints to say otherwise it stands as built, facing -Y."""
    P = {k: np.array(v, float) for k, v in (answer or {}).items()}

    def mean(kinds):
        pts = [p for k, p in P.items() if k.split(".")[0] in kinds]
        return np.mean(pts, 0) if pts else None

    top = mean(("shoulder",))
    top = top if top is not None else mean(("elbow", "wrist"))
    bottom = mean(("hip", "knee", "ankle"))
    pairs = [P[f"{j}.L"] - P[f"{j}.R"] for j in ("shoulder", "hip", "elbow", "knee", "wrist", "ankle")
             if f"{j}.L" in P and f"{j}.R" in P]
    if top is None or bottom is None or not pairs:
        return np.eye(3)
    up = _snap(top - bottom)
    left = np.mean(pairs, 0)
    left = _snap(left - (left @ up) * up)
    return np.column_stack([left, np.cross(up, left), up])


def _lying(head, front):
    """A standing body (facing -Y) laid down: its head toward `head`, its front toward `front`."""
    up, front = np.array(head, float), np.array(front, float)
    return np.column_stack([np.cross(up, front), -front, up])


TURNS = [(f"turn{d}", np.array(Matrix.Rotation(math.radians(d), 3, "Z"))) for d in (0, 90, 180, 270)]
LYING = [(f"{fn}_head{hn}", _lying(h, f)) for f, fn in (((0, 0, 1), "on_back"), ((0, 0, -1), "on_front"))
         for h, hn in (((1, 0, 0), "+X"), ((-1, 0, 0), "-X"), ((0, 1, 0), "+Y"), ((0, -1, 0), "-Y"))]


def _suite_character(a):
    """A suite character as evals/rig/measure.py hands it to Rig Character: an artist's rig stripped
    (its joints kept as the answer), drivers that read the rig gone, deformers engines skip off.
    Returns (meshes, answer)."""
    sys.path.insert(0, os.path.join(REPO, "evals", "rig"))
    import measure
    if a.get("artist"):
        _, answer, _ = measure.load_artist(a["source"], a.get("props"), a.get("upright_x", 0.0))
    else:
        bpy.ops.wm.open_mainfile(filepath=a["source"], load_ui=False)
        answer = measure.answer_from_variant()
    bpy.context.scene.pop("rf_answer", None)
    for o in bpy.data.objects:
        ad = o.animation_data
        for fc in list(ad.drivers) if ad else ():
            if fc.data_path in ("hide_viewport", "hide_render") or fc.data_path.endswith(
                    (".show_viewport", ".show_render")):
                ad.drivers.remove(fc)
    for coll in (bpy.data.armatures, bpy.data.actions):
        for item in list(coll):
            coll.remove(item)
    for o in bpy.data.objects:
        if o.type == "MESH":
            for md in o.modifiers:
                if md.type in measure.DEFORMERS:
                    md.show_viewport = False
    # Saved and reopened as measure.py does: removed objects otherwise linger in the view layer
    # (the import's selection on the props stayed, and Rig Character took only the selection).
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "character.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    return _candidates(), answer


def _candidates():
    """What Rig Character takes with nothing selected."""
    for o in bpy.context.view_layer.objects:
        if o is not None:
            o.select_set(False)
    bpy.context.view_layer.objects.active = None
    return pipeline.character_meshes(bpy.context)


def _round(x):
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 3)
    return x.item() if isinstance(x, np.generic) else x


def _rest_points(meshes):
    """World points of the meshes with every face showing (no Armature, no Build)."""
    from rigifier import detect
    off = [m for o in meshes for m in o.modifiers if m.type in ("ARMATURE", "BUILD") and m.show_viewport]
    for m in off:
        m.show_viewport = False
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        return detect.gather(meshes, dg)
    finally:
        for m in off:
            m.show_viewport = True


ORIENT_LOG = []  # every copy's result and what detect saw, for out/orient/NAME.json


def _run_copies(name, meshes, copies, B, head_only=False):
    """Place each copy (R turns the character as it is now), run pipeline.orient, check where it
    ended up against B (its own axes as it is now: columns left, back, up), put it back."""
    from rigifier import detect
    P, _ = _rest_points(meshes)
    c, floor = (P.min(0) + P.max(0)) / 2, float(P[:, 2].min())
    roots = [o for o in meshes if o.parent not in meshes]
    base = {o: o.matrix_world.copy() for o in roots}
    bad = 0
    for label, R in copies:
        lift = floor - float(((P - c) @ R.T + c)[:, 2].min())
        M = (Matrix.Translation(Vector(c) + Vector((0, 0, lift))) @ Matrix(R.tolist()).to_4x4()
             @ Matrix.Translation(-Vector(c)))
        for o in roots:
            o.matrix_world = M @ base[o]
        bpy.context.view_layer.update()
        objs = _candidates()
        detect.DEBUG.clear()
        detect.DEBUG["on"] = True
        t0 = time.time()
        err, notes = None, []
        try:
            *_, info, notes = pipeline.orient(bpy.context, objs)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        root = roots[0]
        O = np.array((root.matrix_world @ (M @ base[root]).inverted()).to_3x3())
        F = O @ R @ B
        stands = _axis(F[:, 2]) == "+Z"
        faces = _axis(-F[:, 1])
        ok = err is None and stands and (head_only or faces == "-Y")
        what = ("" if ok else err or (f"stood on its head toward {_axis(F[:, 2])}" if _axis(F[:, 2]) == "-Z" else
                                      f"lies with its head toward {_axis(F[:, 2])}" if not stands else
                                      f"faces {faces}, not -Y"))
        said = "; ".join(n.lstrip("! ") for n in notes)
        diag = _round({k: v for k, v in detect.DEBUG.items()
                       if k in ("lying", "lying_shape", "sideways", "facing", "toes_x")})
        brief = {k: ({kk: vv for kk, vv in v.items() if kk not in ("w", "centre")} if isinstance(v, dict) else v)
                 for k, v in diag.items()}  # the width profiles stay in the json
        log("orient", "PASS" if ok else "FAIL", name, label + (" (head only)" if head_only else ""),
            f"{time.time() - t0:.1f}s", what, f"[{said}]" if said else "", "" if ok else json.dumps(brief))
        ORIENT_LOG.append({"body": name, "copy": label, "ok": ok, "what": what, "notes": notes,
                           "was": {"front": _axis(-(R @ B)[:, 1]), "up": _axis((R @ B)[:, 2])}, **diag})
        bad += not ok
        for o in roots:
            o.matrix_world = base[o]
        bpy.context.view_layer.update()
    return bad


def _bake(meshes):
    """Every mesh as its evaluated shape in world space, no modifiers or parents: ready to edit."""
    dg = bpy.context.evaluated_depsgraph_get()
    got = {o: (bpy.data.meshes.new_from_object(o.evaluated_get(dg)), o.matrix_world.copy()) for o in meshes}
    for o, (me, mw) in got.items():
        o.parent = None
        o.modifiers.clear()
        me.transform(mw)
        o.data = me
        o.matrix_world = Matrix.Identity(4)
    bpy.context.view_layer.update()


def _coords(o):
    co = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _set_coords(o, co):
    o.data.vertices.foreach_set("co", np.ascontiguousarray(co, np.float64).ravel())
    o.data.update()


def _chain_dist(P, pts):
    out = np.full(len(P), np.inf)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip((P - a) @ ab / max(float(ab @ ab), 1e-12), 0, 1)
        out = np.minimum(out, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return out


def _new_object(name, verts, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def _box(name, lo, hi):
    v = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return _new_object(name, v, f)


def _tube(name, centre, r0, r1, z0, z1, n=24, caps=True):
    """A cylinder or cone along Z: radii (x, y) r0 at z0 and r1 at z1."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = lambda r, z: [(centre[0] + r[0] * math.cos(t), centre[1] + r[1] * math.sin(t), z) for t in a]  # noqa: E731
    v = ring(r0, z0) + ring(r1, z1)
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    if caps:
        f += [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    return _new_object(name, v, f)


def _variant(kind, meshes, J, H, floor):
    """Edit the standing character (facing -Y): returns an undo function."""
    if kind == "arm_up":  # its left arm raised straight up, turned about the shoulder
        arm = [J[f"{k}.L"] for k in ("shoulder", "elbow", "wrist", "hand_end")]
        others = [[J[k] for k in ("hips", "spine1", "spine2", "spine3", "neck", "head", "head_top")],
                  [J["neck"], J["clavicle.L"], J["shoulder.L"]], [J["neck"], J["clavicle.R"], J["shoulder.R"]]]
        others += [[J[f"{k}.{s}"] for k in ("hip", "knee", "ankle", "toe")] for s in "LR"]
        others += [[J[f"{k}.R"] for k in ("shoulder", "elbow", "wrist", "hand_end")]]
        s = arm[0]
        d = (arm[-1] - s) / np.linalg.norm(arm[-1] - s)
        axis = np.cross(d, (0, 0, 1))
        R = np.array(Matrix.Rotation(math.acos(float(np.clip(d[2], -1, 1))), 3, Vector(axis).normalized()))
        kept = {}
        for o in meshes:
            co = _coords(o)
            near = _chain_dist(co, arm)
            m = (near < np.min([_chain_dist(co, ch) for ch in others], axis=0)) & ((co - s) @ d > 0)
            if m.any():
                kept[o] = co.copy()
                co[m] = (co[m] - s) @ R.T + s
                _set_coords(o, co)
        return lambda: [_set_coords(o, co) for o, co in kept.items()]
    if kind == "big_head":  # a chibi: the head 0.38 of the height
        top = max(float(_coords(o)[:, 2].max()) for o in meshes)
        anchor = J["head"]
        h0 = top - anchor[2]
        k = 0.38 * (top - floor - h0) / (0.62 * h0)
        kept = {}
        for o in meshes:
            co = _coords(o)
            kept[o] = co.copy()
            m = co[:, 2] > anchor[2]
            co[m] = anchor + k * (co[m] - anchor)
            _set_coords(o, co)
        return lambda: [_set_coords(o, co) for o, co in kept.items()]
    if kind in ("shield", "staff", "gown"):
        if kind == "shield":  # a big flat shield beside the right hand, face on
            h = 0.5 * (J["wrist.R"] + J["hand_end.R"])
            o = _box("shield", (h[0] - 0.2 * H, h[1] - 0.05 * H, h[2] - 0.17 * H),
                     (h[0] - 0.02 * H, h[1] - 0.03 * H, h[2] + 0.17 * H))
        elif kind == "staff":  # a staff through the left hand, standing on the floor
            h = 0.5 * (J["wrist.L"] + J["hand_end.L"])
            o = _tube("staff", h, (0.012 * H,) * 2, (0.012 * H,) * 2, floor, floor + 1.1 * H, n=12)
        else:  # a floor-length gown flaring from the hips
            hips = J["hips"]
            r0 = (abs(J["hip.L"][0] - hips[0]) + 0.07 * H, 0.09 * H)
            o = _tube("gown", hips, r0, (0.2 * H, 0.2 * H), hips[2], floor + 0.003 * H, caps=False)
        return lambda: bpy.data.objects.remove(o, do_unlink=True)
    if kind == "build":  # a Build modifier on the body: at frame 1 it shows no faces
        body = max(meshes, key=lambda o: len(o.data.vertices))
        md = body.modifiers.new("build", "BUILD")
        md.frame_start, md.frame_duration = 1, 100
        bpy.context.scene.frame_set(1)
        return lambda: body.modifiers.remove(md)
    raise ValueError(kind)


VARIANT_COPIES = {"arm_up": TURNS, "shield": TURNS, "staff": TURNS, "build": TURNS[:2], "gown": LYING,
                  "big_head": TURNS + LYING}


def orient_check(a):
    """The orientation test for one suite character (see tools/dev.py orient)."""
    from rigifier import detect
    name = a["name"]
    meshes, answer = _suite_character(a)
    B = _body_frame(answer)
    if a.get("frame") and not answer:  # no joints: how the test spec says it lies in its file
        axis = {f"{s}{k}": v * np.eye(3)[i] for i, k in enumerate("XYZ") for s, v in (("+", 1), ("-", -1))}
        left, up = axis[a["frame"]["left"]], axis[a["frame"]["up"]]
        B = np.column_stack([left, np.cross(up, left), up])
    N = B.T  # turns the character as loaded to stand facing -Y
    copies = ([("as_is", np.eye(3))] if not np.allclose(B, np.eye(3)) else []) + [
        (label, C @ N) for label, C in TURNS + LYING]
    bad = _run_copies(name, meshes, copies, B)
    total = len(copies)
    if a.get("variants"):
        # Stand it as it should, bake it, find its joints, then edit it.
        P, _ = _rest_points(meshes)
        c, floor = (P.min(0) + P.max(0)) / 2, float(P[:, 2].min())
        lift = floor - float(((P - c) @ N.T + c)[:, 2].min())
        M = (Matrix.Translation(Vector(c) + Vector((0, 0, lift))) @ Matrix(N.tolist()).to_4x4()
             @ Matrix.Translation(-Vector(c)))
        for o in meshes:
            if o.parent not in meshes:
                o.matrix_world = M @ o.matrix_world
        bpy.context.view_layer.update()
        _bake(meshes)
        V, T = _rest_points(meshes)
        J, info = detect.detect(V, T)
        H, floor = info["height"], float(V[:, 2].min())
        for kind in a["variants"]:
            undo = _variant(kind, meshes, J, H, floor)
            bpy.context.view_layer.update()
            group = _candidates()
            if a.get("shots"):  # the edited body, front and side, to see the edit is what it says
                lo, hi = (np.array(v) for v in pipeline._box(group[0]))
                for o in group[1:]:
                    l2, h2 = pipeline._box(o)
                    lo, hi = np.minimum(lo, l2), np.maximum(hi, h2)
                os.makedirs(a["shots"], exist_ok=True)
                views = []
                for view in ("front", "side"):
                    _camera(view, lo, hi, 500)
                    p = os.path.join(a["shots"], f"_{name}+{kind}_{view}.png")
                    _render(p)
                    views.append(_load(p))
                    os.remove(p)
                _save(_row(views), os.path.join(a["shots"], f"{name}+{kind}.png"))
            n = _run_copies(f"{name}+{kind}", group, VARIANT_COPIES[kind], np.eye(3), head_only=kind == "gown")
            bad += n
            total += len(VARIANT_COPIES[kind])
            undo()
            bpy.context.view_layer.update()
    if a.get("out"):
        os.makedirs(a["out"], exist_ok=True)
        json.dump(ORIENT_LOG, open(os.path.join(a["out"], f"{name}.json"), "w"), indent=0)
    log("orient", "TOTAL", name, total - bad, total)


COMMANDS = {"joints": joints_check, "yardstick": yardstick, "workflow": workflow_check, "fixtures": fixtures, "rig": rig, "export": do_export, "variants": variants, "parts": parts_check,
            "orient": orient_check}


def _shoulder(a):
    sys.path[:0] = [os.path.join(REPO, "tools"), os.path.join(REPO, "evals", "rig")]
    import bl_shoulder
    bl_shoulder.shoulder(a)


COMMANDS["shoulder"] = _shoulder

if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    cmd, args = argv[0], json.loads(argv[1]) if len(argv) > 1 else {}
    try:
        COMMANDS[cmd](args)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
