"""Shoulder close-ups for tools/dev.py `shoulder`: pose both arms through the moves that stress the
shoulder (raised, reaching, IK pulls, the upper arm rolled), render the left shoulder from the
front, back and above, and measure what the shoulder did.

Rows of shoulder.png, top to bottom, are SHOULDER_POSES; columns are front, back, above.
"""

import json
import math
import os

import bpy
import numpy as np
from mathutils import Quaternion, Vector

import bl

SHOULDER_POSES = ("rest", "arms_up", "reach", "side_45", "side_120", "ik_up", "ik_forward", "ik_across",
                  "roll_in_60", "roll_out_60")
VIEWS = {"front": Vector((0, -1, 0)), "back": Vector((0, 1, 0)), "above": Vector((0, -0.25, 1)).normalized()}


def _aim_fk(rig, s, want):
    """Turn the FK upper arm (shortest way, no roll) so it points along rig-space `want`."""
    p = rig.pose.bones[f"c_upperarm_fk.{s}"]
    bpy.context.view_layer.update()
    m = p.matrix.copy()
    q = m.col[1].xyz.normalized().rotation_difference(Vector(want).normalized())
    t = m.translation.copy()
    m = q.to_matrix().to_4x4() @ m
    m.translation = t
    p.matrix = m


def _ik_to(rig, s, point):
    p = rig.pose.bones[f"c_hand_ik.{s}"]
    p["ik"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    m = p.matrix.copy()
    m.translation = point
    p.matrix = m


def set_pose(rig, kind):
    """Pose both arms (mirrored). Test poses from measure.py are used as they stand there."""
    import measure
    if kind in ("rest", "arms_up", "reach"):
        measure.apply_pose(rig, kind)
        if "mch_clavicle_auto.L" in rig.pose.bones:  # the automatic shoulder lifts it, not a hand turn
            for s in "LR":
                rig.pose.bones[f"c_clavicle.{s}"].rotation_quaternion = Quaternion()
            rig.update_tag()
            bpy.context.view_layer.update()
        return
    measure.apply_pose(rig, "rest")
    bones = rig.data.bones
    for s, sign in (("L", 1), ("R", -1)):
        sh = bones[f"upperarm.{s}"].head_local
        reach = bones[f"upperarm.{s}"].length + bones[f"forearm.{s}"].length
        if kind.startswith("side_"):  # raised in the body's side plane, 0 hanging, 90 level
            a = math.radians(int(kind[5:]))
            _aim_fk(rig, s, (sign * math.sin(a), 0, -math.cos(a)))
        elif kind.startswith("roll_"):  # about the upper arm's own axis, from its rest pose
            ang = math.radians(60) * (1 if kind.startswith("roll_out") else -1) * sign
            rig.pose.bones[f"c_upperarm_fk.{s}"].rotation_quaternion = Quaternion((0, 1, 0), ang)
        else:
            d = {"ik_up": (0.25 * sign, -0.05, 1.0), "ik_forward": (0.1 * sign, -1.0, 0.0),
                 "ik_across": (-0.55 * sign, -0.75, -0.35)}[kind]
            _ik_to(rig, s, sh + Vector(d).normalized() * reach * 0.9)
        rig.update_tag()
        bpy.context.view_layer.update()


def _points(meshes):
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for m in meshes:
        e = m.evaluated_get(dg)
        co = np.empty(len(e.data.vertices) * 3)
        e.data.vertices.foreach_get("co", co)
        mw = np.array(m.matrix_world)
        out.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
    return out


def _edges(m):
    e = np.empty(len(m.data.edges) * 2, int)
    m.data.edges.foreach_get("vertices", e)
    return e.reshape(-1, 2)


def measure_shoulder(rig, meshes, rest_pts, kind, h):
    """What the left shoulder did: clavicle tail and elbow moves (share of height), skin stretch
    around the shoulder, and for the rolls how much of the roll the cap took."""
    pb, bones = rig.pose.bones, rig.data.bones
    mw = rig.matrix_world
    s = "L"
    out = {}
    ct0, ct = mw @ bones[f"clavicle.{s}"].tail_local, mw @ pb[f"clavicle.{s}"].tail
    el0, el = mw @ bones[f"upperarm.{s}"].tail_local, mw @ pb[f"upperarm.{s}"].tail
    q = (pb[f"clavicle.{s}"].matrix.to_3x3() @ bones[f"clavicle.{s}"].matrix_local.to_3x3().inverted())
    out["clavicle_deg"] = math.degrees(q.to_quaternion().angle)
    out["shoulder_rise"] = (ct.z - ct0.z) / h
    out["shoulder_forward"] = -(ct.y - ct0.y) / h
    out["elbow_rise"] = (el.z - el0.z) / h
    out["elbow_forward"] = -(el.y - el0.y) / h
    sh0 = np.array(mw @ bones[f"upperarm.{s}"].head_local)
    pts = _points(meshes)
    ratios = []
    for m, P0, P in zip(meshes, rest_pts, pts):
        if len(P0) != len(P) or not len(m.data.edges):
            continue
        E = _edges(m)
        near = (np.linalg.norm(P0[E[:, 0]] - sh0, axis=1) < 0.12 * h) & (P0[E[:, 0], 0] > 0)
        E = E[near]
        l0 = np.linalg.norm(P0[E[:, 0]] - P0[E[:, 1]], axis=1)
        ok = l0 > 1e-6
        ratios.append(np.linalg.norm(P[E[ok, 0]] - P[E[ok, 1]], axis=1) / l0[ok])
    if ratios:
        r = np.concatenate(ratios)
        out["stretch_max"] = float(r.max())
        out["stretch_p99"] = float(np.percentile(r, 99))
        out["squash_p1"] = float(np.percentile(r, 1))
        out["over_2x_permille"] = float((r > 2.0).mean() * 1000)
    if kind.startswith("roll_"):
        # The cap: skin around the first fifth to third of the upper arm. Its turn about the arm's
        # axis, as a share of the arm's own roll (1 = the whole cap rolls with the arm).
        J, Eb = np.array(mw @ bones[f"upperarm.{s}"].head_local), np.array(mw @ bones[f"upperarm.{s}"].tail_local)
        d = Eb - J
        L = np.linalg.norm(d)
        u = d / L
        q = (pb[f"upperarm.{s}"].matrix.to_3x3() @ bones[f"upperarm.{s}"].matrix_local.to_3x3().inverted()).to_quaternion()
        roll = q.angle * (1 if Vector(q.axis).dot(Vector(u)) >= 0 else -1)
        shares = {}
        for name, (lo, hi) in (("cap", (0.05, 0.25)), ("mid", (0.4, 0.6)), ("low", (0.75, 0.95))):
            angs = []
            for P0, P in zip(rest_pts, pts):
                if len(P0) != len(P):
                    continue
                x = (P0 - J) @ u / L
                rad = P0 - J - np.outer((P0 - J) @ u, u)
                rr = np.linalg.norm(rad, axis=1)
                sel = (x > lo) & (x < hi) & (rr < 0.6 * L) & (rr > 1e-6)
                if not sel.any():
                    continue
                a = rad[sel] / rr[sel, None]
                b = P[sel] - J - np.outer((P[sel] - J) @ u, u)
                b /= np.maximum(np.linalg.norm(b, axis=1), 1e-12)[:, None]
                angs.append(np.arctan2(np.cross(a, b) @ u, np.einsum("ij,ij->i", a, b)))
            if angs:
                shares[name] = float(np.median(np.concatenate(angs)) / roll) if abs(roll) > 1e-6 else 0.0
        out["roll_share"] = shares
    return {k: (round(v, 4) if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()})
            for k, v in out.items()}


def sheet(rig, meshes, out, tmp, poses=SHOULDER_POSES):
    h = float(rig["rf_height"])
    for m in meshes:
        m.color = (0.75, 0.72, 0.68, 1)
    set_pose(rig, "rest")
    rest_pts = _points(meshes)
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
    rows, numbers = [], {}
    for kind in poses:
        set_pose(rig, kind)
        numbers[kind] = measure_shoulder(rig, meshes, rest_pts, kind, h)
        c = rig.matrix_world @ rig.pose.bones["upperarm.L"].head
        imgs = []
        for view, d in VIEWS.items():
            cam.data.type = "ORTHO"
            cam.location = c + d * 5
            cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
            cam.data.ortho_scale = 0.42 * h
            cam.data.clip_end = 100
            scene.render.resolution_x = scene.render.resolution_y = 340
            p = os.path.join(tmp, f"sh_{kind}_{view}.png")
            bl._render(p)
            imgs.append(bl._load(p))
        rows.append(bl._row(imgs))
    w = max(r.shape[1] for r in rows)
    pad = [np.concatenate([r, np.ones((r.shape[0], w - r.shape[1], 4), np.float32)], 1) for r in rows]
    gap = np.ones((6, w, 4), np.float32)
    # Rows stack top to bottom in pose order (image arrays run bottom-up).
    stack = []
    for r in reversed(pad):
        stack += [r, gap]
    bl._save(np.concatenate(stack, 0), os.path.join(out, "shoulder.png"))
    set_pose(rig, "rest")
    return numbers


FOLLOW_POSES = ("arms_up", "reach", "side_120")
FOLLOW_VIEWS = {"front": Vector((0, -1, 0)), "back": Vector((0, 1, 0))}


def _tears(rig, meshes, rest_pts, h):
    """Edges past 3x and longer than 0.4% of height (the suite's raw tear), and the bones holding
    their points: {count, bones: {bone: summed weight}}."""
    pts = _points(meshes)
    n, held = 0, {}
    for m, P0, P in zip(meshes, rest_pts, pts):
        if len(P0) != len(P) or not len(m.data.edges):
            continue
        E = _edges(m)
        L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
        q = L / np.maximum(np.linalg.norm(P0[E[:, 0]] - P0[E[:, 1]], axis=1), 1e-9)
        torn = (q > 3) & (L > 0.004 * h)
        n += int(torn.sum())
        names = {g.index: g.name for g in m.vertex_groups}
        for v in np.unique(E[torn]):
            for g in m.data.vertices[int(v)].groups:
                held[names[g.group]] = held.get(names[g.group], 0.0) + g.weight
    return {"tears": n, "bones": {k: round(v, 2) for k, v in sorted(held.items(), key=lambda kv: -kv[1])[:6]}}


def follow_tiles(rig, meshes, out, follows):
    """One tile per follow share, pose and view (left shoulder, large), with the tears of each:
    tiles/<follow>_<pose>_<view>.png; tools/shoulder_compare.py --follow lays them out."""
    h = float(rig["rf_height"])
    for m in meshes:
        m.color = (0.75, 0.72, 0.68, 1)
    tiles = os.path.join(out, "tiles")
    os.makedirs(tiles, exist_ok=True)
    set_pose(rig, "rest")
    rest_pts = _points(meshes)
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
    numbers = {}
    for f in follows:
        for kind in FOLLOW_POSES:
            set_pose(rig, kind)
            for s in "LR":
                rig.pose.bones[f"c_clavicle.{s}"]["follow"] = float(f)
            rig.update_tag()
            bpy.context.view_layer.update()
            n = measure_shoulder(rig, meshes, rest_pts, kind, h)
            n.update(_tears(rig, meshes, rest_pts, h))
            numbers[f"{f}_{kind}"] = n
            c = rig.matrix_world @ rig.pose.bones["upperarm.L"].head
            for view, d in FOLLOW_VIEWS.items():
                cam.data.type = "ORTHO"
                cam.location = c + d * 5 + Vector((-0.06 * h, 0, 0.02 * h))
                cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
                cam.data.ortho_scale = 0.36 * h
                cam.data.clip_end = 100
                scene.render.resolution_x = scene.render.resolution_y = 520
                bl._render(os.path.join(tiles, f"{f}_{kind}_{view}.png"))
    for s in "LR":
        rig.pose.bones[f"c_clavicle.{s}"]["follow"] = 0.4
    set_pose(rig, "rest")
    return numbers


def shoulder(a):
    """Rig (or reuse out/rigged.blend) and render the shoulder sheet with its numbers."""
    out = a["out"]
    tmp = os.path.join(out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    blend = os.path.join(out, "rigged.blend")
    from rigifier import pipeline
    if os.path.exists(blend) and not a.get("rerig"):
        bpy.ops.wm.open_mainfile(filepath=blend, load_ui=False)
        rig = next(o for o in bpy.data.objects if pipeline.is_rig(o))
        meshes = pipeline.skinned_meshes(rig)
    else:
        if a.get("fixture"):
            bpy.ops.wm.open_mainfile(filepath=a["fixture"], load_ui=False)
            meshes = bl._candidates()
        else:
            meshes, _ = bl._suite_character(a)
        rig, _ = pipeline.rig_character(bpy.context, meshes)
        meshes = pipeline.skinned_meshes(rig)
        for o in meshes:  # engines skin linearly
            for md in o.modifiers:
                if md.type == "ARMATURE":
                    md.use_deform_preserve_volume = False
        bpy.ops.wm.save_as_mainfile(filepath=blend)
    if a.get("follows"):
        numbers = follow_tiles(rig, list(meshes), out, a["follows"])
        json.dump(numbers, open(os.path.join(out, "follow.json"), "w"), indent=1)
        return
    numbers = sheet(rig, list(meshes), out, tmp)
    json.dump(numbers, open(os.path.join(out, "shoulder.json"), "w"), indent=1)
    for k, v in numbers.items():
        bl.log("shoulder", k, json.dumps(v))
