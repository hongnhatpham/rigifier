"""Measure one character for the rig suite, inside Blender: rig it with one click and report
everything the cases judge. Run by run.py; writes result.json (and rigged.blend) to OUT.

    blender -b --factory-startup --disable-autoexec --python evals/rig/measure.py -- '{"source": ..., "out": ...}'

source is a fixture .blend (rf_answer in the scene holds true joints for posed variants), or an
artist's rigged model (.glb, or .blend with "artist": true): its own joints and weights are kept
as the answer, its rig is stripped, and the bare meshes are rigged like any other character.
"""

import json
import math
import os
import re
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))
import bl  # noqa: E402  the dev harness: drift, animator check, export round trip
from rigifier import detect, pipeline  # noqa: E402



# Artist rigs: where each family keeps the joints that have one right answer. Neck and head
# placement are conventions, not answers, so they are left out.
def _family(names):
    def has(n):
        return n in names
    if any("mixamorig" in n for n in names):
        p = next(n for n in names if n.endswith("Hips"))[:-4]
        return {f"{j}.{s}": f"{p}{side}{b}" for s, side in (("L", "Left"), ("R", "Right"))
                for j, b in (("shoulder", "Arm"), ("elbow", "ForeArm"), ("wrist", "Hand"), ("hip", "UpLeg"),
                             ("knee", "Leg"), ("ankle", "Foot"))}
    if has("UpperArmL"):  # Quaternius: the foot hangs off the root at the floor, so no ankle answer
        out = {}
        for s in "LR":
            out.update({f"shoulder.{s}": f"UpperArm{s}", f"elbow.{s}": f"LowerArm{s}", f"hip.{s}": f"UpperLeg{s}",
                        f"knee.{s}": f"LowerLeg{s}", f"wrist.{s}": f"Fist{s}" if has(f"Fist{s}") else f"@child:LowerArm{s}"})
        return out
    if has("upperarml"):  # KayKit
        return {f"{j}.{s}": f"{b}{s.lower()}" for s in "LR" for j, b in
                (("shoulder", "upperarm"), ("elbow", "lowerarm"), ("wrist", "wrist"), ("hip", "upperleg"),
                 ("knee", "lowerleg"), ("ankle", "foot"))}
    if has("arm-left"):  # Kenney minis: no elbows or knees
        return {"shoulder.L": "arm-left", "shoulder.R": "arm-right", "hip.L": "leg-left", "hip.R": "leg-right"}
    if has("DEF-Upperarm1.L"):  # Blender Studio (CloudRig)
        return {f"{j}.{s}": f"DEF-{b}.{s}" for s in "LR" for j, b in
                (("shoulder", "Upperarm1"), ("elbow", "Forearm1"), ("wrist", "Hand"), ("hip", "Thigh1"),
                 ("knee", "Shin1"), ("ankle", "Foot"))}
    if has("Skeleton_arm_joint_L__4_"):  # CesiumMan
        return {"shoulder.L": "Skeleton_arm_joint_L__4_", "elbow.L": "Skeleton_arm_joint_L__3_",
                "wrist.L": "Skeleton_arm_joint_L__2_", "shoulder.R": "Skeleton_arm_joint_R",
                "elbow.R": "Skeleton_arm_joint_R__2_", "wrist.R": "Skeleton_arm_joint_R__3_",
                **{f"{j}.{s}": f"leg_joint_{s}_{i}" for s in "LR" for j, i in (("hip", 1), ("knee", 2), ("ankle", 3))}}
    if has("arm_joint_L_1"):  # RiggedFigure
        return {f"{j}.{s}": f"{b}_joint_{s}_{i}" for s in "LR" for j, b, i in
                (("shoulder", "arm", 1), ("elbow", "arm", 2), ("wrist", "arm", 3), ("hip", "leg", 1),
                 ("knee", "leg", 2), ("ankle", "leg", 3))}
    for probe, sides, joints in NAMED:  # each rig's own words for its joints ({S}: its side token)
        if has(probe):
            out = {}
            for s, tok in zip("LR", sides):
                for j, cands in joints.items():
                    cands = [cands] if isinstance(cands, str) else cands
                    c = next((c.format(S=tok) for c in cands if c.startswith("@child:") or has(c.format(S=tok))), None)
                    if c:
                        out[f"{j}.{s}"] = c
            return out
    return None


# Bone naming of further artist rigs: (a bone that identifies the rig, its side tokens for L and R,
# {joint: the bone whose head is that joint, or candidates in order; "@child:" takes that bone's child}).
NAMED = [
    ("DEF-UpperArm1.L", ("L", "R"), {"shoulder": "DEF-UpperArm1.{S}", "elbow": "DEF-Forearm1.{S}",
                                     "wrist": ["DEF-Wrist.{S}", "@child:DEF-Forearm2.{S}"], "hip": "DEF-Thigh1.{S}",
                                     "knee": "DEF-Knee1.{S}", "ankle": "DEF-Foot.{S}"}),  # Blender Studio, Sprite Fright
    ("upperarm.l", ("l", "r"), {"shoulder": "upperarm.{S}", "elbow": "lowerarm.{S}", "wrist": "wrist.{S}",
                                "hip": "upperleg.{S}", "knee": "lowerleg.{S}", "ankle": "foot.{S}"}),  # KayKit, dotted
    ("ForeArm_L", ("L", "R"), {"shoulder": "Arm_{S}", "elbow": "ForeArm_{S}", "wrist": "Hand_{S}",
                               "hip": "UpLeg_{S}", "knee": "Leg_{S}", "ankle": "Foot_{S}"}),
    ("l_forearm", ("l", "r"), {"shoulder": "{S}_arm_1", "elbow": "{S}_forearm", "wrist": "@child:{S}_forearm",
                               "hip": "{S}_leg_1", "knee": "{S}_leg_2", "ankle": "{S}_foot"}),
    ("Forearm.FK.L", ("L", "R"), {"shoulder": "Shoulder.FK.{S}", "elbow": "Forearm.FK.{S}",
                                  "wrist": "@child:Forearm.FK.{S}", "hip": "Thigh.FK.{S}", "knee": "Calf.FK.{S}",
                                  "ankle": "Foot.FK.{S}"}),
    ("DEF-upper_arm.L", ("L", "R"), {"shoulder": "DEF-upper_arm.{S}", "elbow": "DEF-forearm.{S}", "wrist": "DEF-hand.{S}",
                                     "hip": "DEF-thigh.{S}", "knee": "DEF-shin.{S}", "ankle": "DEF-foot.{S}"}),  # Rigify
    ("upper_arm.L", ("L", "R"), {"shoulder": "upper_arm.{S}", "elbow": "forearm.{S}", "wrist": "hand.{S}",
                                 "hip": "thigh.{S}", "knee": "shin.{S}", "ankle": "foot.{S}"}),  # Rigify metarig names
    ("UpperArm.l", ("l", "r"), {"shoulder": "UpperArm.{S}", "elbow": "LowerArm.{S}", "wrist": "Hand.{S}",
                                "hip": "UpperLeg.{S}", "knee": "LowerLeg.{S}", "ankle": "Foot.{S}"}),
    ("Left elbow", ("Left", "Right"), {"shoulder": "{S} arm", "elbow": "{S} elbow", "wrist": "{S} wrist",
                                       "hip": "{S} leg", "knee": "{S} knee"}),
    ("Upperarm.Left", ("Left", "Right"), {"shoulder": "Upperarm.{S}", "elbow": "Forearm.{S}", "wrist": "Hand.{S}",
                                          "hip": "Thigh.{S}", "knee": "Shin.{S}", "ankle": "Foot.{S}"}),
]


def artist_joints(arm):
    fam = _family({b.name for b in arm.data.bones})
    if fam is None:
        return None
    mw = arm.matrix_world
    out = {}
    for key, name in fam.items():
        if name.startswith("@child:"):
            b = arm.data.bones.get(name[7:])
            b = b.children[0] if b is not None and b.children else None
        else:
            b = arm.data.bones.get(name)
        if b is not None:
            out[key] = list(mw @ b.head_local)
    return out


def load_artist(src, keep_props=None, upright_x=0.0):
    """Import an artist's character, keep its joints and weights, strip its rig. keep_props names
    the props to keep, for kits that attach every weapon at once. upright_x turns the character
    about X (degrees) after stripping, for a rig whose rest pose lies it down and whose animation
    stands it up (BrainStem): a user's character stands."""
    if src.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=src, load_ui=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=src)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    skinned = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object in arms
                                                                        for m in o.modifiers)]
    art = max(arms, key=lambda a: sum(1 for m in skinned for md in m.modifiers if md.type == "ARMATURE" and md.object == a))
    art.data.pose_position = "REST"
    if art.animation_data:
        art.animation_data.action = None
    bpy.context.view_layer.update()
    # Props riding on bones (a sword, a shield) stay, as loose pieces a user would bring too.
    props = [o for o in bpy.data.objects if o.type == "MESH" and o not in skinned and o.parent == art
             and o.visible_get() and (keep_props is None or o.name in keep_props)]
    keep = skinned + props
    answer = artist_joints(art)
    bones, Wart = bl._artist_weights(skinned, art)
    aseg = [(np.array(art.matrix_world @ art.data.bones[n].head_local),
             np.array(art.matrix_world @ art.data.bones[n].tail_local)) for n in bones]
    hops = bl._hops(art, bones)
    for o in keep:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
        for md in list(o.modifiers):
            if md.type == "ARMATURE":
                o.modifiers.remove(md)
        o.vertex_groups.clear()
        if o.data.shape_keys and o.data.shape_keys.animation_data:
            o.data.shape_keys.animation_data_clear()
    for o in list(bpy.data.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    if upright_x:
        R = Matrix.Rotation(math.radians(upright_x), 4, "X")
        for o in keep:
            if o.parent is None:
                o.matrix_world = R @ o.matrix_world
        R3 = np.array(R.to_3x3())
        answer = answer and {k: list(R3 @ np.array(v)) for k, v in answer.items()}
        aseg = [(R3 @ h, R3 @ t) for h, t in aseg]
        bpy.context.view_layer.update()
    return keep, answer, (bones, Wart, aseg, hops)


# The test poses, frozen here (not the add-on's own test motion, which the climb may change):
# control values per pose, then what the deform bones must reach for the pose to count.
SIDES = (("L", 1), ("R", -1))


def _local(rig, name, axis, angle):
    """A rotation about a world axis, expressed in the bone's own rest frame."""
    R = rig.data.bones[name].matrix_local.to_3x3()
    return Quaternion((R.inverted() @ Vector(axis)).normalized(), angle)


def _below_horizon(rig, name):
    """In the world, not the parent's frame (Bone.vector), so a tilted clavicle does not change the pose."""
    b = rig.data.bones[name]
    d = (rig.matrix_world.to_3x3() @ (b.tail_local - b.head_local)).normalized()
    return math.asin(max(-1.0, min(1.0, -d.z)))


def pose_values(rig, kind):
    """{control: ("rot", quaternion) or ("loc", vector)}, and which limbs use IK."""
    leg = rig.data.bones["thigh.L"].length + rig.data.bones["shin.L"].length
    out, ik = {}, {"arm": 0.0, "leg": 1.0}
    rad = math.radians
    if kind == "arms_up":
        for s, sign in SIDES:
            a = _below_horizon(rig, f"upperarm.{s}")
            out[f"c_upperarm_fk.{s}"] = ("rot", _local(rig, f"upperarm.{s}", (0, -sign, 0), a + rad(70)))
            out[f"c_clavicle.{s}"] = ("rot", _local(rig, f"clavicle.{s}", (0, -sign, 0), rad(15)))
            out[f"c_forearm_fk.{s}"] = ("rot", _local(rig, f"forearm.{s}", (0, -sign, 0), rad(10)))
    elif kind == "reach":
        for s, sign in SIDES:
            a = _below_horizon(rig, f"upperarm.{s}")
            lift = _local(rig, f"upperarm.{s}", (0, -sign, 0), a)
            swing = _local(rig, f"upperarm.{s}", (0, 0, 1), -sign * rad(75))
            out[f"c_upperarm_fk.{s}"] = ("rot", swing @ lift)
            out[f"c_forearm_fk.{s}"] = ("rot", Quaternion((1, 0, 0), -rad(95)))
            out[f"c_hand_fk.{s}"] = ("rot", Quaternion((0, 1, 0), sign * rad(80)) @ Quaternion((1, 0, 0), rad(30)))
            for f in ("thumb", "index", "middle", "ring", "pinky"):
                for i in (1, 2, 3):
                    out[f"c_{f}_0{i}.{s}"] = ("rot", Quaternion((1, 0, 0), -rad(30 if f == "thumb" else 75)))
    elif kind == "squat":
        out["c_hips"] = ("loc", Vector((0, -0.32 * leg, 0)))
        out["c_spine_01"] = ("rot", _local(rig, "spine_01", (1, 0, 0), rad(18)))
        out["c_spine_02"] = ("rot", _local(rig, "spine_02", (1, 0, 0), rad(10)))
        for s, sign in SIDES:
            a = _below_horizon(rig, f"upperarm.{s}")
            swing = _local(rig, f"upperarm.{s}", (0, 0, 1), -sign * rad(70))
            out[f"c_upperarm_fk.{s}"] = ("rot", swing @ _local(rig, f"upperarm.{s}", (0, -sign, 0), a * 0.6))
    elif kind == "twist":
        out["c_spine_02"] = ("rot", _local(rig, "spine_02", (0, 0, 1), rad(20)))
        out["c_spine_03"] = ("rot", _local(rig, "spine_03", (0, 0, 1), rad(20)))
        out["c_head"] = ("rot", _local(rig, "head", (0, 0, 1), rad(35)))
        out["c_neck"] = ("rot", _local(rig, "neck", (1, 0, 0), rad(-10)))
        out["c_foot_ik.L"] = ("loc", Vector((0, 0.35 * leg, 0.45 * leg)))
        out["c_foot_ik.R"] = ("rot", Quaternion((1, 0, 0), rad(20)))
        out["c_toe.L"] = ("rot", Quaternion((1, 0, 0), rad(30)))
    elif kind == "sit":  # a deep hip bend: thighs forward, shins down
        ik["leg"] = 0.0
        for s, _ in SIDES:
            out[f"c_thigh_fk.{s}"] = ("rot", _local(rig, f"thigh.{s}", (1, 0, 0), -rad(90)))
            out[f"c_shin_fk.{s}"] = ("rot", _local(rig, f"shin.{s}", (1, 0, 0), rad(90)))
    elif kind == "kick_side":  # the left leg raised to the side
        ik["leg"] = 0.0
        out["c_thigh_fk.L"] = ("rot", _local(rig, "thigh.L", (0, 1, 0), -rad(60)))
    return out, ik


POSES = ("arms_up", "reach", "squat", "twist", "sit", "kick_side")


def _dir(rig, name):
    m = rig.matrix_world @ rig.pose.bones[name].matrix
    return np.array((m.to_3x3() @ Vector((0, 1, 0))).normalized())


def _angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def _turn(rig, name):
    """How far a deform bone has turned from rest, as (yaw about world up, total angle) in degrees."""
    b = rig.data.bones[name]
    R = (rig.matrix_world.to_3x3() @ rig.pose.bones[name].matrix.to_3x3()) @ (
        rig.matrix_world.to_3x3() @ b.matrix_local.to_3x3()).inverted()
    x = R @ Vector((1, 0, 0))
    return abs(math.degrees(math.atan2(x.y, x.x))), math.degrees(R.to_quaternion().angle)


def _relative_turn(rig, child, parent):
    """Total angle (degrees) a child bone turned relative to its parent since rest."""
    def delta(n):
        b = rig.data.bones[n]
        return rig.pose.bones[n].matrix.to_3x3() @ b.matrix_local.to_3x3().inverted()
    return math.degrees((delta(parent).inverted() @ delta(child)).to_quaternion().angle)


def reached(rig, kind, rest_hips):
    """What the deform bones did, and whether the pose happened (a rig that limits or ignores a
    control would otherwise pass by not moving)."""
    down = np.array((0, 0, -1.0))
    got, need = {}, {}
    if kind == "arms_up":
        for s in "LR":
            got[f"upperarm.{s} above horizon"] = 90 - _angle(_dir(rig, f"upperarm.{s}"), np.array((0, 0, 1.0)))
            need[f"upperarm.{s} above horizon"] = 55
    elif kind == "reach":
        for s in "LR":
            got[f"upperarm.{s} off forward"] = -_angle(_dir(rig, f"upperarm.{s}"), np.array((0, -1.0, 0)))
            need[f"upperarm.{s} off forward"] = -35
            got[f"elbow.{s} bend"] = _angle(_dir(rig, f"upperarm.{s}"), _dir(rig, f"forearm.{s}"))
            need[f"elbow.{s} bend"] = 70
            got[f"wrist.{s} turn"] = _relative_turn(rig, f"hand.{s}", f"forearm.{s}")
            need[f"wrist.{s} turn"] = 60
            curls = [_angle(_dir(rig, f"{f}_0{i}.{s}"), _dir(rig, f"{f}_0{i + 1}.{s}"))
                     for f in ("index", "middle", "ring", "pinky") for i in (1, 2)
                     if f"{f}_0{i + 1}.{s}" in rig.data.bones]
            if curls:
                got[f"fingers.{s} curl"] = float(np.mean(curls))
                need[f"fingers.{s} curl"] = 45
    elif kind == "squat":
        leg = rig.data.bones["thigh.L"].length + rig.data.bones["shin.L"].length
        hips = (rig.matrix_world @ rig.pose.bones["pelvis"].head).z
        got["hips drop (share of leg)"] = (rest_hips - hips) / leg
        need["hips drop (share of leg)"] = 0.25
        for s in "LR":
            got[f"knee.{s} bend"] = _angle(_dir(rig, f"thigh.{s}"), _dir(rig, f"shin.{s}"))
            need[f"knee.{s} bend"] = 50
        got["chest bend"] = _turn(rig, "spine_03")[1]
        need["chest bend"] = 15
    elif kind == "twist":
        got["thigh.L raised"] = _angle(_dir(rig, "thigh.L"), down)
        need["thigh.L raised"] = 35
        got["chest turn"] = _turn(rig, "spine_03")[0]
        need["chest turn"] = 25
        got["head turn"] = _turn(rig, "head")[0]
        need["head turn"] = 45
    elif kind == "sit":
        for s in "LR":
            got[f"thigh.{s} raised"] = _angle(_dir(rig, f"thigh.{s}"), down)
            need[f"thigh.{s} raised"] = 75
            got[f"knee.{s} bend"] = _angle(_dir(rig, f"thigh.{s}"), _dir(rig, f"shin.{s}"))
            need[f"knee.{s} bend"] = 70
    elif kind == "kick_side":
        got["thigh.L raised"] = _angle(_dir(rig, "thigh.L"), down)
        need["thigh.L raised"] = 50
    short = sorted(k for k in need if got[k] < need[k])
    return {k: round(v, 3) for k, v in got.items()}, short


def apply_pose(rig, kind):
    """Set the controls for a pose. Returns the controls the pose needs that the rig lacks (a
    finger control only counts when the rig has that finger)."""
    missing = []
    for pb in rig.pose.bones:
        pb.matrix_basis.identity()
        for p in ("roll", "bank"):
            if p in pb:
                pb[p] = 0.0
    values, ik = pose_values(rig, kind) if kind != "rest" else ({}, {"arm": 0.0, "leg": 1.0})
    for s in "LR":
        for limb, ctl in (("arm", "c_hand_ik"), ("leg", "c_foot_ik")):
            if f"{ctl}.{s}" in rig.pose.bones:
                rig.pose.bones[f"{ctl}.{s}"]["ik"] = ik[limb]
    for name, (what, v) in values.items():
        pb = rig.pose.bones.get(name)
        if pb is None:
            if name[2:] in rig.data.bones or not name.startswith(("c_thumb", "c_index", "c_middle", "c_ring", "c_pinky")):
                missing.append(name)
            continue
        if what == "loc":
            pb.location = v
        elif pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = v
        elif pb.rotation_mode == "AXIS_ANGLE":
            ax, ang = v.to_axis_angle()
            pb.rotation_axis_angle = (ang, *ax)
        else:
            pb.rotation_euler = v.to_euler(pb.rotation_mode)
    rig.update_tag()
    bpy.context.view_layer.update()
    return missing


DEFORMERS = {"CORRECTIVE_SMOOTH", "SMOOTH", "LAPLACIANSMOOTH", "SURFACE_DEFORM", "MESH_DEFORM", "LATTICE",
             "SHRINKWRAP", "HOOK", "CAST", "WARP", "WAVE", "SIMPLE_DEFORM", "DATA_TRANSFER"}


def key_poses(rig):
    """Key the rest pose and the frozen test poses on the rig, nine frames apart, for the export
    check (not the add-on's own test motion, which the climb may change). Returns the frames."""
    frames = []
    for i, kind in enumerate(("rest",) + POSES):
        f = 1 + 9 * i
        apply_pose(rig, kind)
        for pb in rig.pose.bones:
            if not pb.name.startswith("c_"):
                continue
            pb.keyframe_insert("location", frame=f)
            pb.keyframe_insert({"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
                pb.rotation_mode, "rotation_euler"), frame=f)
            pb.keyframe_insert("scale", frame=f)
            if "ik" in pb:
                pb.keyframe_insert('["ik"]', frame=f)
        frames.append(f)
    return list(range(frames[0], frames[-1] + 1))


def islands(n, E):
    """Connected pieces: a label per vertex (pieces sharing no edge are separate)."""
    lab = np.arange(n)
    while True:
        m = np.minimum(lab[E[:, 0]], lab[E[:, 1]])
        new = lab.copy()
        np.minimum.at(new, E[:, 0], m)
        np.minimum.at(new, E[:, 1], m)
        new = new[new]
        if (new == lab).all():
            return lab
        lab = new


def deform(rig, meshes, height):
    """Per pose: tears along edges, gaps between pieces that touched at rest, small rigid pieces that
    bend, and surface area that collapses or smears; plus whether the pose was reached."""
    from mathutils.kdtree import KDTree
    ctx = bpy.context
    hidden = []
    for m in meshes:
        for md in m.modifiers:
            if md.type in ("SUBSURF", "MULTIRES") and md.show_viewport:
                md.show_viewport = False
                hidden.append(md)

    def geometry():
        dg = ctx.evaluated_depsgraph_get()
        P, E, owner, N1, N2, F = [], [], [], [], [], []
        off = 0
        for i, m in enumerate(meshes):
            me = m.evaluated_get(dg).to_mesh()
            me.calc_loop_triangles()
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3) @ np.array(m.matrix_world)[:3, :3].T + np.array(m.matrix_world)[:3, 3]
            e = np.empty(len(me.edges) * 2, np.int64)
            me.edges.foreach_get("vertices", e)
            t = np.empty(len(me.loop_triangles) * 3, np.int64)
            me.loop_triangles.foreach_get("vertices", t)
            fn = np.empty(len(me.polygons) * 3)
            me.polygons.foreach_get("normal", fn)
            fn = fn.reshape(-1, 3)
            le = np.empty(len(me.loops), np.int64)
            me.loops.foreach_get("edge_index", le)
            tot = np.empty(len(me.polygons), np.int64)
            me.polygons.foreach_get("loop_total", tot)
            lp = np.repeat(np.arange(len(me.polygons)), tot)
            order = np.argsort(le, kind="stable")
            le, lp = le[order], lp[order]
            first = np.searchsorted(le, np.arange(len(me.edges)))
            two = np.flatnonzero(np.bincount(le, minlength=len(me.edges)) == 2)
            N1.append(fn[lp[first[two]]])
            N2.append(fn[lp[first[two] + 1]])
            P.append(co)
            E.append(e.reshape(-1, 2) + off)
            F.append(t.reshape(-1, 3) + off)
            owner.append(np.full(len(co), i))
            off += len(co)
            m.evaluated_get(dg).to_mesh_clear()

        def cat(xs, w):
            return np.concatenate(xs) if xs else np.zeros((0, w))

        return (np.concatenate(P), cat(E, 2).astype(np.int64), np.concatenate(owner), cat(N1, 3), cat(N2, 3),
                cat(F, 3).astype(np.int64))

    def area(P, F):
        return 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)

    def fold(n1, n2):
        return np.degrees(np.arccos(np.clip((n1 * n2).sum(1), -1.0, 1.0)))

    apply_pose(rig, "rest")
    rest_hips = (rig.matrix_world @ rig.pose.bones["pelvis"].head).z
    P0, E, owner, A1, A2, F = geometry()
    L0 = np.maximum(np.linalg.norm(P0[E[:, 0]] - P0[E[:, 1]], axis=1), 1e-12)
    S0 = area(P0, F)
    total = max(S0.sum(), 1e-12)
    F0 = fold(A1, A2)
    # Pieces, found after joining points that sit in the same place (imports split a mesh along
    # every hard edge). Pairs of points that touch at rest can open into a crack with no edge to
    # show it: the two sides of a split seam, and different pieces that touch (a cuff on a wrist).
    _, wid = np.unique(np.round(P0 / (1e-5 * height)).astype(np.int64), axis=0, return_inverse=True)
    wid = wid.ravel()
    lab = islands(wid.max() + 1, wid[E])[wid] if len(E) else wid
    order = np.argsort(wid, kind="stable")
    same = np.flatnonzero(wid[order][1:] == wid[order][:-1])
    pa, pb_ = list(order[same]), list(order[same + 1])  # seam twins
    kd = KDTree(len(P0))
    for i, p in enumerate(P0):
        kd.insert(p, i)
    kd.balance()
    r = 0.001 * height  # touching: within a thousandth of the height
    for i, p in enumerate(P0):
        near = [(d, j) for _, j, d in kd.find_range(p, r) if j > i and lab[j] != lab[i]]
        if near:
            pa.append(i)
            pb_.append(min(near)[1])
    pa, pb_ = np.array(pa, np.int64), np.array(pb_, np.int64)
    twins = len(order[same])  # the first pairs are seam twins: each side's only partner is the other
    R = 0.01 * height
    near_b, near_a = [], []
    for k, (a, b) in enumerate(zip(pa, pb_)):
        if k < twins:
            near_b.append(np.array([b]))
            near_a.append(np.array([a]))
            continue
        near_b.append(np.array([j for _, j, _ in kd.find_range(P0[b], R) if lab[j] == lab[b]][:24] or [b]))
        near_a.append(np.array([j for _, j, _ in kd.find_range(P0[a], R) if lab[j] == lab[a]][:24] or [a]))
    da0 = np.array([np.linalg.norm(P0[nb] - P0[a], axis=1).min() for a, nb in zip(pa, near_b)]) if len(pa) else np.zeros(0)
    db0 = np.array([np.linalg.norm(P0[nb] - P0[b], axis=1).min() for b, nb in zip(pb_, near_a)]) if len(pa) else np.zeros(0)
    # Small pieces (a helmet, a buckle, a cuff) should move rigidly.
    ids, inv = np.unique(lab, return_inverse=True)
    lo = np.full((len(ids), 3), np.inf)
    hi = np.full((len(ids), 3), -np.inf)
    np.minimum.at(lo, inv, P0)
    np.maximum.at(hi, inv, P0)
    small = np.linalg.norm(hi - lo, axis=1) < 0.1 * height
    joints = np.array([np.array(rig.matrix_world @ b.head_local) for b in rig.data.bones if b.use_deform]
                      + [np.array(rig.matrix_world @ b.tail_local) for b in rig.data.bones if b.use_deform])
    pad = 0.02 * height
    spans = np.array([((joints >= lo[k] - pad) & (joints <= hi[k] + pad)).all(1).any() for k in range(len(ids))]) \
        if len(joints) else np.zeros(len(ids), bool)
    edge_piece = inv[E[:, 0]] if len(E) else np.zeros(0, np.int64)
    # Points in the middle of each limb bone, chosen by geometry: they should ride along with it.
    # Only surfaces that wrap around the bone count (the limb's skin, a sleeve): skin of another
    # part that merely sits near it (a hip beside a hanging hand, a chest beside an arm) does not.
    # Compared in the bone's own frame by distance along and from its axis, so a forearm twisting
    # its skin (as it should) is not counted.
    nw = int(wid.max()) + 1
    mw = rig.matrix_world
    deform = [b for b in rig.data.bones if b.use_deform and b.get("rf_role") != "root"]
    segs = [(np.array(mw @ b.head_local), np.array(mw @ b.tail_local)) for b in deform]

    def seg_dist(pts, h, t):
        d = t - h
        u = np.clip((pts - h) @ d / max(d @ d, 1e-12), 0, 1)
        return np.linalg.norm(pts - (h + u[:, None] * d), axis=1), u

    dist_all = np.stack([seg_dist(P0, h, t)[0] for h, t in segs], 1) if segs else np.zeros((len(P0), 0))
    nearest = dist_all.argmin(1) if len(segs) else np.zeros(len(P0), int)
    riders = {}
    for j, b in enumerate(deform):
        base = b.get("rf_role", "").partition(".")[0]
        if base not in ("upperarm", "forearm", "thigh", "shin"):
            continue
        d, u = seg_dist(P0, *segs[j])
        cand = (nearest == j) & (u > 0.35) & (u < 0.75) & (d < 0.1 * height)
        if cand.sum() < 4:
            continue
        wc = np.zeros(nw, bool)
        wc[wid[cand]] = True
        inside = wc[wid[E[:, 0]]] & wc[wid[E[:, 1]]] if len(E) else np.zeros(0, bool)
        part = islands(nw, wid[E[inside]])[wid]  # the window cuts the limb from what it touches
        M = np.linalg.inv(np.array(mw @ b.matrix_local))
        q = (M @ np.c_[P0, np.ones(len(P0))].T).T
        angle = np.degrees(np.arctan2(q[:, 2], q[:, 0]))
        rings = []
        for k in np.unique(part[cand]):
            idx = np.flatnonzero(cand & (part == k))
            a = np.sort(angle[idx])
            # A ring around the bone leaves no gap wider than one side of a square; skin of the hip
            # or chest beside it, even tucked in a crease, leaves a third of a turn or more.
            if np.diff(np.r_[a, a[0] + 360]).max() < 100:
                rings.append((float(np.median(d[idx])), idx))
        if rings:
            inner = min(r for r, _ in rings)  # the limb's own skin, then sleeves close over it
            pick = [idx for r, idx in rings if r <= 1.4 * inner]
            if sum(map(len, pick)) >= 4:
                riders[b.name] = np.concatenate(pick)

    def local(name, pts, posed):
        M = np.array(mw @ (rig.pose.bones[name].matrix if posed else rig.data.bones[name].matrix_local))
        q = (np.linalg.inv(M) @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
        return q[:, 1], np.hypot(q[:, 0], q[:, 2])  # along the bone, out from its axis

    rest_local = {n: local(n, P0[idx], False) for n, idx in riders.items()}
    res = {}
    for kind in POSES:
        missing = apply_pose(rig, kind)
        got, short = reached(rig, kind, rest_hips)
        P, _, _, B1, B2, _ = geometry()
        if len(P) != len(P0):
            res[kind] = {"error": "vertex count changed while posing"}
            continue
        L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
        ratio = L / L0
        torn = ratio > 3.0
        S = area(P, F) / np.maximum(S0, 1e-15)
        lag = {}
        for n, idx in riders.items():
            y0, r0 = rest_local[n]
            y1, r1 = local(n, P[idx], True)
            lag[n] = float(np.percentile(np.hypot(y1 - y0, r1 - r0), 90)) / height
        worst_lag = max(lag.items(), key=lambda kv: kv[1]) if lag else ("", 0.0)
        # Gaps: both sides of a pair lose the other piece (sliding layers keep one side covered).
        if len(pa):
            da = np.array([np.linalg.norm(P[nb] - P[a], axis=1).min() for a, nb in zip(pa, near_b)])
            db = np.array([np.linalg.norm(P[nb] - P[b], axis=1).min() for b, nb in zip(pb_, near_a)])
            D = np.minimum(da - da0, db - db0)
        else:
            D = np.zeros(0)
        bend = np.zeros(len(ids))
        if len(E):
            np.maximum.at(bend, edge_piece, np.abs(ratio - 1.0))
        out = {
            "reached": got, "not_reached": short, "missing_controls": missing,
            "stretched_permille": round(float((ratio > 2.5).mean() * 1000), 2) if len(E) else 0.0,
            "worst": round(float(ratio.max()), 1) if len(E) else 1.0,
            "tears": int((torn & (L > 0.004 * height)).sum()), "big_tears": int((torn & (L > 0.01 * height)).sum()),
            "gaps": int((D > 0.004 * height).sum()), "big_gaps": int((D > 0.01 * height).sum()),
            "rigid_bent": int((small & ~spans & (bend > 0.05)).sum()), "small_pieces": int(small.sum()),
            "bent_pieces": [{"center": [round(c / height, 3) for c in (lo[k] + hi[k]) / 2],
                             "size": round(float(np.linalg.norm(hi[k] - lo[k])) / height, 3),
                             "bend": round(float(bend[k]), 3)}
                            for k in np.flatnonzero(small & ~spans & (bend > 0.05))[:8]],
            "lag": round(worst_lag[1], 4), "lag_bone": worst_lag[0],
            "collapsed_permille": round(float(S0[S < 0.3].sum() / total * 1000), 2),
            "smeared_permille": round(float(S0[S > 3.0].sum() / total * 1000), 2),
        }
        grow = fold(B1, B2) - F0 if len(F0) == len(B1) else np.zeros(0)
        out["folds_permille"] = round(float((grow > 40).mean() * 1000), 2) if len(grow) else 0.0
        # Gentler bends too: a belly rippling under the hands bends its edges 15 to 40 degrees and
        # passed every other check.
        out["creases_permille"] = round(float((grow > 15).mean() * 1000), 2) if len(grow) else 0.0
        if out["tears"]:
            i = int(np.argmax(np.where(torn, L, 0)))
            out["longest_tear"] = {"at": [round(c / height, 3) for c in P0[E[i, 0]]],
                                   "length": round(float(L[i] / height), 4), "ratio": round(float(ratio[i]), 1),
                                   "mesh": meshes[owner[E[i, 0]]].name}
        if out["gaps"]:
            i = int(np.argmax(D))
            out["widest_gap"] = {"at": [round(c / height, 3) for c in P0[pa[i]]], "width": round(float(D[i] / height), 4),
                                 "meshes": [meshes[owner[pa[i]]].name, meshes[owner[pb_[i]]].name]}
        res[kind] = out
    apply_pose(rig, "rest")
    for md in hidden:
        md.show_viewport = True
    res["riders"] = {n: len(idx) for n, idx in riders.items()}  # points each limb bone's skin check watches
    return res


def joint_errors(meshes, answer):
    """Detected joints against the answer, as a share of height."""
    V, T = detect.gather(meshes, bpy.context.evaluated_depsgraph_get())
    J, info = detect.detect(V, T)
    H = info["height"]
    errs = {k: round(float(np.linalg.norm(np.array(J[k]) - np.array(p))) / H, 4) for k, p in answer.items() if k in J}
    missing = sorted(k for k in answer if k not in J)
    return {"mean": round(float(np.mean(list(errs.values()))), 4) if errs else None,
            "max": max(errs.items(), key=lambda kv: kv[1]) if errs else None, "errors": errs, "missing": missing}


def answer_from_variant():
    """Posed variants store where the source rig's deform bones sat (by role); keep the joints."""
    ans = bpy.context.scene.get("rf_answer")
    if not ans:
        return None
    of = {"upperarm": "shoulder", "forearm": "elbow", "hand": "wrist", "thigh": "hip", "shin": "knee", "foot": "ankle"}
    out = {}
    for role, p in json.loads(ans).items():
        base, _, side = role.partition(".")
        if base in of and side:
            out[f"{of[base]}.{side}"] = p
    return out


def weight_agreement(rig, meshes, artist):
    """Our weights against the artist's, compared per group of matching bones. Each of our bones
    links to the artist bone nearest its middle and each artist bone to ours, and linked bones form
    one group: an artist's two-part limb and our one-part limb meet, and so do our fingers and an
    artist's single fist. How often the main group agrees, the weight that differs, and bleed:
    weight on groups two or more steps (in our skeleton) from the artist's main group."""
    bones, Wart, aseg, _ = artist
    # Twist helpers are ours alone: their weight counts for the forearm they ride on.
    ours = [b.name for b in rig.data.bones if b.use_deform and b.get("rf_role") != "root" and "_twist" not in b.name]
    col = {n: j for j, n in enumerate(ours)}
    for b in rig.data.bones:
        if b.use_deform and "_twist" in b.name and b.parent is not None and b.parent.name in col:
            col[b.name] = col[b.parent.name]
    rmw = rig.matrix_world
    oseg = [(np.array(rmw @ rig.data.bones[n].head_local), np.array(rmw @ rig.data.bones[n].tail_local)) for n in ours]

    def seg_dist(p, h, t):
        d = t - h
        return np.linalg.norm(p - (h + np.clip((p - h) @ d / max(d @ d, 1e-12), 0, 1) * d))

    n, m = len(ours), len(bones)
    parent = list(range(n + m))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, (h, t) in enumerate(oseg):
        parent[find(i)] = find(n + int(np.argmin([seg_dist((h + t) / 2, a, b) for a, b in aseg])))
    for k, (h, t) in enumerate(aseg):
        parent[find(n + k)] = find(int(np.argmin([seg_dist((h + t) / 2, a, b) for a, b in oseg])))
    roots = sorted({find(x) for x in range(n + m)})
    cls = {r: c for c, r in enumerate(roots)}
    C = len(roots)
    Co, Ca = np.zeros((n, C)), np.zeros((m, C))
    for i in range(n):
        Co[i, cls[find(i)]] = 1.0
    for k in range(m):
        Ca[k, cls[find(n + k)]] = 1.0
    # Steps between groups: the fewest steps between their bones in our skeleton.
    hops = np.full((n, n), 99, int)
    adj = [[] for _ in range(n)]
    for b in rig.data.bones:
        if b.name in col and b.name in ours and b.parent is not None:
            p = b.parent
            while p is not None and p.name not in ours:
                p = p.parent
            if p is not None:
                adj[col[b.name]].append(col[p.name])
                adj[col[p.name]].append(col[b.name])
    for s0 in range(n):
        hops[s0, s0] = 0
        frontier = [s0]
        while frontier:
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if hops[s0, v] == 99:
                        hops[s0, v] = hops[s0, u] + 1
                        nxt.append(v)
            frontier = nxt
    group_of = Co.argmax(1)
    ghops = np.full((C, C), 99, int)
    for i in range(n):
        for j in range(n):
            a, b = group_of[i], group_of[j]
            ghops[a, b] = min(ghops[a, b], hops[i, j])
    err, match, bleed, nv = 0.0, 0, 0, 0
    for mesh in meshes:
        A = Wart.get(mesh.name)
        if A is None:
            continue
        A = A @ Ca
        W = np.zeros((len(mesh.data.vertices), n))
        gi = {g.index: g.name for g in mesh.vertex_groups}
        for v in mesh.data.vertices:
            for g in v.groups:
                j = col.get(gi[g.group])
                if j is not None:
                    W[v.index, j] += g.weight
        W = W @ Co
        s = W.sum(1, keepdims=True)
        W = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
        ok = A.sum(1) > 0
        err += 0.5 * np.abs(W[ok] - A[ok]).sum()
        match += int((W[ok].argmax(1) == A[ok].argmax(1)).sum())
        far = ghops[A[ok].argmax(1)] >= 2
        bleed += int(((W[ok] >= 0.05) & far).any(1).sum())
        nv += int(ok.sum())
    return {"dominant_match": round(match / max(nv, 1), 3), "weight_error": round(err / max(nv, 1), 3),
            "bleed": round(bleed / max(nv, 1), 4), "vertices": nv, "groups": C}


JOINT_OF_ROLE = {"upperarm": "shoulder", "forearm": "elbow", "hand": "wrist", "thigh": "hip", "shin": "knee",
                 "foot": "ankle"}


def rig_joints(rig, answer, height):
    """The finished rig's deform bones against the answer, as a share of height: what the user gets."""
    errs, seen = {}, set()
    for b in rig.data.bones:
        if not b.use_deform:  # only what deforms the skin counts
            continue
        base, _, side = b.get("rf_role", "").partition(".")
        key = f"{JOINT_OF_ROLE.get(base)}.{side}"
        if key in answer:
            if key in seen:
                return {"error": f"two deform bones claim {key}"}
            seen.add(key)
            errs[key] = round(float(np.linalg.norm(np.array(rig.matrix_world @ b.head_local) - np.array(answer[key]))) / height, 4)
    missing = sorted(k for k in answer if k not in errs)
    return {"mean": round(float(np.mean(list(errs.values()))), 4) if errs else None,
            "max": max(errs.items(), key=lambda kv: kv[1]) if errs else None, "errors": errs, "missing": missing}


def deform_weights(rig, meshes):
    """Per vertex, only the weights on the rig's deform bones: vertices with none, the most bones on
    one vertex, and vertices whose weights do not add up to one."""
    deform = {b.name for b in rig.data.bones if b.use_deform}
    root = {b.name for b in rig.data.bones if b.get("rf_role") == "root"}  # it never moves in a pose
    out = {"vertices": 0, "unweighted": 0, "max_influences": 0, "bad_sum": 0}
    for m in meshes:
        idx = {g.index for g in m.vertex_groups if g.name in deform}
        body = {g.index for g in m.vertex_groups if g.name in deform and g.name not in root}
        for v in m.data.vertices:
            w = [g.weight for g in v.groups if g.group in idx and g.weight > 0.001]
            out["vertices"] += 1
            out["max_influences"] = max(out["max_influences"], len(w))
            if not any(g.group in body and g.weight > 0.001 for g in v.groups):
                out["unweighted"] += 1
            elif abs(sum(w) - 1.0) > 0.02:
                out["bad_sum"] += 1
    return out


def main():
    a = json.loads(sys.argv[sys.argv.index("--") + 1])
    out = a["out"]
    os.makedirs(out, exist_ok=True)
    res = {"source": a["source"]}
    artist = None
    try:
        if a.get("artist"):
            meshes, answer, artist = load_artist(a["source"], a.get("props"), a.get("upright_x", 0.0))
        else:
            bpy.ops.wm.open_mainfile(filepath=a["source"], load_ui=False)
            answer = answer_from_variant()
        # Nothing that holds the answer may reach the rigger: the variant's stored joints, the
        # stripped artist skeleton and its actions. Then save to a neutral file and reopen it, so
        # neither its path nor any name gives the character away.
        bpy.context.scene.pop("rf_answer", None)
        # Visibility drivers read the stripped rig: left in, they hide meshes (Rain's scarf) the
        # moment anything evaluates. The file's saved visibility stands.
        for o in bpy.data.objects:
            ad = o.animation_data
            for fc in list(ad.drivers) if ad else ():
                if fc.data_path in ("hide_viewport", "hide_render") or fc.data_path.endswith(
                        (".show_viewport", ".show_render")):
                    ad.drivers.remove(fc)
        for coll in (bpy.data.armatures, bpy.data.actions):
            for item in list(coll):
                coll.remove(item)
        for i, m in enumerate(bpy.data.materials):
            m.name = f"mat{i:02d}"
        for i, c in enumerate(bpy.data.collections):
            c.name = f"col{i:02d}"
        for i, im in enumerate(bpy.data.images):
            im.name = f"img{i:02d}"
        for o in bpy.data.objects:  # deformers engines do not run (they would hide tears)
            if o.type == "MESH":
                for md in o.modifiers:
                    if md.type in DEFORMERS:
                        md.show_viewport = False
        # The character, fixed before Rigifier runs: every visible mesh with faces, renamed so no
        # name can be special-cased, its point counts and its height measured here.
        meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.visible_get() and len(o.data.polygons)]
        for i, o in enumerate(meshes):
            if artist and o.name in artist[1]:  # the artist's weights are keyed by the old names
                artist[1][f"mesh{i:02d}"] = artist[1].pop(o.name)
            o.name = f"mesh{i:02d}"
            o.data.name = f"mesh{i:02d}"
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
        import tempfile
        neutral = os.path.join(tempfile.mkdtemp(), "character.blend")
        bpy.ops.wm.save_as_mainfile(filepath=neutral)
        bpy.ops.wm.open_mainfile(filepath=neutral, load_ui=False)
        meshes = [bpy.data.objects[f"mesh{i:02d}"] for i in range(len(meshes))]
        counts = {o.name: len(o.data.vertices) for o in meshes}
        before = meshes[0].matrix_world.copy()
        mods = {o.name: {md.name for md in o.modifiers} for o in meshes}
        dg = bpy.context.evaluated_depsgraph_get()
        zs = [(o.matrix_world @ v.co).z for o in meshes for v in o.evaluated_get(dg).data.vertices]
        height = max(zs) - min(zs)
        res["height"] = round(height, 4)
        if answer:
            try:
                res["detector_joints"] = joint_errors(meshes, answer)
            except Exception as e:  # noqa: BLE001
                res["detector_joints"] = {"error": f"{type(e).__name__}: {e}"}
        # One click: nothing selected, so Rig Character takes every visible mesh.
        for o in bpy.context.view_layer.objects:
            if o is not None:  # removed objects leave empty entries here
                o.select_set(False)
        bpy.context.view_layer.objects.active = None
        import rigifier
        rigifier.register()  # the real Rig Character button, as a user presses it
        t0 = time.time()
        got = bpy.ops.rigifier.rig()
        rig = next((o for o in bpy.data.objects if pipeline.is_rig(o)), None)
        if "FINISHED" not in got or rig is None:
            raise RuntimeError("Rig Character did not make a rig (its report is in the log)")
        res["seconds"] = round(time.time() - t0, 1)
        res["summary"] = rig.get("rf_summary", "").split(chr(10))
        res["rig_height"] = round(float(rig["rf_height"]), 4)
        # A character facing away is turned to face front: carry the answer along with it.
        from mathutils import Matrix
        turn = meshes[0].matrix_world @ before.inverted()
        if not all(abs(a - b) < 1e-6 for ra, rb in zip(turn, Matrix.Identity(4)) for a, b in zip(ra, rb)):
            res["turned"] = True
            # Rig stands a lying character up: its height is measured standing, as it now is (every
            # line that scales with height would otherwise scale with its depth).
            dg = bpy.context.evaluated_depsgraph_get()
            zs = [(o.matrix_world @ v.co).z for o in meshes for v in o.evaluated_get(dg).data.vertices]
            res["height_before_turn"] = res["height"]
            res["height"] = round(max(zs) - min(zs), 4)
            if answer:
                answer = {k: list(turn @ Vector(p)) for k, p in answer.items()}
            if artist:
                artist = (artist[0], artist[1], [(np.array(turn @ Vector(h)), np.array(turn @ Vector(t)))
                                                 for h, t in artist[2]], artist[3])
        skinned = set(pipeline.skinned_meshes(rig))
        res["unskinned"] = sorted(o.name for o in meshes if o not in skinned)
        toes = [b for b in rig.data.bones if b.get("rf_role", "").startswith("toe.")]
        res["faces_front"] = bool(toes) and all((rig.matrix_world.to_3x3() @ (b.tail_local - b.head_local)).y < 0
                                               for b in toes)
        # The rig always faces front by its own toes; a character turned the wrong way shows as the
        # rig's left limbs sitting on the answer's right ones.
        by_role = {b.get("rf_role"): rig.matrix_world @ b.head_local for b in rig.data.bones if b.get("rf_role")}
        swapped = []
        for joint, role in (("shoulder", "upperarm"), ("hip", "thigh")):
            if answer and all(f"{joint}.{s}" in answer for s in "LR") and all(f"{role}.{s}" in by_role for s in "LR"):
                left = Vector(answer[f"{joint}.L"])
                swapped.append((left - by_role[f"{role}.L"]).length > (left - by_role[f"{role}.R"]).length)
        if swapped and all(swapped):  # both, so one badly placed joint is not taken for a turn
            res["faces_front"] = False
        res["topology_changed"] = sorted(o.name for o in meshes if len(o.data.vertices) != counts[o.name])
        if answer:
            res["answer"] = answer
            res["joints"] = rig_joints(rig, answer, height)
        res["weights"] = deform_weights(rig, meshes)
        res["drift"] = bl.rest_drift(rig)
        # Engines skin linearly: no preserve volume, and nothing added on top of the Armature modifier.
        for o in meshes:
            for md in o.modifiers:
                if md.type == "ARMATURE":
                    md.use_deform_preserve_volume = False
                elif md.name not in mods[o.name]:
                    md.show_viewport = False
        res["stretch"] = deform(rig, meshes, height)
        res["animator"] = bl.animator_check(rig)
        if artist:
            res["artist_weights"] = weight_agreement(rig, meshes, artist)
        blend = os.path.join(out, "rigged.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        if a.get("export", True):
            bl.do_export({"blend": blend, "out": out, "engines": ["UNITY", "UNREAL", "GODOT"], "keyer": key_poses})
            exp = json.load(open(os.path.join(out, "export.json")))
            res["export"] = {e: {k: v["check"].get(k) for k in ("pose_error_mm", "missing_bones", "clips", "anim", "bones",
                                                                 "skinned_meshes")} for e, v in exp.items()}
            res["export_meshes"] = len(skinned)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["trace"] = traceback.format_exc()[-2000:]
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1, default=str)


if __name__ == "__main__":  # sheets.py imports the poses
    main()
