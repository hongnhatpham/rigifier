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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl  # noqa: E402  the dev harness: drift, animator check, export round trip
from rigifier import detect, pipeline  # noqa: E402



# Artist rigs: which bone is which joint, by each rig family's own names (families.py, plain Python
# so it can be tested without Blender).
from families import family as _family  # noqa: E402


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
            # The shoulder is the rig's to lift (since key 21): no hand turn of the clavicle. The
            # upper arm turns the 15 degrees the clavicle's hand turn used to carry it, so the arm
            # points where it did before.
            out[f"c_upperarm_fk.{s}"] = ("rot", _local(rig, f"upperarm.{s}", (0, -sign, 0), a + rad(85)))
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
    elif kind == "arm_roll":  # each upper arm rolled outward 60 degrees about itself, elbow bent
        for s, sign in SIDES:
            out[f"c_upperarm_fk.{s}"] = ("rot", Quaternion((0, 1, 0), sign * rad(60)))
            out[f"c_forearm_fk.{s}"] = ("rot", Quaternion((1, 0, 0), -rad(60)))
    return out, ik


POSES = ("arms_up", "reach", "squat", "twist", "sit", "kick_side", "arm_roll")
# The shoulder follows the arm (key 21): raised, the clavicle's tail rises at least SHOULDER_RISE of
# what the elbow rose; reaching, it comes forward at least SHOULDER_FORWARD of what the elbow did.
# A shoulder that stays put (the rig before the automatic shoulder) reads 0; the automatic one
# 0.1 to 0.28 on the visible characters (0.08 caught a knight coming forward 0.078). Judged only
# when the elbow moved SHOULDER_ELBOW of the upper arm's length that way: a posed copy whose arm
# barely rose read 0 on one side and 238 on the other.
SHOULDER_RISE, SHOULDER_FORWARD, SHOULDER_ELBOW = 0.05, 0.05, 0.25
# Rolled 60 degrees, the deltoid's cap (skin a twentieth to a quarter of the way down the upper arm)
# turns at most CAP_ROLL of the roll: without a twist helper it turned 0.6 to 0.75 with the arm.
CAP_ROLL = 0.5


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
    elif kind == "arm_roll":
        for s in "LR":
            got[f"upperarm.{s} roll"] = _relative_turn(rig, f"upperarm.{s}", f"clavicle.{s}")
            need[f"upperarm.{s} roll"] = 50
    if kind in ("arms_up", "reach"):
        mw = rig.matrix_world
        for s in "LR":
            pb, b = rig.pose.bones, rig.data.bones
            sh = (mw @ pb[f"clavicle.{s}"].tail) - (mw @ b[f"clavicle.{s}"].tail_local)
            el = (mw @ pb[f"upperarm.{s}"].tail) - (mw @ b[f"upperarm.{s}"].tail_local)
            k = 2 if kind == "arms_up" else 1
            sign = 1 if kind == "arms_up" else -1  # up, or forward (-Y)
            name = f"shoulder.{s} {'rise' if kind == 'arms_up' else 'forward'} share"
            got[name] = sign * sh[k] / max(sign * el[k], 1e-9)
            if sign * el[k] >= SHOULDER_ELBOW * b[f"upperarm.{s}"].length * mw.to_scale()[0]:
                need[name] = SHOULDER_RISE if kind == "arms_up" else SHOULDER_FORWARD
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


# Which surfaces anyone can see. Crumpling counts only there: a trouser lining, the inside of an eye
# socket or a hair cap fold where nobody looks, and a fix that made goblin's lining follow its thigh
# was blocked by the lining's own folds. A face is outside when rays leave it to open space in a
# few of 32 directions spread over the whole sphere, at rest or in a pose that opens the body (arms
# up, a leg raised: a hanging arm pressed to the torso hides its side until then). One ray along
# the normal would hide an armpit or an inner thigh that only faces another body part, and would
# need to know which pieces are single-sided; a lining or skin under a shirt is closed in all round.
SKY = 32
OPEN_RAYS = 3  # a face is outside when this many rays escape (about a tenth of the sphere)


def sky(n=SKY):
    """n directions spread evenly over the sphere (a Fibonacci lattice)."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    a = np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(a), r * np.sin(a), z]


def outside(P0, F, lab, height, posed=()):
    """Per triangle: True when it is on the outside at rest, or in any of the `posed` point sets
    (the poses that open the body: an arm pressed to the torso hides its side until raised).
    Rays are cast once per group of triangles sharing a cell (0.6% of height), a facing (the
    nearest of the 32 directions) and a piece, from the group's largest triangle: dense
    characters have over a million faces."""
    from mathutils.bvhtree import BVHTree
    if not len(F):
        return np.zeros(0, bool)
    D, dirs = sky(), sky().tolist()

    def frame(P):
        a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
        N = np.cross(b - a, c - a)
        area = np.linalg.norm(N, axis=1)
        return (a + b + c) / 3, N / np.maximum(area, 1e-30)[:, None], area

    C, N, area = frame(P0)
    cell = np.floor((C - C.min(0)) / (0.006 * height)).astype(np.int64)
    dims = cell.max(0) + 1
    key = ((cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]) * SKY + np.argmax(N @ D.T, axis=1)
    _, key = np.unique(key, return_inverse=True)
    _, group = np.unique(key.ravel() * (int(lab.max()) + 1) + lab[F[:, 0]], return_inverse=True)
    group = group.ravel()
    order = np.lexsort((-area, group))
    rep = order[np.r_[True, group[order][1:] != group[order][:-1]]]  # largest triangle per group
    eps = 1e-4 * height
    out = np.zeros(len(rep), bool)
    for P in (P0, *posed):
        todo = np.flatnonzero(~out)
        C, N, _ = frame(P) if P is not P0 else (C, N, None)
        r = rep[todo]
        facing = N[r] @ D.T
        tries = np.argsort(-np.abs(facing), axis=1).tolist()  # straight out (or straight back) first
        ahead = (facing >= 0).tolist()
        front, back = (C[r] + eps * N[r]).tolist(), (C[r] - eps * N[r]).tolist()
        cast = BVHTree.FromPolygons(P.tolist(), F.tolist(), all_triangles=True).ray_cast
        for n, g in enumerate(todo.tolist()):
            esc = 0
            fr, bk, ah = front[n], back[n], ahead[n]
            for k in tries[n]:
                if cast(fr if ah[k] else bk, dirs[k])[0] is None:
                    esc += 1
                    if esc == OPEN_RAYS:
                        out[g] = True
                        break
    return out[group]


# Interpenetration: surface of one piece that a pose pushes inside another (a body poking through a
# sleeve is the sleeve sinking into the arm; a skirt passing into the thighs; a hand into the hip),
# which skin rules that let go of weights cause and tears never show. Pieces are the welded islands.
# A point counts in a pose when it lies behind the other piece's nearest face by more than
# PIERCE_FLOOR of the height and that piece closes round it (fewer than OPEN_RAYS of the 32 rays
# escape it, as outside() asks), and at rest it was near that piece (within PIERCE_NEAR of the
# height) but not inside it. So:
# - only neighbours count, whose motion against each other the weights decide (a sleeve and its
#   arm, a skirt and the thighs, a cape and the back): parts far apart at rest that a pose drives
#   together (a chibi's raised arms into its big head, 28% of its points) are the pose's doing;
# - layered clothes touching at rest, a hand in a pocket, a prop sunk in a hand, a head set into a
#   collar: points already inside at rest (with a looser ray count) never count;
# - an open shell (a cape, a skirt, hair cards, a sleeve) closes round nothing: rays escape past its
#   edges, so a point behind it is not inside it;
# - pieces under PIERCE_PIECE of the height across (an eye, a button) swallow nothing worth seeing;
# - what a pose makes inevitable (a cape behind a sitting seat, a hand at a raised thigh) is held to
#   the accepted version, as crumpling is, not to zero.
# Skin passing into skin of the same piece (an arm into its own torso) is not measured: a fold
# closes round a point without anything passing through.
PIERCE_FLOOR = 0.002
PIERCE_PIECE = 0.02
PIERCE_NEAR = 0.02


class Pierce:
    """Per pose: points of one piece inside another that were not at rest."""

    def __init__(self, P0, F, lab, height):
        self.P0, self.lab, self.H = P0, lab, height
        self.dirs = sky().tolist()
        tri_piece = lab[F[:, 0]]
        self.pieces = {}
        for k in np.unique(tri_piece):
            T = F[tri_piece == k]
            v, t = np.unique(T, return_inverse=True)
            lo, hi = P0[v].min(0), P0[v].max(0)
            if len(T) < 4 or np.linalg.norm(hi - lo) < PIERCE_PIECE * height:
                continue
            t = t.reshape(-1, 3)
            # Which way its faces point: a piece with inward faces (a mirrored object) flips the sign.
            a, b, c = P0[v][t[:, 0]], P0[v][t[:, 1]], P0[v][t[:, 2]]
            vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())
            self.pieces[int(k)] = (v, t.tolist(), -1.0 if vol < 0 else 1.0)
        self.rest = {}  # (point, piece) -> not to count: far from the piece at rest, or inside it
        self.rest_bvh = {}

    def _bvh(self, P, k):
        from mathutils.bvhtree import BVHTree
        v, t, _ = self.pieces[k]
        return BVHTree.FromPolygons(P[v].tolist(), t, all_triangles=True)

    def _inside(self, bvh, p, flip, deep):
        """Depth when p is behind the nearest face by more than `deep` and the piece closes round
        it; else None."""
        hit = bvh.find_nearest(p, 0.25 * self.H)
        if hit[0] is None:
            return None
        loc, nrm, _, dist = hit
        if flip * ((p[0] - loc[0]) * nrm[0] + (p[1] - loc[1]) * nrm[1] + (p[2] - loc[2]) * nrm[2]) >= -deep:
            return None
        return dist

    def _closed(self, bvh, p, most):
        esc = 0
        for d in self.dirs:
            if bvh.ray_cast(p, d)[0] is None:
                esc += 1
                if esc >= most:
                    return False
        return True

    def pose(self, P):
        """(per mille of points inside another piece, deepest as a share of height, where, which pieces)."""
        floor = PIERCE_FLOOR * self.H
        inside = np.zeros(len(P), bool)
        worst = (0.0, None, None)
        for k, (v, _, flip) in self.pieces.items():
            lo, hi = P[v].min(0), P[v].max(0)
            cand = np.flatnonzero((P >= lo).all(1) & (P <= hi).all(1) & (self.lab != k))
            if not len(cand):
                continue
            bvh = None
            for i in cand.tolist():
                if bvh is None:
                    bvh = self._bvh(P, k)
                p = P[i].tolist()
                depth = self._inside(bvh, p, flip, floor)
                if depth is None or not self._closed(bvh, p, OPEN_RAYS):
                    continue
                key = (i, k)
                if key not in self.rest:  # inside at rest: on the inner side and mostly closed round
                    if k not in self.rest_bvh:
                        self.rest_bvh[k] = self._bvh(self.P0, k)
                    q = self.P0[i].tolist()
                    self.rest[key] = (self.rest_bvh[k].find_nearest(q, PIERCE_NEAR * self.H)[0] is None
                                      or (self._inside(self.rest_bvh[k], q, flip, 0.0) is not None
                                          and self._closed(self.rest_bvh[k], q, 2 * OPEN_RAYS)))
                if self.rest[key]:
                    continue
                inside[i] = True
                if depth > worst[0]:
                    worst = (depth, i, k)
        return inside, worst


# The fair tear line (Hong, 2026-11-05: a raised arm on an arms-down model is judged against the
# stretch an ideal bend of that pose needs). The ideal bend ignores the rig's weights: skin far from
# any joint turns rigidly with its bone, and the rest settles as rigidly as it can (as-rigid-as-
# possible: per point the best rotation, then a Laplacian solve), on a decimated copy so dense
# characters stay quick. Written here from scratch: the key must not share the product's fitting
# code, or a climber could game it.
IDEAL_CAP = 4.0  # no test pose needs more (a raised arm's armpit about 2 to 3x); more means a bone
# was misassigned, and the line stays strict (6x at most) rather than excusing a real tear


def rotations(S):
    """Per point, the rotation closest to S (n, 3, 3), turning rest edges into deformed ones."""
    U, _, Vt = np.linalg.svd(S)
    R = Vt.transpose(0, 2, 1) @ U.transpose(0, 2, 1)
    bad = np.linalg.det(R) < 0
    if bad.any():
        U[bad, :, 2] *= -1
        R[bad] = Vt[bad].transpose(0, 2, 1) @ U[bad].transpose(0, 2, 1)
    return R


class Arap:
    """As-rigid-as-possible deformation of a triangle mesh X (n, 3), T (m, 3) with some points
    pinned. No scipy in Blender: sparse sums by bincount, conjugate gradients by hand."""

    def __init__(self, X, T):
        n = len(X)
        e = np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1)
        opp = np.r_[T[:, 2], T[:, 0], T[:, 1]]  # the corner facing each edge
        u, v = X[e[:, 0]] - X[opp], X[e[:, 1]] - X[opp]
        cot = (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-30)
        uk, inv = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True)
        # Cotangent weights, clamped: a decimated mesh has slivers and obtuse corners, whose
        # negative or huge weights would break the solver.
        self.w = np.clip(np.bincount(inv.ravel(), 0.5 * cot, len(uk)), 0.02, 5.0)
        self.i, self.j, self.n = uk // n, uk % n, n
        self.diag = self.ends(self.w)
        self.e0 = X[self.i] - X[self.j]

    def ends(self, v):
        """Per point, the sum of an edge quantity over the edges it ends."""
        if v.ndim == 1:
            return np.bincount(self.i, v, self.n) + np.bincount(self.j, v, self.n)
        return np.stack([self.ends(v[:, c]) for c in range(v.shape[1])], 1)

    def solve(self, pinned, target, R, iters=10, first=200, later=40, tol=1e-4):
        """pinned: bool (n,); target: (n, 3), where pinned points go (and where the rest start);
        R: (n, 3, 3) starting rotations. Only free points are solved for (Jacobi-preconditioned
        conjugate gradients, warm started). Returns positions and rotations."""
        p = target.copy()
        free = np.flatnonzero(~pinned)
        nf = len(free)
        if not nf:
            return p, R
        at = np.full(self.n, -1)
        at[free] = np.arange(nf)
        ff = (at[self.i] >= 0) & (at[self.j] >= 0)
        fi, fj, fw = at[self.i[ff]], at[self.j[ff]], self.w[ff]
        diag = np.maximum(self.diag[free], 1e-12)[:, None]

        def lap(z):
            return diag * z - np.stack([np.bincount(fi, fw * z[fj, c], nf) + np.bincount(fj, fw * z[fi, c], nf)
                                        for c in range(3)], 1)

        # Pinned neighbours are known: their pull moves to the right-hand side.
        fp = (at[self.i] >= 0) & (at[self.j] < 0)
        pf = (at[self.i] < 0) & (at[self.j] >= 0)
        pull = np.stack([np.bincount(at[self.i[fp]], self.w[fp] * p[self.j[fp], c], nf)
                         + np.bincount(at[self.j[pf]], self.w[pf] * p[self.i[pf], c], nf) for c in range(3)], 1)
        x = p[free]
        for it in range(iters):
            r_e = self.w[:, None] * np.einsum("eab,eb->ea", 0.5 * (R[self.i] + R[self.j]), self.e0)
            b = (np.stack([np.bincount(self.i, r_e[:, c], self.n) - np.bincount(self.j, r_e[:, c], self.n)
                           for c in range(3)], 1))[free] + pull
            res = b - lap(x)
            z = res / diag
            d = z.copy()
            rz = (res * z).sum(0)
            stop = tol * max(np.linalg.norm(b), 1e-30)
            for _ in range(first if it == 0 else later):
                if np.linalg.norm(res) < stop:
                    break
                Ad = lap(d)
                alpha = rz / np.maximum((d * Ad).sum(0), 1e-30)
                x += alpha * d
                res -= alpha * Ad
                z = res / diag
                rz2 = (res * z).sum(0)
                d = z + (rz2 / np.maximum(rz, 1e-30)) * d
                rz = rz2
            p[free] = x
            e1 = p[self.i] - p[self.j]
            S = self.ends((self.w[:, None, None] * self.e0[:, :, None] * e1[:, None, :]).reshape(-1, 9))
            R = R.copy()
            R[free] = rotations(S[free].reshape(-1, 3, 3))
        return p, R

    def gradients(self, p, normals, R):
        """Per point, the linear map that best turns its rest edges into the deformed ones (its
        normal carried by its rotation, so the map is whole): how the surface stretches there."""
        e1 = p[self.i] - p[self.j]
        A = self.ends((self.e0[:, :, None] * self.e0[:, None, :]).reshape(-1, 9)).reshape(-1, 3, 3)
        B = self.ends((e1[:, :, None] * self.e0[:, None, :]).reshape(-1, 9)).reshape(-1, 3, 3)
        s = self.ends((self.e0 ** 2).sum(1)) / np.maximum(self.ends(np.ones(len(self.i))), 1)
        n1 = np.einsum("nab,nb->na", R, normals)
        A += s[:, None, None] * normals[:, :, None] * normals[:, None, :]
        B += s[:, None, None] * n1[:, :, None] * normals[:, None, :]
        return B @ np.linalg.pinv(A)


class Ideal:
    """The ideal bend of each pose on a decimated copy of the character, made at rest.

    Each decimated point belongs to the nearest deform bone it sees through its own mesh (sees(),
    so torso skin beside a hanging arm is not taken for the arm's, while a separate sleeve is).
    It is pinned to that bone when it sits well inside it: between a quarter and three quarters of
    the way along, or past an end where no other bone joins (the top of the head, a fingertip),
    and about as far from it as the bone's own skin. A
    piece with nothing pinned rides whole with its bone. stretch() gives, for full-resolution edges,
    how far the ideal bend stretches the surface around them, from the nearest decimated points."""

    def __init__(self, rig, meshes, height, target=25000):
        from mathutils.bvhtree import BVHTree
        from mathutils.kdtree import KDTree
        ctx = bpy.context
        dg = ctx.evaluated_depsgraph_get()
        total = sum(len(m.data.vertices) for m in meshes)
        X, T, own, off = [], [], [], 0
        for k, m in enumerate(meshes):
            me = bpy.data.meshes.new_from_object(m.evaluated_get(dg))  # the skin at rest
            tmp = bpy.data.objects.new("rf_ideal", me)
            ctx.scene.collection.objects.link(tmp)
            # Imports split a mesh along hard edges: weld the open borders shut, and only those (a
            # hand whose skin touches the groin at a point must not be sewn to it).
            le = np.empty(len(me.loops), np.int64)
            me.loops.foreach_get("edge_index", le)
            ev_ = np.empty(len(me.edges) * 2, np.int64)
            me.edges.foreach_get("vertices", ev_)
            border = np.unique(ev_.reshape(-1, 2)[np.bincount(le, minlength=len(me.edges)) == 1])
            weld = tmp.modifiers.new("weld", "WELD")
            weld.merge_threshold = 1e-5 * height / max(max(m.matrix_world.to_scale()), 1e-9)
            if len(border):
                tmp.vertex_groups.new(name="border").add(border.tolist(), 1.0, "REPLACE")
                weld.vertex_group = "border"
            else:
                tmp.modifiers.remove(weld)
            dec = tmp.modifiers.new("decimate", "DECIMATE")
            dec.ratio = min(1.0, max(target / max(total, 1), 300 / max(len(me.vertices), 1)))
            dec.use_collapse_triangulate = True
            ev = tmp.evaluated_get(ctx.evaluated_depsgraph_get())
            dm = ev.to_mesh()
            dm.calc_loop_triangles()
            co = np.empty(len(dm.vertices) * 3)
            dm.vertices.foreach_get("co", co)
            t = np.empty(len(dm.loop_triangles) * 3, np.int64)
            dm.loop_triangles.foreach_get("vertices", t)
            ev.to_mesh_clear()
            bpy.data.objects.remove(tmp)
            bpy.data.meshes.remove(me)
            t = t.reshape(-1, 3)
            used, t = np.unique(t, return_inverse=True)  # points on no triangle are dropped
            mw = np.array(m.matrix_world)
            X.append(co.reshape(-1, 3)[used] @ mw[:3, :3].T + mw[:3, 3])
            T.append(t.reshape(-1, 3) + off)
            own.append(np.full(len(used), k))
            off += len(used)
        X, T, own = np.concatenate(X), np.concatenate(T), np.concatenate(own)
        self.X, self.T, self.own = X, T, own
        self.arap = Arap(X, T)
        nrm = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
        self.normals = np.stack([np.bincount(T.ravel(), np.repeat(nrm[:, c], 3), len(X)) for c in range(3)], 1)
        self.normals /= np.maximum(np.linalg.norm(self.normals, axis=1), 1e-30)[:, None]
        # Bones, and which of their ends are joints (another deform bone starts or ends there).
        rmw = rig.matrix_world
        # Not a shoulder or hip helper: the ideal bend is the body's own, not shaped by the rig under test.
        self.bones = [b.name for b in rig.data.bones if b.use_deform and b.get("rf_role") != "root"
                      and not str(b.get("rf_role", "")).startswith(("upperarm_swing", "thigh_swing"))]
        H = np.array([rmw @ rig.data.bones[n].head_local for n in self.bones])
        Tl = np.array([rmw @ rig.data.bones[n].tail_local for n in self.bones])
        size = np.maximum(np.linalg.norm(Tl - H, axis=1), 1e-9)
        ends = np.r_[H, Tl]

        def joint(p, b):
            d = np.linalg.norm(ends - p, axis=1)
            d[[b, b + len(H)]] = np.inf
            return d.min() < 0.15 * size[b]

        lo = np.array([0.25 if joint(H[b], b) else -1.0 for b in range(len(H))])
        hi = np.array([0.75 if joint(Tl[b], b) else 2.0 for b in range(len(H))])
        dvec = Tl - H
        u = np.clip(np.einsum("nbc,bc->nb", X[:, None, :] - H[None], dvec) / (size ** 2)[None], 0, 1)
        dist = np.linalg.norm(X[:, None, :] - (H[None] + u[..., None] * dvec[None]), axis=2)
        near = np.argsort(dist, axis=1)[:, :3]
        self.trees, walls, Xl = [], [], X.tolist()  # per mesh: its points to look up, its surface
        for k in range(len(meshes)):
            idx = np.flatnonzero(own == k)
            kd = KDTree(len(idx))
            for i in idx:
                kd.insert(X[i], int(i))
            kd.balance()
            self.trees.append(kd)
            tk = T[own[T[:, 0]] == k]
            walls.append(BVHTree.FromPolygons(Xl, tk.tolist(), all_triangles=True) if len(tk) else None)
        eps = 1e-3 * height

        def sees(i, b):
            """The bone lies behind the surface at point i (a body may come in several meshes:
            thigh skin beside a hanging hand faces the hand), and nothing of point i's own mesh
            lies between them (torso skin beside a hanging arm would cross the arm's skin; a
            separate sleeve crosses nothing of its own). Layers inside one mesh block too, so such
            a point is left free: the strict side."""
            v = H[b] + u[i, b] * dvec[b] - X[i]
            L = float(np.linalg.norm(v))
            if L <= 2 * eps:
                return True
            if v @ self.normals[i] > -0.2 * L:  # beside or in front of the surface, not behind it
                return False
            bvh = walls[own[i]]
            return bvh is None or bvh.ray_cast(X[i] + v / L * eps, v / L, L - 2 * eps)[0] is None

        bone = near[:, 0].copy()
        seen = np.zeros(len(X), bool)
        for c in range(near.shape[1]):
            for i in np.flatnonzero(~seen).tolist():
                if sees(i, near[i, c]):
                    bone[i], seen[i] = near[i, c], True
        rows = np.arange(len(X))
        ub, db = u[rows, bone], dist[rows, bone]
        # Only skin about as far from the bone as its own (within 1.5x the bone's median): a hand
        # sunk into a thigh would otherwise claim the groin and the thigh around its fingertips.
        own_r = np.array([np.median(db[seen & (bone == k)]) if (seen & (bone == k)).any() else 0.0
                          for k in range(len(H))])
        pinned = seen & (ub >= lo[bone]) & (ub <= hi[bone]) & (db <= 1.5 * own_r[bone])
        # And only where walking the surface agrees: each bone's surest points spread over the
        # mesh, and a point keeps its pin when the bone that reaches it first is the same. The
        # surest points have the bone as their nearest outright and wrap around it (most of a
        # ring, as for the riders): hip skin behind a hanging hand whose bone sits just inside
        # the hip is a patch on one side (gaps of 230 degrees and more), a limb's skin a ring.
        cand = pinned & (near[:, 0] == bone)
        seeds = np.zeros(len(X), bool)
        E2 = np.c_[self.arap.i, self.arap.j]
        for k in np.unique(bone[cand]):
            ck = cand & (bone == k)
            part = islands(len(X), E2[ck[E2[:, 0]] & ck[E2[:, 1]]])
            ax = dvec[k] / size[k]
            side = np.cross(ax, (1.0, 0, 0) if abs(ax[0]) < 0.9 else (0, 1.0, 0))
            side /= np.linalg.norm(side)
            rel = X - H[k]
            ang = np.degrees(np.arctan2(rel @ np.cross(ax, side), rel @ side))
            for p in np.unique(part[ck]):
                idx = np.flatnonzero(ck & (part == p))
                a = np.sort(ang[idx])
                if len(idx) >= 4 and np.diff(np.r_[a, a[0] + 360]).max() < 150:
                    seeds[idx] = True
        pinned &= self.spread(np.where(seeds, bone, -1), seeds) == bone
        # A piece with nothing pinned (a helmet, a buckle) rides whole with its bone.
        lab = islands(len(X), np.c_[self.arap.i, self.arap.j])
        for piece in np.unique(lab):
            idx = np.flatnonzero(lab == piece)
            if not pinned[idx].any():
                bone[idx] = np.bincount(bone[idx]).argmax()
                pinned[idx] = True
        # Free points start out turning with the nearest pinned point along the surface (not
        # through the air: a hand resting on a thigh must not lift the thigh with it).
        self.start = self.spread(np.where(pinned, bone, 0), pinned)
        self.bone, self.pinned, self.rig = bone, pinned, rig

    def spread(self, label, have):
        """Labels carried from the points that `have` one to the rest, a ring of neighbours at a
        time over the decimated mesh (pieces nothing reaches keep theirs)."""
        label, have = label.copy(), have.copy()
        i, j = self.arap.i, self.arap.j
        while True:
            a, b = have[i] & ~have[j], have[j] & ~have[i]
            if not (a.any() or b.any()):
                return label
            label[j[a]], label[i[b]] = label[i[a]], label[j[b]]
            have[j[a]] = have[i[b]] = True

    def pose(self):
        """The ideal bend of the pose the rig holds now: per decimated point, how the surface
        around it stretches (a 3x3 map)."""
        rig, rmw = self.rig, np.array(self.rig.matrix_world)
        M = np.array([rmw @ np.array(rig.pose.bones[n].matrix) @ np.linalg.inv(rmw @ np.array(rig.data.bones[n].matrix_local))
                      for n in self.bones])
        Rb = rotations(M[:, :3, :3].transpose(0, 2, 1))  # nearest rotation to each bone's motion
        target = np.einsum("nab,nb->na", M[self.start, :3, :3], self.X) + M[self.start, :3, 3]
        p, R = self.arap.solve(self.pinned, target, Rb[self.start])
        self.F = self.arap.gradients(p, self.normals, R)
        return self.F

    def stretch(self, P0, E, owner, which):
        """For full-resolution edges `which`: the most the ideal bend stretches them, over the four
        decimated points nearest each edge's middle on the same mesh, up to IDEAL_CAP."""
        out = np.ones(len(which))
        for n, e in enumerate(which.tolist()):
            a, b = E[e]
            kd = self.trees[owner[a]]
            e0 = P0[a] - P0[b]
            near = [i for _, i, _ in kd.find_n((P0[a] + P0[b]) / 2, 4)]
            if near:
                out[n] = np.linalg.norm(self.F[near] @ e0, axis=1).max() / max(np.linalg.norm(e0), 1e-12)
        return np.minimum(out, IDEAL_CAP)


# Named regions, for continuous per-region numbers the climb can follow (no case judges them): each
# is the skin weighted mostly to a pair of the rig's own bones that meet at a joint (together at
# least REGION_SHARE, each at least REGION_EACH), so it is wherever this rig blends that joint.
# Shoulder skin is split at the shoulder joint into the armpit (the side the arm folds toward:
# below a level arm, inside a hanging one) and the top; hip skin into the seat (behind) and the
# groin (in front). Helpers count as the bone they help (the forearm twist as the forearm, the
# shoulder and hip swings as the upper arm and thigh).
REGION_SHARE, REGION_EACH = 0.8, 0.1
REGION_EDGES = 20  # outside edges a region needs for a fold share (one edge of a coarse mini read 0 or 1000)
REGIONS = {"armpit": ("upperarm", ("clavicle", "spine_03")), "shoulder_top": ("upperarm", ("clavicle", "spine_03")),
           "elbow": ("upperarm", ("forearm",)), "wrist": ("forearm", ("hand",)), "seat": ("thigh", ("pelvis",)),
           "groin": ("thigh", ("pelvis",)), "knee": ("thigh", ("shin",))}
HELPS = {"forearm_twist": "forearm", "upperarm_twist": "upperarm", "deltoid": "upperarm", "upperarm_swing": "upperarm", "thigh_swing": "thigh"}


def cap_roll(rig, s, P0, P, skip=None):
    """How much of the upper arm's roll (about itself, since rest) the skin of the deltoid's cap takes:
    the median turn about the arm's axis of points a twentieth to a quarter of the way down it,
    within 0.6 of its length of the axis, but `skip` (pieces that ride the upper arm whole, such as a
    robot's shoulder plate, which should roll with it). None when the arm did not roll or has no
    skin there."""
    mw = rig.matrix_world
    b, p = rig.data.bones[f"upperarm.{s}"], rig.pose.bones[f"upperarm.{s}"]
    J, E = np.array(mw @ b.head_local), np.array(mw @ b.tail_local)
    d = E - J
    L = float(np.linalg.norm(d))
    u = d / max(L, 1e-12)
    q = (p.matrix.to_3x3() @ b.matrix_local.to_3x3().inverted()).to_quaternion()
    if q.angle < 1e-3:
        return None
    roll = q.angle * (1 if Vector(q.axis).dot(Vector(u)) >= 0 else -1)
    x = (P0 - J) @ u / L
    rad = P0 - J - np.outer((P0 - J) @ u, u)
    rr = np.linalg.norm(rad, axis=1)
    sel = (x > 0.05) & (x < 0.25) & (rr < 0.6 * L) & (rr > 1e-9)
    if skip is not None:
        sel &= ~skip
    if sel.sum() < 4 or abs(roll) < 1e-3:
        return None
    a = rad[sel] / rr[sel, None]
    c = P[sel] - J - np.outer((P[sel] - J) @ u, u)  # the arm's direction stays put in this pose
    c /= np.maximum(np.linalg.norm(c, axis=1), 1e-12)[:, None]
    ang = np.arctan2(np.cross(a, c) @ u, np.einsum("ij,ij->i", a, c))
    return float(np.median(ang) / roll)


def role_weights(rig, meshes, n):
    """{(base role, side): each point's share of its weight}, helpers counted as the bone they help."""
    role = {}
    for b in rig.data.bones:
        if b.use_deform and b.get("rf_role"):
            base, _, side = b["rf_role"].partition(".")
            role[b.name] = (HELPS.get(base, base), side)
    keys = sorted(set(role.values()))
    col = {k: i for i, k in enumerate(keys)}
    pts, cols, ws = [], [], []  # every weight once, summed with numpy (a dense body has millions)
    off = 0
    for m in meshes:
        gi = {g.index: col[role[g.name]] for g in m.vertex_groups if g.name in role}
        for v in m.data.vertices:
            for g in v.groups:
                c = gi.get(g.group)
                if c is not None:
                    pts.append(off + v.index)
                    cols.append(c)
                    ws.append(g.weight)
        off += len(m.data.vertices)
    flat = np.bincount(np.array(cols, np.int64) * n + np.array(pts, np.int64), np.array(ws),
                       len(keys) * n).reshape(len(keys), n) if keys else np.zeros((0, n))
    W = {k: flat[i] for i, k in enumerate(keys)}  # (base role, side) -> weight per point
    tot = flat.sum(0)
    return {k: np.divide(w, tot, out=np.zeros_like(w), where=tot > 0) for k, w in W.items()}


def regions(rig, meshes, P0, F, TF, EF, E):
    """{region.side: (its points, its edges (both ends in it), its two-face edges (both faces in it))}."""
    mw = rig.matrix_world
    W = role_weights(rig, meshes, len(P0))
    zero = np.zeros(len(P0))
    out = {}
    for s in "LR":
        arm = rig.data.bones.get(f"upperarm.{s}")
        thigh = rig.data.bones.get(f"thigh.{s}")
        if arm is None or thigh is None:
            continue
        S, T = np.array(mw @ arm.head_local), np.array(mw @ arm.tail_local)
        d = (T - S) / max(np.linalg.norm(T - S), 1e-12)
        up = np.array((0, 0, 1.0)) - d[2] * d  # toward the top of the shoulder, square to the arm
        up /= max(np.linalg.norm(up), 1e-12)
        hip_y = (mw @ thigh.head_local).y
        for name, (a, bs) in REGIONS.items():
            wa = W.get((a, s), zero)
            wb = sum((W.get((b, s), zero) + W.get((b, ""), zero) for b in bs), zero)
            inside = (wa + wb >= REGION_SHARE) & (np.minimum(wa, wb) >= REGION_EACH)
            if name == "armpit":
                inside &= (P0 - S) @ up < 0
            elif name == "shoulder_top":
                inside &= (P0 - S) @ up >= 0
            elif name == "seat":
                inside &= P0[:, 1] > hip_y
            elif name == "groin":
                inside &= P0[:, 1] <= hip_y
            tri_in = inside[F].all(1)
            face_in = np.bincount(TF[~tri_in], minlength=int(TF.max()) + 1 if len(TF) else 0) == 0
            out[f"{name}.{s}"] = (inside, inside[E[:, 0]] & inside[E[:, 1]] if len(E) else np.zeros(0, bool),
                                  face_in[EF[:, 0]] & face_in[EF[:, 1]] if len(EF) else np.zeros(0, bool))
    return out


LAST_RIDERS = {}  # the points the last deform() watched for skin lag, per bone: {bone: point indices}


def deform(rig, meshes, height, poses=POSES, riders=None):
    """Per pose (`poses`, all of them by default): tears along edges, gaps between pieces that touched at rest, small rigid pieces that
    bend, and surface area that collapses or smears; plus whether the pose was reached. `riders`: the
    points to watch for skin lag (LAST_RIDERS of another measurement of the same meshes), so a rig
    whose joints moved is held to the same skin as the rig it is compared with: chosen afresh along
    a shortened thigh, the window took in shorts made to ride the pelvis (q_lis)."""
    from mathutils.kdtree import KDTree
    ctx = bpy.context
    hidden = []
    for m in meshes:
        for md in m.modifiers:
            if md.type in ("SUBSURF", "MULTIRES") and md.show_viewport:
                md.show_viewport = False
                hidden.append(md)

    def geometry():
        """Points, edges, each point's mesh, the normals of the two faces on each two-face edge,
        triangles; and which face each of those edges joins (two columns) and each triangle is of."""
        dg = ctx.evaluated_depsgraph_get()
        P, E, owner, N1, N2, F, EF, TF = [], [], [], [], [], [], [], []
        off = foff = 0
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
            EF.append(np.c_[lp[first[two]], lp[first[two] + 1]] + foff)
            tp = np.empty(len(me.loop_triangles), np.int64)
            me.loop_triangles.foreach_get("polygon_index", tp)
            TF.append(tp + foff)
            P.append(co)
            E.append(e.reshape(-1, 2) + off)
            F.append(t.reshape(-1, 3) + off)
            owner.append(np.full(len(co), i))
            off += len(co)
            foff += len(me.polygons)
            m.evaluated_get(dg).to_mesh_clear()

        def cat(xs, w):
            return np.concatenate(xs) if xs else np.zeros((0, w))

        return (np.concatenate(P), cat(E, 2).astype(np.int64), np.concatenate(owner), cat(N1, 3), cat(N2, 3),
                cat(F, 3).astype(np.int64), cat(EF, 2).astype(np.int64), np.concatenate(TF).astype(np.int64))

    def area(P, F):
        return 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)

    def fold(n1, n2):
        return np.degrees(np.arccos(np.clip((n1 * n2).sum(1), -1.0, 1.0)))

    apply_pose(rig, "rest")
    rest_hips = (rig.matrix_world @ rig.pose.bones["pelvis"].head).z
    P0, E, owner, A1, A2, F, EF, TF = geometry()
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
    given = riders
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

    if given is not None:
        riders = {n: idx for n, idx in given.items() if n in rig.data.bones and len(idx) and idx.max() < len(P0)}
    LAST_RIDERS.clear()
    LAST_RIDERS.update(riders)
    rest_local = {n: local(n, P0[idx], False) for n, idx in riders.items()}
    # Crumpling counts on outside surfaces only: an edge when both its faces are outside.
    clock = {}
    t0 = time.time()
    opened = []
    for kind in ("arms_up", "kick_side"):
        apply_pose(rig, kind)
        P = geometry()[0]
        if len(P) == len(P0):
            opened.append(P)
    apply_pose(rig, "rest")
    tri_out = outside(P0, F, lab, height, opened)
    face_out = np.zeros(int(TF.max()) + 1 if len(TF) else 0, bool)
    face_out[TF[tri_out]] = True
    edge_out = face_out[EF[:, 0]] & face_out[EF[:, 1]] if len(EF) else np.zeros(0, bool)
    total_out = max(S0[tri_out].sum(), 1e-12)
    clock["outside"] = round(time.time() - t0, 1)
    t0 = time.time()
    ideal = Ideal(rig, meshes, height)
    clock["ideal_setup"] = round(time.time() - t0, 1)
    clock["ideal_poses"] = 0.0
    pierce = Pierce(P0, F, lab, height)
    clock["interpenetration"] = 0.0
    named = regions(rig, meshes, P0, F, TF, EF, E)
    # Pieces riding an upper arm whole (a robot's shoulder plate): the cap check leaves them out.
    RW = role_weights(rig, meshes, len(P0))
    whole = {}
    for s in "LR":
        on = RW.get(("upperarm", s), np.zeros(len(P0))) >= 0.98
        bad = np.unique(lab[~on])
        whole[s] = on & ~np.isin(lab, bad)
    res = {"outside": {"area": round(float(S0[tri_out].sum() / total), 4),
                       "edges": round(float(edge_out.mean()), 4) if len(edge_out) else 1.0,
                       "fold_edges": int(edge_out.sum()),  # how many edges the per mille counts are over
                       "pinned": round(float(ideal.pinned.mean()), 3), "ideal_points": len(ideal.X)},
           "points": len(P0),  # how many points the interpenetration per mille counts are over
           "timing": clock}
    for kind in poses:
        missing = apply_pose(rig, kind)
        got, short = reached(rig, kind, rest_hips)
        P, _, _, B1, B2, _, _, _ = geometry()
        if len(P) != len(P0):
            res[kind] = {"error": "vertex count changed while posing"}
            continue
        if kind == "arm_roll":
            for s in "LR":
                share = cap_roll(rig, s, P0, P, whole[s])
                if share is not None:
                    got[f"cap.{s} roll kept off"] = round(1.0 - share, 3)
                    if share > CAP_ROLL:
                        short.append(f"cap.{s} roll kept off")
        L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
        ratio = L / L0
        raw = ratio > 3.0
        # The fair line: an edge tears past 3x or past 1.5x what the ideal bend stretches it to,
        # whichever is more. Only edges past 3x need the ideal bend.
        torn = raw.copy()
        ideal_worst = 1.0
        if raw.any():
            t0 = time.time()
            ideal.pose()
            which = np.flatnonzero(raw)
            need = ideal.stretch(P0, E, owner, which)
            torn[which] = ratio[which] > np.maximum(3.0, 1.5 * need)
            ideal_worst = float(need.max())
            clock["ideal_poses"] = round(clock["ideal_poses"] + time.time() - t0, 1)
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
            "tears_raw": int((raw & (L > 0.004 * height)).sum()), "big_tears_raw": int((raw & (L > 0.01 * height)).sum()),
            "ideal_worst": round(ideal_worst, 2),  # the most the ideal bend stretches an edge past 3x
            "gaps": int((D > 0.004 * height).sum()), "big_gaps": int((D > 0.01 * height).sum()),
            "rigid_bent": int((small & ~spans & (bend > 0.05)).sum()), "small_pieces": int(small.sum()),
            "bent_pieces": [{"center": [round(c / height, 3) for c in (lo[k] + hi[k]) / 2],
                             "size": round(float(np.linalg.norm(hi[k] - lo[k])) / height, 3),
                             "bend": round(float(bend[k]), 3)}
                            for k in np.flatnonzero(small & ~spans & (bend > 0.05))[:8]],
            "lag": round(worst_lag[1], 4), "lag_bone": worst_lag[0],
            "collapsed_permille": round(float(S0[(S < 0.3) & tri_out].sum() / total_out * 1000), 2),
            "smeared_permille": round(float(S0[S > 3.0].sum() / total * 1000), 2),
        }
        grow = fold(B1, B2) - F0 if len(F0) == len(B1) else np.zeros(0)
        seen = edge_out if len(grow) else np.zeros(0, bool)
        out["folds_permille"] = round(float((grow[seen] > 40).mean() * 1000), 2) if seen.any() else 0.0
        # Gentler bends too: a belly rippling under the hands bends its edges 15 to 40 degrees and
        # passed every other check.
        out["creases_permille"] = round(float((grow[seen] > 15).mean() * 1000), 2) if seen.any() else 0.0
        # Per region: the worst stretch of its edges, and the per mille of its outside edges folded
        # past 40 degrees (null where it has none).
        out["regions"] = {}
        for name, (_, em, fm) in named.items():
            fm = fm & seen if len(grow) else np.zeros(0, bool)
            out["regions"][name] = [round(float(ratio[em].max()), 2) if em.any() else None,
                                    round(float((grow[fm] > 40).mean() * 1000), 1) if fm.sum() >= REGION_EDGES else None]
        if out["tears"]:
            i = int(np.argmax(np.where(torn, L, 0)))
            out["longest_tear"] = {"at": [round(c / height, 3) for c in P0[E[i, 0]]],
                                   "length": round(float(L[i] / height), 4), "ratio": round(float(ratio[i]), 1),
                                   "mesh": meshes[owner[E[i, 0]]].name}
        if out["gaps"]:
            i = int(np.argmax(D))
            out["widest_gap"] = {"at": [round(c / height, 3) for c in P0[pa[i]]], "width": round(float(D[i] / height), 4),
                                 "meshes": [meshes[owner[pa[i]]].name, meshes[owner[pb_[i]]].name]}
        t0 = time.time()
        inside, (depth, i, k) = pierce.pose(P)
        out["interpenetration"] = {"permille": round(float(inside.mean() * 1000), 2), "depth": round(float(depth / height), 4)}
        if i is not None:
            out["interpenetration"].update(at=[round(c / height, 3) for c in P0[i]],
                                           meshes=[meshes[owner[i]].name, meshes[owner[pierce.pieces[k][0][0]]].name])
        clock["interpenetration"] = round(clock["interpenetration"] + time.time() - t0, 1)
        res[kind] = out
    apply_pose(rig, "rest")
    for md in hidden:
        md.show_viewport = True
    res["riders"] = {n: len(idx) for n, idx in riders.items()}  # points each limb bone's skin check watches
    res["regions"] = {n: int(pts.sum()) for n, (pts, _, _) in named.items()}  # points in each named region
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
        res["meshes"] = [o.name for o in meshes]  # in the order deform() read them
        res["stretch"] = deform(rig, meshes, height, a.get("poses", POSES))
        if a.get("animator", True):
            res["animator"] = bl.animator_check(rig)
        if artist:
            res["artist_weights"] = weight_agreement(rig, meshes, artist)
        blend = os.path.join(out, "rigged.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        if a.get("export", True):
            bl.do_export({"blend": blend, "out": out, "engines": ["UNITY", "UNREAL", "GODOT"], "keyer": key_poses})
            exp = json.load(open(os.path.join(out, "export.json")))
            res["export"] = {e: {k: v["check"].get(k) for k in ("pose_error_mm", "missing_bones", "clips", "anim", "bones",
                                                                 "skinned_meshes", "leg_stretched", "stretch_scale_error",
                                                                 "stretch_skin_error_mm")} for e, v in exp.items()}
            res["export_meshes"] = len(skinned)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["trace"] = traceback.format_exc()[-2000:]
    if "error" not in res and a.get("repin", True):
        # Where repinning puts the joints: the answer when it is an artist's (artist rigs, and their
        # posed copies in posed/, which keep the artist's joints); the simple estimate on the TNC
        # builds (Hong's own adult characters with no answer); on any other character every joint
        # nudged 2% of height toward the next (the estimate put a goblin's hips in its belly, and
        # the fixtures' stored hips and knees are an old Rigifier rig's guess, not an answer).
        src = os.path.abspath(a["source"])
        folder = os.path.basename(os.path.dirname(src))
        tnc = folder == "tnc" or os.path.basename(src) == "generated_tnc.blend"
        how = "answer" if a.get("artist") or folder == "posed" else "estimate" if tnc else "nudge"
        res["repin"] = repin(res, out, how, a.get("poses", POSES), a.get("animator", True))
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1, default=str)


REPIN = {"hip": 0.50, "knee": 0.27}  # where a user re-pins a hip and knee: share of height above the floor
# With no answer and no estimate: every joint moved this % of height toward the next. A stand-in, not
# where a user would put the joints (reported as "nudge"); later, joints read from the mesh's own
# landmarks (where the legs part, where a limb narrows at the knee and elbow) would be closer.
NUDGE = 2.0


def repin(res, out, how, poses, animator):
    """The one-click rig with its joints moved where a user would put them, through Adjust Joints and
    the real Apply Joints (DECISIONS.md, 2026-11-11: the user repins joints after the click): the
    answer's hips, knees, shoulders and elbows (`how` "answer": artist rigs and their posed copies),
    or, with no trustworthy answer ("estimate"), hips at REPIN["hip"] of the height and knees at
    REPIN["knee"] on the leg's own line, pelvis and spine stretched to match, arms kept. Stub arms
    are never moved. Then the poses, the weights, and (`animator`) the animator check and the bend
    check again; no detection or export. The cached rigged.blend stays the one-click rig."""
    import nudge  # the nudge harness's moves, Apply Joints and checks, tested there
    t0 = time.time()
    watched = dict(LAST_RIDERS)  # the one-click measurement's: the same skin is watched after the move
    try:
        bpy.ops.wm.open_mainfile(filepath=os.path.join(out, "rigged.blend"), load_ui=False)
        rig = next(o for o in bpy.data.objects if pipeline.is_rig(o))
        H = float(res["height"])
        def moves_for(how):
            trial = {"answer": "artist", "estimate": "repin", "nudge": f"all/toward/{NUDGE:g}"}[how]
            found = dict(nudge._trials(rig, res, {"trials": [trial.split("/")[0]], "repin": REPIN, "sizes": [NUDGE]}))
            return found.get(trial)

        moves = moves_for(how)
        if not moves and how == "answer":  # an artist answer naming none of these joints (a robot, a mech)
            how = "nudge"
            moves = moves_for(how)
        if not moves:
            return {"skipped": f"no joints to repin ({how})"}
        before = nudge._deform_bones(rig)
        helpers = nudge._apply(rig, moves, H)
        r = {"how": how, "moves": {n: [round(c, 5) for c in p] for n, p in moves.items()},
             "moved": round(nudge._check(rig, before, moves, H, helpers), 4)}
        # The one-click measurement's meshes in its order (its watched points index into them).
        meshes = [bpy.data.objects[n] for n in res["meshes"]]
        for o in meshes:  # as the one-click measurement: linear skinning only
            for md in o.modifiers:
                if md.type == "ARMATURE":
                    md.use_deform_preserve_volume = False
        r["stretch"] = deform(rig, meshes, H, poses, riders=dict(watched))
        r["weights"] = deform_weights(rig, meshes)
        if animator:
            r["drift"] = bl.rest_drift(rig)
            r["animator"] = bl.animator_check(rig)
            r["bends"] = bl.bend_check(rig)
        r["seconds"] = round(time.time() - t0, 1)
        return json.loads(json.dumps(r, default=float))
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}


if __name__ == "__main__":  # sheets.py imports the poses
    main()
