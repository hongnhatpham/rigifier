"""Animator controls on top of the deform skeleton.

Deform bones never get keys: each one copies a control (`c_*`) or a mechanism bone (`mch_*`), so
animators get IK/FK limbs while engines get a clean skeleton with the motion baked in.
Rebuilding deletes every non-deform bone and makes them again from the deform bones, which is how
adjusted joints take effect.
"""

from __future__ import annotations

import math
import re

import bpy
import numpy as np
from mathutils import Vector

from . import modules, parts
from .skeleton import FINGER_BONES, ROLE, SWING, swing_mid, swing_pole

WIDGETS = "RF_Widgets"
GEN = "rf_gen"  # tag on every bone the builder makes; untagged bones are the user's and survive

# What each space-switching control can follow, in order of its "space" property.
SPACES = {
    "c_hand_ik": ("Root", "Hips", "Chest", "Head"),
    "c_foot_ik": ("Root", "Hips"),
    "c_head": ("Neck", "Root"),
    "c_upperarm_fk": ("Chest", "Root"),
}
SPACE_TARGETS = {
    "c_hand_ik": ("c_root", "c_pelvis", "c_spine_03", "c_head"),
    "c_foot_ik": ("c_root", "c_pelvis"),
    "c_head": ("c_neck", "c_root"),
    "c_upperarm_fk": ("c_clavicle.{s}", "c_root"),
}
SIDES = ("L", "R")

# Bone collections and whether they start visible.
COLLECTIONS = {
    "Torso": True,
    "Arm IK": True,
    "Arm FK": False,
    "Leg IK": True,
    "Leg FK": False,
    "Fingers": True,
    "Parts": True,
    "Parts IK": True,
    "Parts FK": False,
    "Deform": False,
    "Mechanism": False,
}
COLOR = {"L": "THEME04", "R": "THEME01", None: "THEME09"}
# Share of the elbow's rise above shoulder level that the shoulder joint follows (the clavicle's
# "follow" property), and the part of that share it follows of the elbow's swing forward or back.
# Set automatically per rig after skinning (0.25 for organic continuous-skin shoulders, 0.0 for
# coarse/armored/mech/no-arm rigs) and smoothly yields to 0.0 when the animator poses c_clavicle
# manually (>= 15 deg), preventing double-lift. Exposed as "Follow Arm" on c_clavicle.{L,R}.
FOLLOW = 0.25
FOLLOW_FORWARD = 0.20


# --- widgets -----------------------------------------------------------------------------------


def _circle(n=24, y=0.0, r=1.0):
    return [(r * math.cos(2 * math.pi * i / n), y, r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def _loop(n):
    return [(i, (i + 1) % n) for i in range(n)]


def _shapes():
    """Unit widget shapes in bone space: Y runs along the bone."""
    s = {}
    s["ring"] = (_circle(24, 0.5), _loop(24))
    v = [(-1, 0.5, -1), (1, 0.5, -1), (1, 0.5, 1), (-1, 0.5, 1)]
    s["square"] = (v, _loop(4))
    floor = [(math.cos(2 * math.pi * i / 32), math.sin(2 * math.pi * i / 32), 0) for i in range(32)]
    arrow = [(0.0, 1.25, 0), (0.12, 1.05, 0), (-0.12, 1.05, 0)]
    s["root"] = (floor + arrow, _loop(32) + [(32, 33), (33, 34), (34, 32)])
    box = [(x, y, z) for x in (-1, 1) for y in (0, 1) for z in (-1, 1)]
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    s["box"] = (box, edges)
    sole = [(-1, -0.35, -1), (1, -0.35, -1), (1, 1.1, -1), (-1, 1.1, -1)]
    s["sole"] = (sole, _loop(4))
    a = _circle(16, 0, 1)
    b = [(x, z, y) for x, y, z in a]
    c = [(y, x, z) for x, y, z in a]
    s["ball"] = (a + b + c, _loop(16) + [(i + 16, j + 16) for i, j in _loop(16)] + [(i + 32, j + 32) for i, j in _loop(16)])
    # Sleek collarbone arc along the clavicle (Y) sitting just above the shoulder line, avoiding
    # the diagonal chest slash that a perpendicular ring projects from Front view.
    clav = [
        (0.0, 0.15, 0.22), (0.0, 0.50, 0.36), (0.0, 0.88, 0.26),
        (0.0, 0.94, 0.08), (0.0, 0.50, 0.14), (0.0, 0.12, 0.06),
    ]
    s["clavicle"] = (clav, _loop(len(clav)))
    return s


def widgets(scene):
    """The shared widget objects, kept in a collection excluded from the view layer."""
    coll = bpy.data.collections.get(WIDGETS)
    if coll is None:
        coll = bpy.data.collections.new(WIDGETS)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    out = {}
    for name, (verts, edges) in _shapes().items():
        oname = f"WGT-rf_{name}"
        ob = bpy.data.objects.get(oname)
        if ob is None:
            me = bpy.data.meshes.new(oname)
            me.from_pydata(verts, edges, [])
            ob = bpy.data.objects.new(oname, me)
        if ob.name not in coll.objects:
            coll.objects.link(ob)
        out[name] = ob
    for lc in scene.view_layers[0].layer_collection.children:
        if lc.collection == coll:
            lc.exclude = True
    coll.hide_render = True
    return out


# --- sizes from the skin -------------------------------------------------------------------------


def bone_radii(rig, verts):
    """For each deform bone, how far the skin around it reaches (90th percentile)."""
    bones = [b for b in rig.data.bones if b.use_deform and b.get(ROLE) != "root"]
    if verts is None or len(verts) == 0 or not bones:
        return {}
    mw = np.array(rig.matrix_world)
    heads = np.array([mw[:3, :3] @ np.array(b.head_local) + mw[:3, 3] for b in bones])
    tails = np.array([mw[:3, :3] @ np.array(b.tail_local) + mw[:3, 3] for b in bones])
    V = verts[:: max(1, len(verts) // 60000)]
    best = np.full(len(V), np.inf)
    owner = np.zeros(len(V), int)
    for i, (h, t) in enumerate(zip(heads, tails)):
        d = t - h
        ll = max(d @ d, 1e-12)
        f = np.clip(((V - h) @ d) / ll, 0, 1)
        dist = np.linalg.norm(V - (h + f[:, None] * d), axis=1)
        m = dist < best
        best[m] = dist[m]
        owner[m] = i
    out = {}
    for i, b in enumerate(bones):
        r = best[owner == i]
        out[b.name] = float(np.percentile(r, 90)) if len(r) > 3 else 0.5 * b.length
    return out


# --- building ----------------------------------------------------------------------------------


def _side(name):
    return name.rsplit(".", 1)[1] if "." in name and name.rsplit(".", 1)[1] in SIDES else None


def _signed_angle(u, v, normal):
    a = u.angle(v)
    if u.cross(v).angle(normal) < 1:
        a = -a
    return a


def _pole_angle(base, ik, pole):
    """IK pole angle that keeps the chain exactly in its rest pose."""
    pole_normal = (ik.tail_local - base.head_local).cross(pole - base.head_local)
    axis = pole_normal.cross(base.tail_local - base.head_local)
    x_axis = base.matrix_local.to_3x3().col[0]  # Bone.x_axis is not in armature space
    return _signed_angle(x_axis, axis, base.tail_local - base.head_local)


BEND_MAX = math.radians(160)  # the most a knee or elbow folds under IK
PREBEND = math.radians(2)  # where the IK solver starts folding a knee or elbow from
# Bent backwards at rest past this when the rig is first built, a limb bends that way on purpose (a
# digitigrade or mech leg, 30 to 60 degrees). Decided once and kept on the rig ("Knees bend back",
# "Elbows bend back" in the panel), so a knee a user later repins a little backwards by accident
# stays a knee; the user flips it there, and Apply Joints rebuilds.
TRUST_BEND = math.radians(30)
BENDS_BACK = {"leg": "rf_knees_back", "arm": "rf_elbows_back"}

def _distance(d, rig, name, a, b):
    """A driver variable: the distance between bones `a` and `b` (their heads, world space)."""
    v = d.variables.new()
    v.name, v.type = name, "LOC_DIFF"
    for t, bone in zip(v.targets, (a, b)):
        t.id, t.bone_target = rig, bone


def _rest_fold(upper, lower, pole):
    """(way, x_straight, fold) of a knee or elbow at rest: the sign of a turn about the lower bone's
    X that folds it the body's way (the joint toward the pole), the turn that straightens it, and
    how far it is folded the body's way (below 0: backwards)."""
    R = lower.matrix_local.to_3x3()
    out = pole - lower.head_local
    way = -1.0 if R.col[2].dot(out) > 0 else 1.0  # a turn about +X carries the tail toward +Z
    u = R.inverted() @ (upper.tail_local - upper.head_local).normalized()
    x_straight = math.atan2(u.z, u.y)
    return way, x_straight, -way * x_straight


def _bends_back(rig, limb, side, upper, lower, pole):
    """Whether this side's knee or elbow bends backwards, kept per side in rig["rf_bend_back"] (an
    asymmetric character may have one of each). A side with no decision yet (a first build, or Re-rig
    Character, which clears them: pipeline.forget_bends) follows its own rest bend; afterwards it keeps
    its decision, unless the user changed the panel's toggle for its kind (BENDS_BACK), which then
    sets both sides."""
    sides = dict(rig.get("rf_bend_back", {}))
    key = BENDS_BACK[limb]
    if key in rig and bool(rig[key]) != bool(rig.get(key + "_built", rig[key])):
        back = bool(rig[key])  # the user flipped the toggle since the last build
    elif f"{limb}.{side}" in sides:
        back = bool(sides[f"{limb}.{side}"])
    else:
        back = bool(_rest_fold(upper, lower, pole)[2] < -TRUST_BEND)
    sides[f"{limb}.{side}"] = back
    rig["rf_bend_back"] = sides
    return back


def _settle_bend_toggles(rig):
    """After a build: each kind's toggle shows on when both sides bend back, and remembers what the
    controls were built with, so the panel can tell an unapplied change (and an asymmetric rig)."""
    sides = dict(rig.get("rf_bend_back", {}))
    for limb, key in BENDS_BACK.items():
        mine = [bool(v) for k, v in sides.items() if k.startswith(limb + ".")]
        if not mine:
            continue
        rig[key] = all(mine)
        rig[key + "_built"] = all(mine)
        what = "knees" if limb == "leg" else "elbows"
        rig.id_properties_ui(key).update(description=(
            f"The IK folds both {what} backwards (a digitigrade or mech limb), not the way a body bends. "
            "Takes effect when you press Apply Joints"))


def _hinge(rig, lower_pb, upper, lower, pole, root, target, ruler, back=False):
    """Let the IK fold the knee or elbow only about its own X axis and only the way a body bends
    (the joint toward the pole: knees forward, elbows back), whatever the rest pose: a leg left
    straight, or bent a little backwards, otherwise folded either way. `root` sits where the limb
    starts, `target` is what its IK reaches for, `ruler` lies the limb's rest reach from `root`."""
    R = lower.matrix_local.to_3x3()
    out = pole - lower.head_local  # from the joint toward the pole
    way, x_straight, fold = _rest_fold(upper, lower, pole)
    if back:  # this rig's limbs bend backwards (BENDS_BACK): that is their way
        way, fold = -way, -fold
    plane = (lower.tail_local - lower.head_local).cross(out)
    if plane.length < 1e-9 or abs(R.col[0].dot(plane.normalized())) < 0.7:
        # Its own X axis is not across the bend (an arm built pointing forward, along the axis its
        # roll aims at, gets an arbitrary one): a hinge about it would fold the wrong way, so the IK
        # stays as free as before, with no hinge and no starting fold.
        lower_pb.lock_ik_x = lower_pb.lock_ik_y = lower_pb.lock_ik_z = False
        lower_pb.use_ik_limit_x = lower_pb.use_ik_limit_y = lower_pb.use_ik_limit_z = False
        lower_pb.driver_remove("rotation_euler", 0)
        lower_pb.rotation_euler = (0.0, 0.0, 0.0)
        return
    # Every setting is set, not only the ones turned on: a rebuilt bone keeps the old pose channel
    # of its name. Left free to turn sideways, a knee bent a little backwards settled there.
    lower_pb.lock_ik_x, lower_pb.lock_ik_y, lower_pb.lock_ik_z = False, True, True
    lower_pb.use_ik_limit_x, lower_pb.use_ik_limit_y, lower_pb.use_ik_limit_z = True, False, False
    lower_pb.ik_min_x, lower_pb.ik_max_x = sorted((x_straight + way * min(0.0, fold), x_straight + way * BEND_MAX))
    # The solver starts from the bone's own pose: from dead straight it has no way to turn, and the
    # limb stays straight short of its target; from a knee bent a little backwards, it folds further
    # backwards into its limit and stalls. So as the target comes in from the limb's rest reach it
    # starts from a slight fold the body's way past straight (none at rest, so the rest pose stays
    # exact), held by a driver so Clear Pose cannot undo it.
    start = (x_straight if fold < 0 else 0.0) + way * PREBEND
    lower_pb.rotation_mode = "XYZ"
    lower_pb.driver_remove("rotation_euler", 0)
    fc = lower_pb.driver_add("rotation_euler", 0)
    d = fc.driver
    d.type = "SCRIPTED"
    _distance(d, rig, "d", root, target)
    _distance(d, rig, "r", root, ruler)  # the rest reach at the rig's present size
    d.expression = f"{start:.5f} * clamp((1 - d / r) * 50, 0, 1)"  # full once 2% in


def _auto_stretch(rig, pb, bones, chain, root, target, ctl, ruler):
    """Lengthen the IK leg, both bones alike, only when its target lies past the leg's full length
    (rolled onto the toe tip with the hips held, a nearly straight leg fell 3.6 mm short and the
    planted toe slid). The `stretch` slider on the foot control turns it off. Blender's own IK
    stretch lengthened the leg 4% in a plain squat, well within reach. The upper bone stretches
    evenly and the lower one inherits it, with the body's even scale. The reach is a ratio against
    `ruler` (see build), so the rig may be any size."""
    upper, lower = chain
    full = bones[upper].length + bones[lower].length
    if pb[lower].lock_ik_y and pb[lower].lock_ik_z:
        # A knee pinned sideways can straighten only in its hinge plane.
        thigh = bones[upper].tail_local - bones[upper].head_local
        u = bones[lower].matrix_local.to_3x3().transposed() @ thigh
        full = math.hypot(u.x, math.hypot(u.y, u.z) + bones[lower].length)
    reach = (bones[lower].tail_local - bones[upper].head_local).length
    # The user's own setting survives Apply Joints and Re-rig (a rebuilt bone keeps its pose channel).
    _prop(pb[ctl], "stretch", float(pb[ctl].get("stretch", 1.0)),
          "1: the leg lengthens to reach a foot pulled past its full length, so the foot stays put. "
          "0: it never lengthens, and the foot leaves the leg's end", 0.0, 1.0)
    pb[lower].bone.inherit_scale = "FULL"
    for axis in range(3):  # a rebuilt bone keeps the drivers of its name
        pb[lower].driver_remove("scale", axis)
        pb[upper].driver_remove("scale", axis)
    # Evenly on every axis, not along the bone alone: the foot keeps its own size against a stretched
    # shin, and against one stretched along itself only that needs a shear, which engine files (bone
    # location, rotation, scale) cannot hold: the toes came back 4 mm off. Evenly, the leg thickens
    # as much as it lengthens, a few per cent and only while it stretches.
    for axis in range(3):
        d = pb[upper].driver_add("scale", axis).driver
        d.type = "SCRIPTED"
        _distance(d, rig, "d", root, target)
        _distance(d, rig, "r", root, ruler)
        v = d.variables.new()
        v.name = "stretch"
        v.targets[0].id = rig
        v.targets[0].data_path = f'pose.bones["{ctl}"]["stretch"]'
        d.expression = f"1 + stretch * max(d / r * {reach / full:.6f} - 1, 0)"


def ours(bone):
    """Bones Rigifier builds (deform roles and generated controls), as opposed to the user's."""
    return ROLE in bone or GEN in bone or (not bone.use_deform and bone.name.startswith(("c_", "mch_")))


CON = "rf "  # what our constraints' names start with; any other is the user's, kept on rebuild


def _con(pbone, kind):
    """A constraint of ours, named so a rebuild tells it from one the user added (it is named before
    any driver reaches it: drivers find a constraint by its name)."""
    c = pbone.constraints.new(kind)
    c.name = CON + kind.lower()
    return c


def _our_con(rig, c):
    # Rigs built before constraints were named (no rf_named_cons): all of a generated bone's are ours.
    return c.name.startswith(CON) or not rig.get("rf_named_cons")


def strip_constraints(rig):
    """Drop our constraints before bones are deleted, so none points at a missing bone. The user's
    keep theirs, on their own bones and on our controls alike (a constraint added to c_foot_ik):
    a rebuilt bone keeps its name and its pose channel, so their targets resolve again."""
    if rig.pose is None:  # a brand-new rig has no pose yet
        return
    for p in rig.pose.bones:
        if ours(rig.data.bones[p.name]):
            for c in list(p.constraints):
                if _our_con(rig, c):
                    p.constraints.remove(c)


def _generated(b):
    """Controls Rigifier made (tagged, or named like it for rigs from before the tag)."""
    return GEN in b or (not b.use_deform and b.name.startswith(("c_", "mch_")))


def clear_controls(rig):
    """Delete the generated controls; return {user bone: parent name} so they can be re-attached."""
    eb = rig.data.edit_bones
    keep = {b.name: b.parent.name for b in eb if not _generated(b) and ROLE not in b and b.parent}
    for b in list(eb):
        if _generated(b):
            eb.remove(b)
    return keep


def build(context, rig, verts=None):
    """Make the controls for `rig`'s deform bones. Leaves the rig in object mode."""
    scene = context.scene
    shapes = widgets(scene)
    arm = rig.data
    height = float(rig.get("rf_height", 1.8))
    context.view_layer.objects.active = rig
    radii = bone_radii(rig, verts)

    mirror = arm.use_mirror_x
    arm.use_mirror_x = False  # with X-mirror on, every bone we place would also move its twin
    strip_constraints(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    user_parents = clear_controls(rig)
    eb = arm.edit_bones
    roles = {b[ROLE]: b for b in eb if ROLE in b}
    made = {}

    def new(name, src, parent=None, connect=False, length=1.0):
        b = eb.new(name)
        b.head = src.head.copy()
        b.tail = src.head + (src.tail - src.head) * length
        b.roll = src.roll
        b.use_deform = False
        b[GEN] = 1
        if parent is not None:
            b.parent = made.get(parent) or eb[parent]
            b.use_connect = connect
        made[name] = b
        return b

    def flat(name, head, forward, parent=None):
        b = eb.new(name)
        b.head = head
        b.tail = head + forward
        b.align_roll(Vector((0, 0, 1)))
        b.use_deform = False
        b[GEN] = 1
        if parent:
            b.parent = made[parent]
        made[name] = b
        return b

    if "root" in roles:
        new("c_root", roles["root"], length=1.0)
        root_len = (roles["root"].tail - roles["root"].head).length
        made["c_root"].tail = made["c_root"].head + Vector((0, root_len * 3.0, 0))
    if "body" in roles:
        new("c_body", roles["body"], "c_root" if "c_root" in made else None)
    has_torso = all(r in roles for r in ("pelvis", "spine_01", "spine_02", "spine_03", "neck", "head"))
    if has_torso:
        new("c_hips", roles["pelvis"], "c_root")
        new("c_pelvis", roles["pelvis"], "c_hips")
        new("c_spine_01", roles["spine_01"], "c_hips")
        new("c_spine_02", roles["spine_02"], "c_spine_01", True)
        new("c_spine_03", roles["spine_03"], "c_spine_02", True)
        new("c_neck", roles["neck"], "c_spine_03", True)
        # Space parents carry no parent of their own: an Armature constraint picks what they follow.
        new("mch_head_space", roles["head"])
        new("c_head", roles["head"], "mch_head_space")
        if "jaw" in roles:
            new("c_jaw", roles["jaw"], "c_head")

    floor = float(rig.get("rf_floor", 0.0))
    for s in SIDES:
        has_arm = all(f"{r}.{s}" in roles for r in ("clavicle", "upperarm", "forearm", "hand"))
        has_leg = all(f"{r}.{s}" in roles for r in ("thigh", "shin", "foot", "toe"))
        if has_arm:
            cl, ua = roles[f"clavicle.{s}"], roles[f"upperarm.{s}"]
            new(f"c_clavicle.{s}", cl, "c_spine_03")
            # The automatic shoulder (see _auto_shoulder): the clavicle the arm hangs from, turned from
            # the animator's toward a target that moves with where the elbow would be.
            new(f"mch_clavicle_auto.{s}", cl, f"c_clavicle.{s}")
            step = Vector((0, 0.03 * height, 0))
            flat(f"mch_shoulder_target.{s}", cl.tail.copy(), step, f"c_clavicle.{s}")
            level = Vector((ua.tail.x, ua.tail.y, max(ua.tail.z, ua.head.z)))
            flat(f"mch_elbow_ref.{s}", level, step, f"c_clavicle.{s}")
            new(f"mch_arm_fk_space.{s}", ua)
            new(f"mch_arm_fk_shift.{s}", ua, f"mch_arm_fk_space.{s}")
            new(f"mch_upperarm_fkref.{s}", ua, f"mch_arm_fk_space.{s}")
            new(f"mch_upperarm_ikref.{s}", ua, f"c_clavicle.{s}")
            new(f"mch_forearm_ikref.{s}", roles[f"forearm.{s}"], f"mch_upperarm_ikref.{s}", True)
            for kind in ("fk", "ik"):
                pre = "c" if kind == "fk" else "mch"
                arm_parent = f"mch_arm_fk_shift.{s}" if kind == "fk" else f"mch_clavicle_auto.{s}"
                new(f"{pre}_upperarm_{kind}.{s}", roles[f"upperarm.{s}"], arm_parent)
                new(f"{pre}_forearm_{kind}.{s}", roles[f"forearm.{s}"], f"{pre}_upperarm_{kind}.{s}", True)
            new(f"mch_arm_root.{s}", roles[f"upperarm.{s}"], f"c_clavicle.{s}", length=0.2)
            u, lo = roles[f"upperarm.{s}"], roles[f"forearm.{s}"]
            b = eb.new(f"mch_arm_ruler.{s}")
            b.head = u.head + Vector((0, 0, (lo.tail - u.head).length))
            b.tail = b.head + Vector((0, 0, 0.02 * height))
            b.use_deform = False
            b[GEN] = 1
            b.parent = made[f"c_clavicle.{s}"]
            made[b.name] = b
            new(f"c_hand_fk.{s}", roles[f"hand.{s}"], f"c_forearm_fk.{s}", True)
            new(f"mch_hand_space.{s}", roles[f"hand.{s}"])
            new(f"c_hand_ik.{s}", roles[f"hand.{s}"], f"mch_hand_space.{s}")

        if has_leg:
            for kind in ("fk", "ik"):
                pre = "c" if kind == "fk" else "mch"
                new(f"{pre}_thigh_{kind}.{s}", roles[f"thigh.{s}"], "c_pelvis")
                new(f"{pre}_shin_{kind}.{s}", roles[f"shin.{s}"], f"{pre}_thigh_{kind}.{s}", True)
            new(f"mch_leg_root.{s}", roles[f"thigh.{s}"], "c_pelvis", length=0.2)
            u, lo = roles[f"thigh.{s}"], roles[f"shin.{s}"]
            b = eb.new(f"mch_leg_ruler.{s}")
            b.head = u.head + Vector((0, 0, (lo.tail - u.head).length))
            b.tail = b.head + Vector((0, 0, 0.02 * height))
            b.use_deform = False
            b[GEN] = 1
            b.parent = made["c_pelvis"]
            made[b.name] = b
            new(f"c_foot_fk.{s}", roles[f"foot.{s}"], f"c_shin_fk.{s}", True)

            # Foot: control at the ankle, then pivots it rolls and tilts on: outer and inner edge,
            # heel, toe tip, ball. The leg's IK target hangs at the end, so the ankle follows the roll.
            foot = roles[f"foot.{s}"]
            toe = roles[f"toe.{s}"]
            fwd = Vector((toe.tail.x - foot.head.x, toe.tail.y - foot.head.y, 0.0))
            if fwd.length < 1e-6:
                fwd = Vector((0, -0.1 * height, 0))
            step = fwd.normalized() * 0.03 * height
            side = Vector((1 if s == "L" else -1, 0, 0))
            half = max(radii.get(f"foot.{s}", 0.03 * height) * 0.8, 0.02 * height)
            heel = Vector(foot.get("rf_heel", (foot.head.x, foot.head.y + 0.25 * fwd.length, floor)))
            heel.z = floor
            ball_floor = Vector((toe.head.x, toe.head.y, floor))
            flat(f"mch_foot_space.{s}", foot.head.copy(), fwd)
            flat(f"c_foot_ik.{s}", foot.head.copy(), fwd, f"mch_foot_space.{s}")
            flat(f"mch_bank_out.{s}", ball_floor + side * half, step, f"c_foot_ik.{s}")
            flat(f"mch_bank_in.{s}", ball_floor - side * half, step, f"mch_bank_out.{s}")
            flat(f"mch_heel.{s}", heel, step, f"mch_bank_in.{s}")
            flat(f"mch_toe_tip.{s}", toe.tail.copy(), step, f"mch_heel.{s}")
            flat(f"mch_ball.{s}", toe.head.copy(), step, f"mch_toe_tip.{s}")
            new(f"mch_foot_ik.{s}", foot, f"mch_ball.{s}")
            flat(f"mch_toe_roll.{s}", toe.head.copy(), step).parent = foot
            new(f"c_toe.{s}", toe, f"mch_toe_roll.{s}")

        # Poles: behind the elbow, in front of the knee, at the bend's own distance.
        pole_specs = []
        if has_arm:
            pole_specs.append(("arm", "upperarm", "forearm", 1))
        if has_leg:
            pole_specs.append(("knee", "thigh", "shin", -1))
        for kind, upper, lower, sign in pole_specs:
            u, lo = roles[f"{upper}.{s}"], roles[f"{lower}.{s}"]
            mid = lo.head
            axis = (lo.tail - u.head).normalized()
            out = Vector((0, sign, 0))
            out = out - axis * out.dot(axis)
            if out.length < 1e-3:  # a limb built along Y (arms reaching forward): the bend side is down
                out = Vector((0, 0, -1)) - axis * axis.z
            out = out.normalized()
            p = mid + out * (u.length + lo.length) * 0.6
            b = eb.new(f"c_{kind}_pole.{s}")
            b.head = p
            b.tail = p + Vector((0, 0, 0.05 * height))
            b.use_deform = False
            b[GEN] = 1
            b.parent = made["c_root"]
            made[b.name] = b

        sw = roles.get(f"upperarm_swing.{s}")
        if sw is not None and f"clavicle.{s}" in roles:
            pole = swing_pole(s, sw.head, roles["head"].head if "head" in roles else None)
            ln = max(sw.length, 1e-3 * height)
            aim = flat(f"mch_swing_aim.{s}", sw.head.copy(), pole * ln)
            aim.parent = roles[f"clavicle.{s}"]
            mid = swing_mid(pole, sw.tail - sw.head)
            flat(f"mch_swing_tip.{s}", sw.head + mid * ln, mid * 0.25 * ln, f"mch_swing_aim.{s}")
        if f"eye.{s}" in roles and "c_head" in made:
            new(f"c_eye.{s}", roles[f"eye.{s}"], "c_head")
        for lid in ("eyelid_upper", "eyelid_lower"):
            role = f"{lid}.{s}"
            if role in roles and "c_head" in made:
                new(f"mch_{lid}.{s}", roles[role], "c_head")
                new(f"c_{lid}.{s}", roles[role], f"mch_{lid}.{s}")
        has_fingers = any(f"{f}_01.{s}" in roles for f in FINGER_BONES) and f"hand.{s}" in eb
        if has_fingers:
            h = roles[f"hand.{s}"]
            b = eb.new(f"c_hand_pose.{s}")
            off = max(radii.get(f"hand.{s}", 0.03 * height) * 0.9, 0.35 * h.length)
            b.head = h.head + (h.tail - h.head) * 0.65 + h.z_axis * off
            b.tail = b.head + h.y_axis * (0.35 * h.length)
            b.align_roll(h.z_axis)
            b.use_deform = False
            b[GEN] = 1
            b.parent = h
            made[b.name] = b
        for f in FINGER_BONES:
            for i in (1, 2, 3):
                role = f"{f}_0{i}.{s}"
                if role in roles and (i > 1 or f"hand.{s}" in eb):
                    macro_parent = f"hand.{s}" if i == 1 else f"c_{f}_0{i - 1}.{s}"
                    if macro_parent in made or macro_parent in eb:
                        mch = f"mch_{f}_0{i}_macro.{s}"
                        new(mch, roles[role], macro_parent, False)
                        new(f"c_{f}_0{i}.{s}", roles[role], mch, False)

    mod_ctx = modules.BuildContext(
        rig=rig, scene=scene, height=height, radii=radii, shapes=shapes,
        eb=eb, made=made, new=new, flat=flat,
    )
    parts.build_controls(mod_ctx, parts.load(rig))
    # Bones the user added stay, hooked back onto the rebuilt bone of the same name.
    for name, parent in user_parents.items():
        if name in eb and parent in eb:
            eb[name].parent = eb[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.use_mirror_x = mirror
    _setup_pose(rig, scene, shapes, radii, height)
    rig["rf_named_cons"] = 1  # from now on a rebuild removes only constraints named CON...
    _settle_bend_toggles(rig)
    return rig


def _setup_pose(rig, scene, shapes, radii, height):
    arm = rig.data
    pb = rig.pose.bones
    bones = arm.bones
    if rig.animation_data:  # drivers of our constraints from an earlier build
        for fc in list(rig.animation_data.drivers):
            name = re.search(r'\.constraints\["(.*?)"\]', fc.data_path)
            ours_con = name and (name.group(1).startswith(CON) or not rig.get("rf_named_cons"))
            if ours_con or fc.data_path.startswith(('pose.bones["mch_',
                                                    'pose.bones["upperarm_twist')):
                rig.animation_data.drivers.remove(fc)

    for name, visible in COLLECTIONS.items():
        coll = arm.collections.get(name) or arm.collections.new(name)
        coll.is_visible = visible
    for b in bones:
        for c in list(b.collections):
            c.unassign(b)

    def put(name, coll):
        arm.collections[coll].assign(bones[name])

    def look(name, shape, size, length=None):
        p = pb[name]
        p.custom_shape = shapes[shape]
        p.use_custom_shape_bone_size = False
        ln = length if length is not None else bones[name].length
        p.custom_shape_scale_xyz = (size, ln, size)
        p.color.palette = COLOR[_side(name)]
        if hasattr(p, "custom_shape_wire_width"):
            p.custom_shape_wire_width = 2.0

    def rad(role, k=1.35, floor=0.015):
        return max(radii.get(role, 0.05 * height) * k, floor * height)

    def copy(owner, target, kind="COPY_TRANSFORMS", influence=1.0):
        c = _con(pb[owner], kind)
        c.target = rig
        c.subtarget = target
        c.influence = influence
        if kind == "COPY_ROTATION":
            c.mix_mode = "REPLACE"
        return c

    def switch(con, prop_bone):
        fc = con.driver_add("influence")
        drv = fc.driver
        drv.type = "AVERAGE"
        var = drv.variables.new()
        var.name = "ik"
        var.type = "SINGLE_PROP"
        var.targets[0].id_type = "OBJECT"
        var.targets[0].id = rig
        var.targets[0].data_path = f'pose.bones["{prop_bone}"]["ik"]'

    # A rebuilt bone keeps the pose data of the old bone with its name, constraints included:
    # start every bone clean.
    for p in pb:
        if not ours(bones[p.name]):
            continue  # the user's bones keep their constraints and pose
        for c in list(p.constraints):
            if _our_con(rig, c):
                p.constraints.remove(c)
        p.matrix_basis.identity()
    # Deform bones copy their controls.
    for b in bones:
        if b.use_deform:
            put(b.name, "Deform")
    if "root" in pb and "c_root" in pb:
        copy("root", "c_root")
        look("c_root", "root", 0.32 * height, 0.32 * height)
        put("c_root", "Torso")
    if "body" in pb and "c_body" in pb:
        copy("body", "c_body")
        look("c_body", "square", rad("body", 1.4))
        put("c_body", "Torso")
    if "pelvis" in pb and "c_pelvis" in pb:
        copy("pelvis", "c_pelvis")
        for r in ("spine_01", "spine_02", "spine_03", "neck", "head"):
            if r in pb and f"c_{r}" in pb:
                copy(r, f"c_{r}")
        look("c_hips", "square", rad("pelvis", 1.6))
        look("c_pelvis", "ring", rad("pelvis", 1.3))
        for r in ("spine_01", "spine_02", "spine_03"):
            look(f"c_{r}", "ring", rad(r, 1.3))
        look("c_neck", "ring", rad("neck", 1.4))
        look("c_head", "ring", rad("head", 1.25))
        for n in ("c_hips", "c_pelvis", "c_spine_01", "c_spine_02", "c_spine_03", "c_neck", "c_head"):
            put(n, "Torso")
        if "jaw" in pb and "c_jaw" in pb:
            copy("jaw", "c_jaw")
            look("c_jaw", "ring", 0.28 * bones["head"].length)
            put("c_jaw", "Torso")
        if "c_head" in pb and any(f"c_eyelid_upper.{s}" in pb or f"c_eyelid_lower.{s}" in pb for s in SIDES):
            _prop(pb["c_head"], "blink", 0.0, "Close both eyelids", 0.0, 1.0)
            _prop(pb["c_head"], "blink_L", 0.0, "Close the left eyelid (wink)", 0.0, 1.0)
            _prop(pb["c_head"], "blink_R", 0.0, "Close the right eyelid (wink)", 0.0, 1.0)

    for s in SIDES:
        has_arm = f"c_hand_ik.{s}" in pb
        has_leg = f"c_foot_ik.{s}" in pb
        if f"clavicle.{s}" in pb and f"mch_clavicle_auto.{s}" in pb:
            copy(f"clavicle.{s}", f"mch_clavicle_auto.{s}")
            look(f"c_clavicle.{s}", "clavicle", bones[f"clavicle.{s}"].length)
            put(f"c_clavicle.{s}", "Torso")

        hand_ik, foot_ik = f"c_hand_ik.{s}", f"c_foot_ik.{s}"
        if has_arm:
            pb[hand_ik]["ik"] = 1.0
            pb[hand_ik].id_properties_ui("ik").update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0,
                                                      description="Blend from FK (0) to IK (1)")
        if has_leg:
            pb[foot_ik]["ik"] = 1.0
            pb[foot_ik].id_properties_ui("ik").update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0,
                                                      description="Blend from FK (0) to IK (1)")
        limb_specs = []
        if has_arm:
            limb_specs.append(("arm", "upperarm", "forearm", "hand", hand_ik))
        if has_leg:
            limb_specs.append(("leg", "thigh", "shin", "foot", foot_ik))
        for limb, upper, lower, end, ctl in limb_specs:
            for seg in (upper, lower):
                copy(f"{seg}.{s}", f"c_{seg}_fk.{s}")
                switch(copy(f"{seg}.{s}", f"mch_{seg}_ik.{s}"), ctl)
                put(f"mch_{seg}_ik.{s}", "Mechanism")
            ik = _con(pb[f"mch_{lower}_ik.{s}"], "IK")
            ik.target = rig
            ik.subtarget = ctl if limb == "arm" else f"mch_foot_ik.{s}"  # the rolled ankle
            ik.pole_target = rig
            pole = f"c_{'arm' if limb == 'arm' else 'knee'}_pole.{s}"
            ik.pole_subtarget = pole
            ik.pole_angle = _pole_angle(bones[f"mch_{upper}_ik.{s}"], bones[f"mch_{lower}_ik.{s}"],
                                        bones[pole].head_local)
            ik.chain_count = 2
            ruler = f"mch_{limb}_ruler.{s}"
            back = _bends_back(rig, limb, s, bones[f"mch_{upper}_ik.{s}"], bones[f"mch_{lower}_ik.{s}"],
                               bones[pole].head_local)
            _hinge(rig, pb[f"mch_{lower}_ik.{s}"], bones[f"mch_{upper}_ik.{s}"], bones[f"mch_{lower}_ik.{s}"],
                   bones[pole].head_local, f"mch_{limb}_root.{s}", ik.subtarget, ruler, back)
            put(f"mch_{limb}_root.{s}", "Mechanism")
            put(ruler, "Mechanism")
            if limb == "leg":
                _auto_stretch(rig, pb, bones, (f"mch_{upper}_ik.{s}", f"mch_{lower}_ik.{s}"),
                              f"mch_{limb}_root.{s}", ik.subtarget, foot_ik, ruler)
            end_src = f"c_hand_ik.{s}" if limb == "arm" else f"mch_foot_ik.{s}"
            copy(f"{end}.{s}", f"c_{end}_fk.{s}", "COPY_ROTATION")
            switch(copy(f"{end}.{s}", end_src, "COPY_ROTATION"), ctl)
            if limb == "leg":
                copy(f"{end}.{s}", f"c_{end}_fk.{s}", "COPY_SCALE")
                switch(copy(f"{end}.{s}", end_src, "COPY_SCALE"), ctl)
            fk_coll = "Arm FK" if limb == "arm" else "Leg FK"
            ik_coll = "Arm IK" if limb == "arm" else "Leg IK"
            for seg in (upper, lower, end):
                look(f"c_{seg}_fk.{s}", "ring", rad(f"{seg}.{s}", 1.3))
                put(f"c_{seg}_fk.{s}", fk_coll)
            look(pole, "ball", 0.025 * height, 0.025 * height)
            put(pole, ik_coll)
        if has_arm:
            look(hand_ik, "box", rad(f"hand.{s}", 0.68))
            put(hand_ik, "Arm IK")
        if has_leg:
            foot_w = rad(f"foot.{s}", 1.0, 0.03)
            ankle_h = max(bones[foot_ik].head_local.z - rig.get("rf_floor", 0.0), 0.01 * height)
            look(foot_ik, "sole", foot_w, bones[foot_ik].length)
            pb[foot_ik].custom_shape_scale_xyz = (foot_w, bones[foot_ik].length, ankle_h)
            put(foot_ik, "Leg IK")
            put(f"mch_foot_ik.{s}", "Mechanism")
            copy(f"toe.{s}", f"c_toe.{s}")
            look(f"c_toe.{s}", "ring", rad(f"toe.{s}", 0.9))
            put(f"c_toe.{s}", "Leg IK")
            arm.collections["Leg FK"].assign(bones[f"c_toe.{s}"])

        twist = f"forearm_twist.{s}"
        if twist in pb:  # take the hand's turn about the forearm, nothing else
            c = copy(twist, f"hand.{s}", "COPY_ROTATION")
            c.owner_space = c.target_space = "LOCAL"
            d = _con(pb[twist], "DAMPED_TRACK")
            d.target, d.subtarget, d.track_axis = rig, f"hand.{s}", "TRACK_Y"
        utwist = f"upperarm_twist.{s}"
        if utwist in pb:  # turn back the upper arm's roll (relative to the clavicle), nothing else
            pb[utwist].rotation_mode = "YXZ"
            drv = pb[utwist].driver_add("rotation_euler", 1).driver
            drv.type = "SCRIPTED"
            v = drv.variables.new()
            v.name, v.type = "roll", "TRANSFORMS"
            t = v.targets[0]
            t.id, t.bone_target = rig, f"upperarm.{s}"
            # Local space: the bone's turn from rest relative to its parent, constraints included.
            t.transform_type, t.rotation_mode, t.transform_space = "ROT_Y", "SWING_TWIST_Y", "LOCAL_SPACE"
            drv.expression = "-roll"
        swing, aim, tip = f"upperarm_swing.{s}", f"mch_swing_aim.{s}", f"mch_swing_tip.{s}"
        if swing in pb and aim in pb:
            # Half of the upper arm's swing, never its twist. The aim turns half of the way from
            # its pole toward the upper arm's tail, carrying the tip, which lies along the helper
            # at rest; the helper points at the tip. Only an arm pointing into the neck and head
            # (opposite the aim) is ambiguous, so the helper turns smoothly wherever an arm goes
            # (a Damped Track straight from the hanging arm flipped just past straight up).
            d = _con(pb[aim], "DAMPED_TRACK")
            d.target, d.subtarget, d.track_axis, d.head_tail = rig, f"upperarm.{s}", "TRACK_Y", 1.0
            d.influence = SWING
            d = _con(pb[swing], "DAMPED_TRACK")
            d.target, d.subtarget, d.track_axis = rig, tip, "TRACK_Y"
            put(aim, "Mechanism")
            put(tip, "Mechanism")
        if f"c_eye.{s}" in pb:
            copy(f"eye.{s}", f"c_eye.{s}")
            look(f"c_eye.{s}", "ring", bones[f"eye.{s}"].length * 1.1)
            put(f"c_eye.{s}", "Torso")
        for lid, coef in (("eyelid_upper", -0.82), ("eyelid_lower", 0.28)):
            role, mch, ctl = f"{lid}.{s}", f"mch_{lid}.{s}", f"c_{lid}.{s}"
            if role in pb and mch in pb and ctl in pb:
                copy(role, ctl)
                look(ctl, "ring", max(bones[role].length * 0.45, 0.004 * height))
                put(ctl, "Torso")
                put(mch, "Mechanism")
                if "c_head" in pb:
                    pb[mch].rotation_mode = "XYZ"
                    _driver(pb[mch].driver_add("rotation_euler", 0),
                            f"clamp(blink + wink, 0.0, 1.0) * {coef:.4f}", rig,
                            {"blink": 'pose.bones["c_head"]["blink"]',
                             "wink": f'pose.bones["c_head"]["blink_{s}"]'})
        hand_pose = f"c_hand_pose.{s}"
        if hand_pose in pb:
            look(hand_pose, "square", max(bones[f"hand.{s}"].length * 0.30, 0.012 * height))
            put(hand_pose, "Fingers")
            _prop(pb[hand_pose], "fist", 0.0, "Curl fingers and thumb into a fist (+) or extend (-)", -0.5, 1.0)
            _prop(pb[hand_pose], "spread", 0.0, "Spread fingers and thumb apart (+) or pinch together (-)", -1.0, 1.0)
            _prop(pb[hand_pose], "thumb_curl", 0.0, "Curl the thumb (+) or open (-)", -0.5, 1.0)
            for f in ("index", "middle", "ring", "pinky"):
                _prop(pb[hand_pose], f"{f}_curl", 0.0, f"Curl the {f} finger (+) or extend (-)", -0.5, 1.0)
            spread_sign = -1.0 if s == "L" else 1.0
            if f"index_01.{s}" in bones and f"pinky_01.{s}" in bones:
                x_ax = bones[f"index_01.{s}"].matrix_local.to_3x3().col[0]
                to_idx = bones[f"index_01.{s}"].head_local - bones[f"pinky_01.{s}"].head_local
                if to_idx.length > 1e-6:
                    spread_sign = -1.0 if x_ax.dot(to_idx) > 0 else 1.0
            thumb_oppose_sign = 1.0 if s == "L" else -1.0
            if f"thumb_01.{s}" in bones and f"index_01.{s}" in bones and f"pinky_01.{s}" in bones:
                tx_ax = bones[f"thumb_01.{s}"].matrix_local.to_3x3().col[0]
                to_pinky = bones[f"pinky_01.{s}"].head_local - bones[f"index_01.{s}"].head_local
                if to_pinky.length > 1e-6:
                    thumb_oppose_sign = 1.0 if tx_ax.dot(to_pinky) < 0 else -1.0
            spread_coefs = {"index": 0.34, "middle": 0.08, "ring": -0.18, "pinky": -0.44}
            fist_converge = {"index": -0.05, "middle": 0.0, "ring": 0.05, "pinky": 0.09}
            fist_cascade = {"index": 0.99, "middle": 1.00, "ring": 1.01, "pinky": 1.02}
            # Measure each finger's rest splay relative to middle_01 in its own local frame so
            # closing into a fist adducts splayed fingers cleanly side-by-side instead of a claw.
            mid_bn = f"middle_01.{s}"
            mid_dir = None
            if mid_bn in bones:
                md = bones[mid_bn].tail_local - bones[mid_bn].head_local
                if md.length > 1e-6:
                    mid_dir = md.normalized()
            rest_adduct = {}
            for fn in ("index", "middle", "ring", "pinky"):
                fb_n = f"{fn}_01.{s}"
                if mid_dir is not None and fb_n in bones and fn != "middle":
                    R_f = bones[fb_n].matrix_local.to_3x3()
                    u_loc = R_f.inverted() @ mid_dir
                    rest_adduct[fn] = max(-0.42, min(0.42, math.atan2(-u_loc.x, max(u_loc.y, 1e-4))))
                else:
                    rest_adduct[fn] = 0.0
            thumb_curl_cfg = {1: (0.58, 38.0), 2: (0.76, 52.0), 3: (0.68, 46.0)}
            finger_curl_deg = {1: 91.0, 2: 119.0, 3: 85.0}
            # Zero at fist=0.0, delays thumb wrap until fist > 0.15, reaches 1.0 at fist=1.0,
            # and gently extends to -0.2 at fist=-0.5 (exact 0.0 mm rest drift).
            thumb_ramp = "(clamp((fist - 0.15) * 1.17647, 0.0, 1.0) + max(min(fist, 0.0), -0.5) * 0.4)"
            for f in FINGER_BONES:
                for i in (1, 2, 3):
                    mch = f"mch_{f}_0{i}_macro.{s}"
                    if mch not in pb:
                        continue
                    put(mch, "Mechanism")
                    pb[mch].rotation_mode = "XYZ"
                    if f == "thumb":
                        fist_k, deg = thumb_curl_cfg[i]
                        ang = math.radians(deg)
                        if i == 1:
                            pb[mch].rotation_mode = "YXZ"
                            pron = thumb_oppose_sign * math.radians(55.0)
                            opp = thumb_oppose_sign * math.radians(44.0)
                            thumb_spd = -thumb_oppose_sign * math.radians(16.0)
                            thumb_sup = -thumb_oppose_sign * math.radians(10.0)
                            t_ext1 = math.radians(8.0)
                            _driver(pb[mch].driver_add("rotation_euler", 1),
                                    f"{thumb_ramp} * {pron:.6f} + max(spread, 0) * {thumb_sup:.6f}", rig,
                                    {"fist": f'pose.bones["{hand_pose}"]["fist"]',
                                     "spread": f'pose.bones["{hand_pose}"]["spread"]'})
                            _driver(pb[mch].driver_add("rotation_euler", 2),
                                    f"{thumb_ramp} * {opp:.6f} + spread * {thumb_spd:.6f}", rig,
                                    {"fist": f'pose.bones["{hand_pose}"]["fist"]',
                                     "spread": f'pose.bones["{hand_pose}"]["spread"]'})
                            _driver(pb[mch].driver_add("rotation_euler", 0),
                                    f"-clamp(thumb_curl + {fist_k:.2f} * {thumb_ramp}, -0.2, 1.0) * {ang:.6f} + max(spread, 0) * {t_ext1:.6f}", rig,
                                    {"thumb_curl": f'pose.bones["{hand_pose}"]["thumb_curl"]',
                                     "fist": f'pose.bones["{hand_pose}"]["fist"]',
                                     "spread": f'pose.bones["{hand_pose}"]["spread"]'})
                        elif i == 2:
                            t_ext = math.radians(10.0)
                            _driver(pb[mch].driver_add("rotation_euler", 0),
                                    f"-clamp(thumb_curl + {fist_k:.2f} * {thumb_ramp}, -0.15, 1.0) * {ang:.6f} + max(spread, 0) * {t_ext:.6f}", rig,
                                    {"thumb_curl": f'pose.bones["{hand_pose}"]["thumb_curl"]',
                                     "fist": f'pose.bones["{hand_pose}"]["fist"]',
                                     "spread": f'pose.bones["{hand_pose}"]["spread"]'})
                        else:
                            _driver(pb[mch].driver_add("rotation_euler", 0),
                                    f"-clamp(thumb_curl + {fist_k:.2f} * {thumb_ramp}, -0.1, 1.0) * {ang:.6f}", rig,
                                    {"thumb_curl": f'pose.bones["{hand_pose}"]["thumb_curl"]',
                                     "fist": f'pose.bones["{hand_pose}"]["fist"]'})
                    else:
                        ang = math.radians(finger_curl_deg[i] * fist_cascade[f])
                        if i >= 2:
                            ext = math.radians(10.0)
                            _driver(pb[mch].driver_add("rotation_euler", 0),
                                    f"-clamp(fist + fcurl, -0.06, 1.0) * {ang:.6f} + max(spread, 0) * {ext:.6f}", rig,
                                    {"fist": f'pose.bones["{hand_pose}"]["fist"]',
                                     "fcurl": f'pose.bones["{hand_pose}"]["{f}_curl"]',
                                     "spread": f'pose.bones["{hand_pose}"]["spread"]'})
                        else:
                            _driver(pb[mch].driver_add("rotation_euler", 0),
                                    f"-clamp(fist + fcurl, -0.22, 1.0) * {ang:.6f}", rig,
                                    {"fist": f'pose.bones["{hand_pose}"]["fist"]',
                                     "fcurl": f'pose.bones["{hand_pose}"]["{f}_curl"]'})
                        if i == 1:
                            coef = spread_sign * spread_coefs[f]
                            conv = rest_adduct.get(f, 0.0) + spread_sign * fist_converge[f]
                            _driver(pb[mch].driver_add("rotation_euler", 2),
                                    f"spread * {coef:.6f} + clamp(fist, 0.0, 1.0) * {conv:.6f}", rig,
                                    {"spread": f'pose.bones["{hand_pose}"]["spread"]',
                                     "fist": f'pose.bones["{hand_pose}"]["fist"]'})
        for f in FINGER_BONES:
            for i in (1, 2, 3):
                n = f"c_{f}_0{i}.{s}"
                df = f"{f}_0{i}.{s}"
                if n in pb:
                    copy(df, n)
                    look(n, "ring", rad(df, 0.72, 0.0022))
                    put(n, "Fingers")
                    # Anatomical rotation limits on both individual finger controls and deform bones so
                    # neither manual posing nor stacked macro+manual curl can over-curl or hyperextend.
                    if f == "thumb":
                        x_lo, x_hi = {1: (-65, 30), 2: (-75, 18), 3: (-85, 15)}[i]
                        y_lo, y_hi = {1: (-70, 70), 2: (-20, 20), 3: (-15, 15)}[i]
                        z_lo, z_hi = {1: (-55, 55), 2: (-25, 25), 3: (-15, 15)}[i]
                    else:
                        x_lo, x_hi = {1: (-100, 25), 2: (-122, 10), 3: (-92, 10)}[i]
                        y_lo, y_hi = (-10, 10)
                        z_lo, z_hi = (-28, 28) if i == 1 else (-8, 8)
                    for target_b in (n, df):
                        if target_b not in pb:
                            continue
                        lim = _con(pb[target_b], "LIMIT_ROTATION")
                        lim.owner_space = "LOCAL"
                        lim.use_transform_limit = (target_b == n)
                        lim.use_limit_x = lim.use_limit_y = lim.use_limit_z = True
                        lim.min_x, lim.max_x = math.radians(x_lo), math.radians(x_hi)
                        lim.min_y, lim.max_y = math.radians(y_lo), math.radians(y_hi)
                        lim.min_z, lim.max_z = math.radians(z_lo), math.radians(z_hi)

    _spaces(rig, pb, bones, put)
    _auto_shoulder(rig, pb, bones, copy, switch, put)
    _skirt_helpers(rig, pb)
    _foot_roll(rig, pb, put)
    _defaults(pb, bones)
    mod_ctx = modules.BuildContext(
        rig=rig, scene=scene, height=height, radii=radii, shapes=shapes,
        pb=pb, bones=bones,
        con=_con, copy=copy, look=look, put=put, rad=rad,
        driver=lambda fc, expr, v: _driver(fc, expr, rig, v),
        average=lambda fc, path: _average(fc, rig, path),
        prop=_prop, switch=switch,
    )
    parts.setup_pose(mod_ctx, parts.load(rig))
    rig.show_in_front = True
    arm.display_type = "OCTAHEDRAL"
    arm.show_axes = False


def _prop(pb, name, value, description, lo=None, hi=None, angle=False):
    pb[name] = value
    kw = {"description": description}
    if lo is not None:
        kw.update(min=lo, max=hi, soft_min=lo, soft_max=hi)
    if angle:
        kw["subtype"] = "ANGLE"
    pb.id_properties_ui(name).update(**kw)


def _driver(fc, expr, rig, variables):
    """Simple-expression driver (runs without Python auto-run): variables map name -> data path."""
    drv = fc.driver
    drv.type = "SCRIPTED"
    for name, path in variables.items():
        v = drv.variables.new()
        v.name = name
        v.type = "SINGLE_PROP"
        v.targets[0].id_type = "OBJECT"
        v.targets[0].id = rig
        v.targets[0].data_path = path
    drv.expression = expr


def _spaces(rig, pb, bones, put):
    """What IK hands and feet, the head and FK arms follow. 0 is the everyday choice."""
    jobs = [("mch_head_space", "c_head", "", "c_neck")]
    for s in SIDES:
        jobs += [(f"mch_hand_space.{s}", f"c_hand_ik.{s}", s, None),
                 (f"mch_foot_space.{s}", f"c_foot_ik.{s}", s, None),
                 (f"mch_arm_fk_space.{s}", f"c_upperarm_fk.{s}", s, f"c_clavicle.{s}")]
    for mch, ctl, s, stick_to in jobs:
        if mch not in pb or ctl not in pb:
            continue
        kind = ctl.split(".")[0]
        names = SPACES[kind]
        _prop(pb[ctl], "space", 0, "Follow: " + ", ".join(f"{i} {n}" for i, n in enumerate(names)),
              0, len(names) - 1)
        con = _con(pb[mch], "ARMATURE")
        for i, target in enumerate(SPACE_TARGETS[kind]):
            t = con.targets.new()
            t.target = rig
            t.subtarget = target.format(s=s)
            _driver(t.driver_add("weight"), f"space == {i}", rig, {"space": f'pose.bones["{ctl}"]["space"]'})
        if stick_to:  # the head and shoulder stay attached; only their rotation follows the space
            c = _con(pb[mch], "COPY_LOCATION")
            c.target = rig
            c.subtarget = stick_to
            c.head_tail = 1.0
        put(mch, "Mechanism")


def _auto_shoulder(rig, pb, bones, copy, switch, put):
    """The shoulder follows the arm: the clavicle turns toward a target that rises FOLLOW of the
    elbow's rise above shoulder level and comes forward or back FOLLOW of the elbow's swing, so a
    raised arm lifts the shoulder and a reach brings it forward. Sideways moves and a hanging arm
    leave it alone, and at rest the target sits on the shoulder: the rest pose is untouched.

    The elbow is read from copies of the arm hung from the animator's clavicle (an FK copy turned
    by drivers on the FK control's rotation, an IK copy solved to the IK hand), so nothing reads
    back the arm it moves. The FK arm keeps the animator's turn and only rides along with the
    shoulder joint. `follow` on the clavicle control sets the share (0 turns it off); turning the
    clavicle control still works on top."""
    for s in SIDES:
        ctl, auto, target, elbow = (f"c_clavicle.{s}", f"mch_clavicle_auto.{s}", f"mch_shoulder_target.{s}",
                                    f"mch_elbow_ref.{s}")
        fkref, ikref, foref = f"mch_upperarm_fkref.{s}", f"mch_upperarm_ikref.{s}", f"mch_forearm_ikref.{s}"
        if auto not in pb:
            continue
        # Preserve the anatomy-driven or user-chosen follow value across rebuilds / Apply Joints.
        _prop(pb[ctl], "follow", float(pb[ctl].get("follow", FOLLOW)),
              "Share of the arm's rise and swing the shoulder follows (0: off)", 0.0, 1.0)
        d = _con(pb[auto], "DAMPED_TRACK")
        d.target, d.subtarget, d.track_axis = rig, target, "TRACK_Y"
        # Safety ceiling so auto-follow never over-elevates past +/-25 deg.
        lrot = _con(pb[auto], "LIMIT_ROTATION")
        lrot.owner_space = "LOCAL"
        lrot.use_limit_x = lrot.use_limit_z = True
        lrot.min_x = lrot.min_z = -math.radians(25.0)
        lrot.max_x = lrot.max_z = math.radians(25.0)
        # Where the elbow is, from the animator's shoulder; below shoulder level counts as level.
        pb[fkref].rotation_mode = "QUATERNION"
        for i in range(4):
            _average(pb[fkref].driver_add("rotation_quaternion", i), rig,
                     f'pose.bones["c_upperarm_fk.{s}"].rotation_quaternion[{i}]')
        ik = _con(pb[foref], "IK")
        ik.target, ik.subtarget = rig, f"c_hand_ik.{s}"
        ik.pole_target, ik.pole_subtarget = rig, f"c_arm_pole.{s}"
        ik.pole_angle = _pole_angle(bones[ikref], bones[foref], bones[f"c_arm_pole.{s}"].head_local)
        ik.chain_count = 2
        copy(elbow, fkref, "COPY_LOCATION").head_tail = 1.0
        c = copy(elbow, ikref, "COPY_LOCATION")
        c.head_tail = 1.0
        switch(c, f"c_hand_ik.{s}")
        lim = _con(pb[elbow], "LIMIT_LOCATION")
        lim.use_min_z, lim.min_z, lim.owner_space = True, 0.0, "LOCAL"
        # The target takes `follow` of the elbow's rise and part of its forward move, and smoothly
        # yields to 0.0 when c_clavicle is posed manually (>= 15 deg = 0.2618 rad) so manual
        # clavicle posing never double-lifts. Uses only Blender simple-expression built-ins.
        for axis, scale in (("z", "1.0"), ("y", f"{FOLLOW_FORWARD}")):
            c = copy(target, elbow, "COPY_LOCATION")
            c.use_offset = True
            c.use_x, c.use_y, c.use_z = False, axis == "y", axis == "z"
            c.target_space = c.owner_space = "LOCAL"
            fc = c.driver_add("influence")
            drv = fc.driver
            drv.type = "SCRIPTED"
            vf = drv.variables.new()
            vf.name, vf.type = "follow", "SINGLE_PROP"
            vf.targets[0].id_type, vf.targets[0].id = "OBJECT", rig
            vf.targets[0].data_path = f'pose.bones["{ctl}"]["follow"]'
            for vn, tt in (("rx", "ROT_X"), ("rz", "ROT_Z")):
                vt = drv.variables.new()
                vt.name, vt.type = vn, "TRANSFORMS"
                t = vt.targets[0]
                t.id, t.bone_target = rig, ctl
                t.transform_type, t.transform_space = tt, "LOCAL_SPACE"
            drv.expression = f"follow * {scale} * clamp(1.0 - (abs(rx) + abs(rz)) / 0.2618, 0.0, 1.0)"
        copy(f"mch_arm_fk_shift.{s}", auto, "COPY_LOCATION").head_tail = 1.0
        for n in (auto, target, elbow, fkref, ikref, foref, f"mch_arm_fk_shift.{s}"):
            put(n, "Mechanism")


def _skirt_helpers(rig, pb):
    """Addon-free simple-expression drivers for tubular-gown skirt helper bones.

    All 8 skirt helpers point downward (-Z) with roll target 'front' (-Y), sharing the exact local
    axes of thigh.L/thigh.R (+ROT_X = forward swing, +ROT_Z/.L and -ROT_Z/.R = outward swing).
    Upper segments follow the leading thigh outward/forward so knees never poke through; lower
    segments counter-rotate back toward vertical so the hem drapes smoothly downward in sit/squat
    instead of flipping inside-out. Zero rotation at rest -> exact 0.000 mm rest drift."""
    if "thigh.L" not in pb or "thigh.R" not in pb:
        return

    def _tx_drv(bone_name, axis, expr, vars_spec):
        pbone = pb.get(bone_name)
        if pbone is None:
            return
        pbone.rotation_mode = "XYZ"
        pbone.driver_remove("rotation_euler", axis)
        drv = pbone.driver_add("rotation_euler", axis).driver
        drv.type = "SCRIPTED"
        for vn, tgt_bone, ttype in vars_spec:
            v = drv.variables.new()
            v.name, v.type = vn, "TRANSFORMS"
            t = v.targets[0]
            t.id, t.bone_target = rig, tgt_bone
            t.transform_type, t.transform_space = ttype, "LOCAL_SPACE"
        drv.expression = expr

    for bn in ("skirt_front_01", "skirt_front_02", "skirt_back_01", "skirt_back_02",
               "skirt_side_01.L", "skirt_side_02.L", "skirt_side_01.R", "skirt_side_02.R"):
        if bn in pb:
            for ax in range(3):
                pb[bn].driver_remove("rotation_euler", ax)
            pb[bn].rotation_euler = (0.0, 0.0, 0.0)

    if "skirt_front_01" in pb:
        _tx_drv("skirt_front_01", 0, "max(max(lx, rx), 0.0) * 1.00",
                [("lx", "thigh.L", "ROT_X"), ("rx", "thigh.R", "ROT_X")])
        _tx_drv("skirt_front_01", 2, "(max(lz, 0.0) + min(rz, 0.0)) * 0.25",
                [("lz", "thigh.L", "ROT_Z"), ("rz", "thigh.R", "ROT_Z")])
    if "skirt_front_02" in pb and "skirt_front_01" in pb:
        _tx_drv("skirt_front_02", 0, "-px * 0.88", [("px", "skirt_front_01", "ROT_X")])
    if "skirt_back_01" in pb:
        _tx_drv("skirt_back_01", 0, "max(max(lx, rx), 0.0) * 0.35 + min(min(lx, rx), 0.0) * 0.90",
                [("lx", "thigh.L", "ROT_X"), ("rx", "thigh.R", "ROT_X")])
        _tx_drv("skirt_back_01", 2, "(max(lz, 0.0) + min(rz, 0.0)) * 0.25",
                [("lz", "thigh.L", "ROT_Z"), ("rz", "thigh.R", "ROT_Z")])
    if "skirt_back_02" in pb and "skirt_back_01" in pb:
        _tx_drv("skirt_back_02", 0, "-px * 0.65", [("px", "skirt_back_01", "ROT_X")])
    if "skirt_side_01.L" in pb:
        _tx_drv("skirt_side_01.L", 0, "max(max(lx, 0.0) * 0.92, max(rx, 0.0) * 0.44)",
                [("lx", "thigh.L", "ROT_X"), ("rx", "thigh.R", "ROT_X")])
        _tx_drv("skirt_side_01.L", 2, "max(lz, 0.0) * 0.94", [("lz", "thigh.L", "ROT_Z")])
    if "skirt_side_02.L" in pb and "skirt_side_01.L" in pb:
        _tx_drv("skirt_side_02.L", 0, "-px * 0.85", [("px", "skirt_side_01.L", "ROT_X")])
        _tx_drv("skirt_side_02.L", 2, "-pz * 0.20", [("pz", "skirt_side_01.L", "ROT_Z")])
    if "skirt_side_01.R" in pb:
        _tx_drv("skirt_side_01.R", 0, "max(max(rx, 0.0) * 0.92, max(lx, 0.0) * 0.44)",
                [("rx", "thigh.R", "ROT_X"), ("lx", "thigh.L", "ROT_X")])
        _tx_drv("skirt_side_01.R", 2, "min(rz, 0.0) * 0.94", [("rz", "thigh.R", "ROT_Z")])
    if "skirt_side_02.R" in pb and "skirt_side_01.R" in pb:
        _tx_drv("skirt_side_02.R", 0, "-px * 0.85", [("px", "skirt_side_01.R", "ROT_X")])
        _tx_drv("skirt_side_02.R", 2, "-pz * 0.20", [("pz", "skirt_side_01.R", "ROT_Z")])


def _average(fc, rig, path):
    """A driver that passes one property through (no expression)."""
    drv = fc.driver
    drv.type = "AVERAGE"
    v = drv.variables.new()
    v.type = "SINGLE_PROP"
    v.targets[0].id_type = "OBJECT"
    v.targets[0].id = rig
    v.targets[0].data_path = path


def _foot_roll(rig, pb, put):
    """Roll (heel back, ball, then toe tip past the break angle) and bank, as sliders on the foot."""
    for s in SIDES:
        ctl = f"c_foot_ik.{s}"
        if ctl not in pb:
            continue
        _prop(pb[ctl], "roll", 0.0, "Rock back on the heel (-) or roll onto the ball and toes (+)",
              -math.pi / 2, math.pi / 2, angle=True)
        _prop(pb[ctl], "roll_break", math.radians(35), "Roll angle where the ball lifts onto the toe tip",
              0.0, math.pi / 2, angle=True)
        _prop(pb[ctl], "bank", 0.0, "Tilt onto the outer (+) or inner (-) edge of the foot",
              -math.pi / 2, math.pi / 2, angle=True)
        v = {n: f'pose.bones["{ctl}"]["{p}"]' for n, p in (("roll", "roll"), ("brk", "roll_break"),
                                                             ("bank", "bank"), ("ik", "ik"))}
        out_sign = "-" if s == "L" else ""
        in_sign = "" if s == "L" else "-"
        for bone, axis, expr in ((f"mch_heel.{s}", 0, "max(-roll, 0)"),
                                 (f"mch_ball.{s}", 0, "-clamp(roll, 0, brk)"),
                                 (f"mch_toe_tip.{s}", 0, "-max(roll - brk, 0)"),
                                 (f"mch_toe_roll.{s}", 0, "clamp(roll, 0, brk) * ik"),
                                 (f"mch_bank_out.{s}", 1, f"{out_sign}max(bank, 0)"),
                                 (f"mch_bank_in.{s}", 1, f"{in_sign}(-min(bank, 0))")):
            pb[bone].rotation_mode = "XYZ"
            _driver(pb[bone].driver_add("rotation_euler", axis), expr, rig, v)
            put(bone, "Mechanism")


def _defaults(pb, bones):
    """Rotation modes and locks an animator expects: hinges bend, nothing slides off its socket."""
    for p in pb:
        if bones[p.name].use_deform or p.name.startswith("mch_"):
            continue
        p.rotation_mode = "QUATERNION"
        free = (
            p.name in ("c_root", "c_hips", "c_body", "c_hand_ik.L", "c_hand_ik.R", "c_foot_ik.L", "c_foot_ik.R")
            or "_pole" in p.name
            or "_ik" in p.name
            or "_sim" in p.name
            or (bones[p.name].get(modules.MOD_TAG) and not bones[p.name].use_connect)
        )
        if bones[p.name].parent is not None and not free:
            p.lock_location = (True, True, True)
        else:
            p.lock_location = (False, False, False)
    if "c_jaw" in pb:
        pb["c_jaw"].rotation_mode = "XYZ"
        pb["c_jaw"].lock_rotation = (False, True, True)
    for s in SIDES:
        for lid in ("eyelid_upper", "eyelid_lower"):
            n = f"c_{lid}.{s}"
            if n in pb:
                pb[n].rotation_mode = "XYZ"
                pb[n].lock_rotation = (False, True, True)
        for n in (f"c_forearm_fk.{s}", f"c_shin_fk.{s}"):  # bend and twist, no sideways bend
            if n not in pb:
                continue
            pb[n].rotation_mode = "XYZ"
            pb[n].lock_rotation = (False, False, True)
        for f in FINGER_BONES:
            for i in (1, 2, 3):
                n = f"c_{f}_0{i}.{s}"
                if n not in pb or f == "thumb":
                    continue
                pb[n].rotation_mode = "XYZ"
                pb[n].lock_rotation = (False, True, i > 1)  # knuckles also spread; the rest only bend


def set_ik(rig, limb, value):
    """Switch both arms or both legs between FK (0) and IK (1) and show the matching controls."""
    ctl = "c_hand_ik" if limb == "arm" else "c_foot_ik"
    for s in SIDES:
        n = f"{ctl}.{s}"
        if n in rig.pose.bones:
            rig.pose.bones[n]["ik"] = float(value)
    fk, ik = ("Arm FK", "Arm IK") if limb == "arm" else ("Leg FK", "Leg IK")
    cols = rig.data.collections
    if fk in cols and ik in cols:
        cols[fk].is_visible = value < 0.5
        cols[ik].is_visible = value >= 0.5
    rig.update_tag()
