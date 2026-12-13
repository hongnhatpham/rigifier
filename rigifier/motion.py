"""A short test motion that bends every joint, to check the skin right after rigging."""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Quaternion, Vector

from .skeleton import FINGER_BONES

ACTION = "RF_TestMotion"
SIDES = (("L", 1), ("R", -1))
# (frame, pose) — poses are built in _pose()
KEYS = (1, 14, 26, 38, 50, 62, 74)
POSES = ("rest", "arms_up", "rest", "reach", "squat", "twist", "rest")


def _local(rig, name, axis, angle):
    """A rotation about a world axis, expressed in the bone's own rest frame."""
    R = rig.data.bones[name].matrix_local.to_3x3()
    return Quaternion((R.inverted() @ Vector(axis)).normalized(), angle)


def _below_horizon(rig, name):
    bone = rig.data.bones[name]
    d = (bone.tail_local - bone.head_local).normalized()
    return math.asin(max(-1.0, min(1.0, -d.z)))


def _pose(rig, kind, *, wide=False):
    """Pose bone values (rotation quaternions and locations) for one key pose."""
    pb = rig.pose.bones
    leg_len = rig.data.bones["thigh.L"].length + rig.data.bones["shin.L"].length
    out = {}
    if kind == "arms_up":
        for s, sign in SIDES:
            a = _below_horizon(rig, f"upperarm.{s}")
            if wide:
                lift = _local(rig, f"upperarm.{s}", (0, -sign, 0), a - math.radians(12))
                turn = Quaternion((0, 1, 0), -sign * math.radians(68))
                out[f"c_upperarm_fk.{s}"] = ("rot", lift @ turn)
                out[f"c_forearm_fk.{s}"] = ("rot", Quaternion((1, 0, 0), -math.radians(68)))
                continue
            out[f"c_upperarm_fk.{s}"] = ("rot", _local(rig, f"upperarm.{s}", (0, -sign, 0), a + math.radians(70)))
            out[f"c_clavicle.{s}"] = ("rot", _local(rig, f"clavicle.{s}", (0, -sign, 0), math.radians(15)))
            out[f"c_forearm_fk.{s}"] = ("rot", _local(rig, f"forearm.{s}", (0, -sign, 0), math.radians(10)))
    elif kind == "reach":
        for s, sign in SIDES:
            a = _below_horizon(rig, f"upperarm.{s}")
            drop, sweep, bend = 0, 75, 95
            turn, flex, thumb, curl = 80, 30, 30, 75
            if wide:
                drop, sweep, bend = (12, 66, 24) if s == "L" else (27, 34, 67)
                turn, flex = -60, 10
                thumb, curl = (7, 18) if s == "L" else (27, 68)
            lift = _local(rig, f"upperarm.{s}", (0, -sign, 0), a - math.radians(drop))
            swing = _local(rig, f"upperarm.{s}", (0, 0, 1), -sign * math.radians(sweep))
            out[f"c_upperarm_fk.{s}"] = ("rot", swing @ lift)
            out[f"c_forearm_fk.{s}"] = ("rot", Quaternion((1, 0, 0), -math.radians(bend)))
            out[f"c_hand_fk.{s}"] = ("rot", Quaternion((0, 1, 0), sign * math.radians(turn))
                                     @ Quaternion((1, 0, 0), math.radians(flex)))
            for f in FINGER_BONES:
                for i in (1, 2, 3):
                    n = f"c_{f}_0{i}.{s}"
                    if n in pb:
                        ang = -math.radians(thumb if f == "thumb" else curl)
                        out[n] = ("rot", Quaternion((1, 0, 0), ang))
    elif kind == "squat":
        out["c_hips"] = ("loc", Vector((0, -0.32 * leg_len, 0)))
        out["c_spine_01"] = ("rot", _local(rig, "spine_01", (1, 0, 0), math.radians(18)))
        out["c_spine_02"] = ("rot", _local(rig, "spine_02", (1, 0, 0), math.radians(10)))
        for s, sign in SIDES:
            a = _below_horizon(rig, f"upperarm.{s}")
            swing = _local(rig, f"upperarm.{s}", (0, 0, 1), -sign * math.radians(70))
            out[f"c_upperarm_fk.{s}"] = ("rot", swing @ _local(rig, f"upperarm.{s}", (0, -sign, 0), a * 0.6))
    elif kind == "twist":
        out["c_spine_02"] = ("rot", _local(rig, "spine_02", (0, 0, 1), math.radians(20)))
        out["c_spine_03"] = ("rot", _local(rig, "spine_03", (0, 0, 1), math.radians(20)))
        out["c_head"] = ("rot", _local(rig, "head", (0, 0, 1), math.radians(35)))
        out["c_neck"] = ("rot", _local(rig, "neck", (1, 0, 0), math.radians(-10)))
        out["c_foot_ik.L"] = ("loc", Vector((0, 0.35 * leg_len, 0.45 * leg_len)))
        out["c_foot_ik.R"] = ("rot", Quaternion((1, 0, 0), math.radians(20)))
        out["c_toe.L"] = ("rot", Quaternion((1, 0, 0), math.radians(30)))
    elif kind == "sit":
        for s, _ in SIDES:
            for bone, angle in (("thigh", -90), ("shin", 90)):
                out[f"c_{bone}_fk.{s}"] = ("rot", _local(rig, f"{bone}.{s}", (1, 0, 0), math.radians(angle)))
    elif kind == "step":
        out["c_thigh_fk.L"] = ("rot", _local(rig, "thigh.L", (0, 1, 0), math.radians(-60)))
    return out


STATE = "_rf_preview"
CHANNELS = ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale")
TEST_POSES = {"arms_up": "Arms up", "reach": "Reach", "squat": "Squat", "twist": "Twist",
              "sit": "Sit", "step": "Side lift"}


def is_test_action(action):
    """A generated clip renamed by the artist becomes an ordinary action."""
    return action is not None and action.get(STATE) == action.name


def is_playing(rig):
    return STATE in rig


def rotation_path(p):
    return {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
        p.rotation_mode, "rotation_euler")


def capture_pose(rig, *, controls_only=False):
    bones = [p for p in rig.pose.bones if not controls_only or p.name.startswith("c_")]
    return {
        "pose": {p.name: [v for key in CHANNELS for v in getattr(p, key)] for p in bones},
        "modes": {p.name: p.rotation_mode for p in bones if p.name.startswith("c_")},
        "props": {p.name: {k: v for k, v in p.items() if isinstance(v, (bool, int, float))}
                  for p in bones if p.name.startswith("c_") and p.keys()},
    }


def restore_pose(rig, state):
    for name, values in state["pose"].items():
        p = rig.pose.bones.get(name)
        if p is not None:
            if name in state.get("modes", {}) and p.rotation_mode != state["modes"][name]:
                p.rotation_mode = state["modes"][name]
            i = 0
            for key in CHANNELS:
                end = i + len(getattr(p, key))
                setattr(p, key, values[i:end])
                i = end
            for key, value in state["props"].get(name, {}).items():
                if key in p and p[key] != value:
                    p[key] = value
    rig.update_tag()


def _begin(context, rig):
    scene = context.scene
    ad = rig.animation_data or rig.animation_data_create()
    if ad.use_tweak_mode:
        raise RuntimeError("Exit NLA Tweak Mode before testing the rig")
    # A scene has one timeline. Restore its previous preview before another rig borrows it.
    for ob in scene.objects:
        if ob.type == "ARMATURE" and is_playing(ob):
            stop(context, ob)
    state = {
        "range": [scene.frame_start, scene.frame_end, scene.frame_current],
        "subframe": scene.frame_subframe, "preview_range": scene.use_preview_range,
        "nla": ad.use_nla, "blend": ad.action_blend_type, "influence": ad.action_influence,
        **capture_pose(rig),
    }
    if ad.action:
        state.update(action=ad.action, slot=ad.action_slot_handle)
    state["visibility"] = {c.name: c.is_visible for c in rig.data.collections}
    state["solo"] = {c.name: True for c in rig.data.collections_all if c.is_solo}
    # Blender ID references keep the exact action alive across renames, Undo and file reloads.
    rig[STATE] = state
    for name in state["solo"]:
        rig.data.collections_all[name].is_solo = False
    for c in rig.data.collections:
        c.is_visible = False
    ad.action = None
    ad.use_nla = False
    ad.action_blend_type = "REPLACE"
    ad.action_influence = 1.0


def _clear_pose(rig):
    for p in rig.pose.bones:
        p.location = Vector()
        p.rotation_quaternion = Quaternion()
        p.rotation_euler = (0, 0, 0)
        p.rotation_axis_angle = (0, 0, 1, 0)
        p.scale = Vector((1, 1, 1))


def _set_pose(rig, kind, values):
    _clear_pose(rig)
    for name in rig[STATE]["props"]:
        p = rig.pose.bones.get(name)
        if p is None:
            continue
        if "space" in p:
            p["space"] = 0
        if not name.startswith(("c_hand_ik.", "c_foot_ik.")):
            continue
        if "ik" in p:
            p["ik"] = float(name.startswith("c_foot_ik.") and kind not in ("sit", "step"))
        for key in ("roll", "bank"):
            if key in p:
                p[key] = 0.0
    for name, (what, v) in values.items():
        p = rig.pose.bones[name]
        if what == "loc":
            p.location = v
        elif p.rotation_mode == "QUATERNION":
            p.rotation_quaternion = v
        elif p.rotation_mode == "AXIS_ANGLE":
            axis, angle = v.to_axis_angle()
            p.rotation_axis_angle = (angle, *axis)
        else:
            p.rotation_euler = v.to_euler(p.rotation_mode)
    rig.update_tag()


def rest_faces(context, rig, meshes):
    """Ray hits refer to the evaluated polygons, including mirrored and subdivided faces."""
    dg = context.evaluated_depsgraph_get()
    inverse = rig.matrix_world.inverted_safe()
    faces = {}
    for ob in meshes:
        if ob.visible_get():
            ev = ob.evaluated_get(dg)
            centres = np.empty((len(ev.data.polygons), 3), np.float32)
            ev.data.polygons.foreach_get("center", centres.ravel())
            faces[ob] = (inverse @ ev.matrix_world, centres)
    return faces


def arm_overlap(context, rig, faces, *, chest=False):
    """Find hands and forearms enclosed by the headgear or chest in a deep bend."""
    bones = rig.pose.bones
    centre = bones.get("spine_03" if chest else "head")
    if centre is None or "neck" not in bones:
        return {}
    height = float(rig["rf_height"])
    neck = bones["neck"]
    probes = {}
    for side, _ in SIDES:
        for part in ("hand.", "forearm."):
            bone = bones.get(part + side)
            if not bone:
                continue
            point = bone.head.lerp(bone.tail, .5)
            rest = bone.bone.head_local.lerp(bone.bone.tail_local, .5)
            near = ((point - centre.head).length < .22 * height if chest else
                    point.z >= neck.head.z and (point - centre.head).length < .4 * height)
            if near and (point - rest).length > .09 * height:
                probes[bone.name] = point, rest
    if not probes:
        return {}
    dg = context.evaluated_depsgraph_get()
    inverse = rig.matrix_world.inverted_safe()
    found = {}
    for ob, (initial, centres) in faces.items():
        ev = ob.evaluated_get(dg)
        if len(ev.data.polygons) != len(centres):
            continue
        fwd = inverse @ ev.matrix_world
        inv = fwd.inverted_safe()
        lo, hi = ev.bound_box[0], ev.bound_box[6]
        for name, (point, rest) in probes.items():
            end = inv @ point
            if name in found or not all(a < x < b for a, x, b in zip(lo, end, hi)):
                continue
            # Trace inward from the six faces and eight corners to ignore the arm's own skin.
            covered = local = 0
            for ray in _RAYS:
                offset = inv.to_3x3() @ ray * (1.8 * height)
                hit, pos, _, face = ev.ray_cast(end + offset, -offset, distance=offset.length)
                if not hit or not 0 <= face < len(centres):
                    continue
                origin = initial @ Vector(centres[face])
                if (origin - rest).length <= .11 * height or (point - fwd @ pos).length <= .002 * height:
                    continue
                covered += 1
                if chest:
                    local += (origin - centre.bone.head_local).length < .23 * height
                else:
                    local += origin.z >= neck.bone.head_local.z - .015 * height
            if covered >= 12 and local >= (10 if chest else 12):
                found[name] = (bones[name].head.copy(), bones[name].tail.copy())
    return found


_RAYS = [Vector((x, y, z)).normalized() for x in (-1, 0, 1) for y in (-1, 0, 1)
         for z in (-1, 0, 1) if abs(x) + abs(y) + abs(z) in (1, 3)]


def start(context, rig):
    """Play a temporary action without modifying the artist's clips or their slots."""
    from .pipeline import skinned_meshes

    _begin(context, rig)
    try:
        _set_pose(rig, "rest", {})
        faces = rest_faces(context, rig, skinned_meshes(rig))
        _set_pose(rig, "arms_up", _pose(rig, "arms_up"))
        context.view_layer.update()
        helmet = bool(arm_overlap(context, rig, faces))
        poses = [_pose(rig, k, wide=helmet or k == "reach") for k in POSES]
        clip = bpy.data.actions.new(ACTION)
        clip[STATE] = clip.name
        rig[STATE]["clip"] = clip
        rig.animation_data.action = clip
        names = sorted(set().union(*poses))
        for frame, kind, values in zip(KEYS, POSES, poses):
            _set_pose(rig, kind, values)
            for name in names:
                p = rig.pose.bones[name]
                p.keyframe_insert(rotation_path(p), frame=frame)
                p.keyframe_insert("location", frame=frame)
        scene = context.scene
        scene.use_preview_range = False
        scene.frame_start, scene.frame_end = KEYS[0], KEYS[-1]
        scene.frame_set(KEYS[0])
    except Exception:
        stop(context, rig)
        raise
    return KEYS, POSES


def hold(context, rig, kind, percent=100):
    """Hold a test pose without keying it or moving the playhead."""
    if not is_playing(rig) or "clip" in rig[STATE]:
        _begin(context, rig)
    try:
        state = rig[STATE]
        state["pose_name"] = kind
        state["percent"] = percent
        values = _pose(rig, kind)
        if percent != 100:
            t = percent / 100
            values = {n: (channel, v * t if channel == "loc" else Quaternion().slerp(v, t))
                      for n, (channel, v) in values.items()}
        _set_pose(rig, kind, values)
        context.view_layer.update()
    except Exception:
        stop(context, rig)
        raise


def stop(context, rig):
    """Return the timeline, action slot, controls and unkeyed pose to their original state."""
    state = rig.get(STATE)
    if state is None:
        return
    ad = rig.animation_data or rig.animation_data_create()
    clip = state.get("clip")
    original = state.get("action")
    restore = ad.action is None or (ad.action == clip and is_test_action(clip))
    if restore:
        ad.action = original
        if ad.action:
            slot = next((s for s in ad.action.slots if s.handle == state["slot"]), None)
            ad.action_slot = slot
    ad.use_nla = state["nla"]
    ad.action_blend_type = state["blend"]
    ad.action_influence = state["influence"]
    scene = context.scene
    first, last, frame = state["range"]
    scene.frame_start, scene.frame_end = first, last
    scene.use_preview_range = state["preview_range"]
    if restore:
        scene.frame_set(frame, subframe=state["subframe"])
    adopted = ad.action is not None and ad.action == clip and not restore
    if not adopted:
        restore_pose(rig, state)
    for name, visible in state.get("visibility", {}).items():
        if name in rig.data.collections:
            rig.data.collections[name].is_visible = visible
    for name in state.get("solo", {}):
        if name in rig.data.collections_all:
            rig.data.collections_all[name].is_solo = True
    del rig[STATE]
    if original and not original.users:
        original.use_fake_user = True
    if is_test_action(clip) and not clip.users:
        bpy.data.actions.remove(clip)
    elif clip is not None and not is_test_action(clip) and STATE in clip:
        del clip[STATE]
        if not clip.users:
            clip.use_fake_user = True
    rig.update_tag()
    if not restore:
        scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
    context.view_layer.update()
