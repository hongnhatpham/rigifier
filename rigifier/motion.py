"""A short test motion that bends every joint, to check the skin right after rigging."""

from __future__ import annotations

import math

import bpy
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
    d = rig.data.bones[name].vector.normalized()
    return math.asin(max(-1.0, min(1.0, -d.z)))


def _pose(rig, kind):
    """Pose bone values (rotation quaternions and locations) for one key pose."""
    pb = rig.pose.bones
    leg_len = rig.data.bones["thigh.L"].length + rig.data.bones["shin.L"].length
    out = {}
    if kind == "arms_up":
        for s, sign in SIDES:
            a = _below_horizon(rig, f"upperarm.{s}")
            out[f"c_upperarm_fk.{s}"] = ("rot", _local(rig, f"upperarm.{s}", (0, -sign, 0), a + math.radians(70)))
            out[f"c_clavicle.{s}"] = ("rot", _local(rig, f"clavicle.{s}", (0, -sign, 0), math.radians(15)))
            out[f"c_forearm_fk.{s}"] = ("rot", _local(rig, f"forearm.{s}", (0, -sign, 0), math.radians(10)))
    elif kind == "reach":
        for s, sign in SIDES:
            a = _below_horizon(rig, f"upperarm.{s}")
            lift = _local(rig, f"upperarm.{s}", (0, -sign, 0), a)
            swing = _local(rig, f"upperarm.{s}", (0, 0, 1), -sign * math.radians(75))
            out[f"c_upperarm_fk.{s}"] = ("rot", swing @ lift)
            out[f"c_forearm_fk.{s}"] = ("rot", Quaternion((1, 0, 0), -math.radians(95)))
            # Flex the wrist and turn it 80 degrees, the turn that pinches a forearm without twist bones.
            out[f"c_hand_fk.{s}"] = ("rot", Quaternion((0, 1, 0), sign * math.radians(80))
                                     @ Quaternion((1, 0, 0), math.radians(30)))
            for f in FINGER_BONES:
                for i in (1, 2, 3):
                    n = f"c_{f}_0{i}.{s}"
                    if n in pb:
                        ang = -math.radians(30 if f == "thumb" else 75)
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
    return out


# What the test motion changes, kept per rig so Stop can put it back (not saved in the file).
_saved: dict = {}


def start(context, rig):
    """Key the test motion into its own action and play it from the first frame."""
    ad = rig.animation_data or rig.animation_data_create()
    scene = context.scene
    if rig.name not in _saved:
        _saved[rig.name] = {
            "range": (scene.frame_start, scene.frame_end, scene.frame_current),
            "pose": {p.name: p.matrix_basis.copy() for p in rig.pose.bones},
            "ik": {n: rig.pose.bones[n]["ik"] for n in ("c_hand_ik.L", "c_hand_ik.R", "c_foot_ik.L", "c_foot_ik.R")
                   if n in rig.pose.bones},
        }
    for n, v in (("c_hand_ik", 0.0), ("c_foot_ik", 1.0)):  # its keys drive FK arms and IK legs
        for s in ("L", "R"):
            if f"{n}.{s}" in rig.pose.bones:
                rig.pose.bones[f"{n}.{s}"]["ik"] = v
    rig.update_tag()
    if ad.action and ad.action.name != ACTION:
        rig["rf_prev_action"] = ad.action.name
        ad.action.use_fake_user = True
    old = bpy.data.actions.get(ACTION)
    if old:
        bpy.data.actions.remove(old)
    ad.action = bpy.data.actions.new(ACTION)
    _clear_pose(rig)
    names = set()
    poses = [_pose(rig, k) for k in POSES]
    for p in poses:
        names |= set(p)
    for frame, values in zip(KEYS, poses):
        for n in names:
            pbn = rig.pose.bones[n]
            q, loc = Quaternion(), Vector()
            if n in values:
                kind, v = values[n]
                if kind == "rot":
                    q = v
                else:
                    loc = v
            pbn.location = loc
            if pbn.rotation_mode == "QUATERNION":
                pbn.rotation_quaternion = q
                pbn.keyframe_insert("rotation_quaternion", frame=frame)
            else:
                pbn.rotation_euler = q.to_euler(pbn.rotation_mode)
                pbn.keyframe_insert("rotation_euler", frame=frame)
            pbn.keyframe_insert("location", frame=frame)
    scene = context.scene
    scene.frame_start, scene.frame_end = KEYS[0], KEYS[-1]
    scene.frame_set(KEYS[0])
    return KEYS, POSES


def stop(context, rig):
    """Remove the test motion and put the rig back as it was."""
    ad = rig.animation_data
    act = bpy.data.actions.get(ACTION)
    if ad and ad.action == act:
        ad.action = None
        prev = rig.get("rf_prev_action")
        if prev and prev in bpy.data.actions:
            ad.action = bpy.data.actions[prev]
    if act:
        bpy.data.actions.remove(act)
    if "rf_prev_action" in rig:
        del rig["rf_prev_action"]
    _clear_pose(rig)
    saved = _saved.pop(rig.name, None)
    if saved:
        scene = context.scene
        scene.frame_start, scene.frame_end, frame = saved["range"]
        scene.frame_set(frame)
        for n, m in saved["pose"].items():
            if n in rig.pose.bones:
                rig.pose.bones[n].matrix_basis = m
        for n, v in saved["ik"].items():
            if n in rig.pose.bones:
                rig.pose.bones[n]["ik"] = v
        rig.update_tag()
    context.view_layer.update()


def is_playing(rig):
    ad = rig.animation_data
    return bool(ad and ad.action and ad.action.name == ACTION)


def _clear_pose(rig):
    for p in rig.pose.bones:
        p.location = Vector()
        p.rotation_quaternion = Quaternion()
        p.rotation_euler = (0, 0, 0)
        p.scale = Vector((1, 1, 1))
