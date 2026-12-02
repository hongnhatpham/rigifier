"""Switch IK/FK and spaces without the pose jumping.

Each switch reads where the deform bones are now, flips the property, and puts the controls back
so the deform bones land where they were.
"""

from __future__ import annotations

LIMBS = {
    "arm": {"ctl": "c_hand_ik", "fk": ("c_upperarm_fk", "c_forearm_fk", "c_hand_fk"),
            "deform": ("upperarm", "forearm", "hand"), "pole": "c_arm_pole"},
    "leg": {"ctl": "c_foot_ik", "fk": ("c_thigh_fk", "c_shin_fk", "c_foot_fk"),
            "deform": ("thigh", "shin", "foot"), "pole": "c_knee_pole"},
}


def _update(context, rig=None):
    if rig is not None:  # custom property changes do not re-run their drivers on their own
        rig.update_tag()
    context.view_layer.update()


def _keep_offset(rig, ctl, deform, deform_pose):
    """Where `ctl` goes so it keeps its rest offset to `deform`, now posed at deform_pose."""
    bones = rig.data.bones
    return deform_pose @ bones[deform].matrix_local.inverted() @ bones[ctl].matrix_local


def _fcurve(rig, path):
    ad = rig.animation_data
    act = ad.action if ad else None
    if act is None:
        return None
    try:
        curves = [fc for layer in act.layers for st in layer.strips for bag in st.channelbags for fc in bag.fcurves]
    except AttributeError:  # Blender before slotted actions
        curves = list(getattr(act, "fcurves", []))
    return next((fc for fc in curves if fc.data_path == path), None)


def _keying(context, rig, prop_owner, prop):
    """Switches are keyed when auto-key is on or the switch is already animated."""
    path = f'pose.bones["{prop_owner}"]["{prop}"]'
    return context.scene.tool_settings.use_keyframe_insert_auto or _fcurve(rig, path) is not None


def _hold_before(context, rig, names):
    """Key controls on the frame before a space switch, as they are there, so they do not drift
    toward the switch's compensated values over the frames leading up to it."""
    scene = context.scene
    frame = scene.frame_current
    scene.frame_set(frame - 1)
    for n in names:
        p = rig.pose.bones[n]
        p.keyframe_insert("location", frame=frame - 1)
        p.keyframe_insert("rotation_quaternion" if p.rotation_mode == "QUATERNION" else "rotation_euler",
                          frame=frame - 1)
        p.keyframe_insert("scale", frame=frame - 1)
    scene.frame_set(frame)


def _key(context, rig, names, prop_owner, prop, old_value):
    """Key the switch so it holds in animation: the old value on the frame before, the new one on
    this frame, both stepped, plus the controls that moved. Keys when auto-key is on or the switch
    is already animated."""
    path = f'pose.bones["{prop_owner}"]["{prop}"]'
    if not _keying(context, rig, prop_owner, prop):
        return
    frame = context.scene.frame_current
    owner = rig.pose.bones[prop_owner]
    new_value = owner[prop]
    owner[prop] = old_value
    owner.keyframe_insert(f'["{prop}"]', frame=frame - 1)
    owner[prop] = new_value
    owner.keyframe_insert(f'["{prop}"]', frame=frame)
    fc = _fcurve(rig, path)
    if fc:
        for kp in fc.keyframe_points:
            if kp.co.x in (frame - 1, frame):
                kp.interpolation = "CONSTANT"
    for n in names:
        p = rig.pose.bones[n]
        p.keyframe_insert("location", frame=frame)
        p.keyframe_insert("rotation_quaternion" if p.rotation_mode == "QUATERNION" else "rotation_euler",
                          frame=frame)
        p.keyframe_insert("scale", frame=frame)


def _show(rig, limb, to_ik):
    """Show the controls the limb now uses (switching one side must not hide its handles)."""
    cols = rig.data.collections
    name = ("Arm " if limb == "arm" else "Leg ") + ("IK" if to_ik else "FK")
    if name in cols:
        cols[name].is_visible = True


def snap_limb(context, rig, limb, side, to_ik):
    """Switch one arm or leg between FK and IK, matching the pose it has now."""
    spec = LIMBS[limb]
    pb, bones = rig.pose.bones, rig.data.bones
    deform = [f"{d}.{side}" for d in spec["deform"]]
    ctl = f"{spec['ctl']}.{side}"
    if ctl not in pb:
        return
    _update(context)
    pose = {n: pb[n].matrix.copy() for n in deform}
    old = pb[ctl]["ik"]
    changed = []
    if to_ik:
        if limb == "leg":  # with no roll or bank the control maps straight onto the foot
            pb[ctl]["roll"] = 0.0
            pb[ctl]["bank"] = 0.0
            _update(context, rig)
        pb[ctl].matrix = _keep_offset(rig, ctl, deform[2], pose[deform[2]])
        # Keep the pole where it sits relative to the upper bone at rest, so IK picks the same bend.
        pole = f"{spec['pole']}.{side}"
        up = deform[0]
        turn = pose[up].to_3x3() @ bones[up].matrix_local.to_3x3().inverted()
        m = pb[pole].matrix.copy()
        m.translation = pose[up].translation + turn @ (bones[pole].head_local - bones[up].head_local)
        pb[pole].matrix = m
        pb[ctl]["ik"] = 1.0
        changed = [ctl, pole]
        _update(context, rig)
    else:
        for fk, d in zip(spec["fk"], deform):  # FK controls rest exactly on their deform bones
            n = f"{fk}.{side}"
            pb[n].matrix = pose[d]
            _update(context)
            changed.append(n)
        pb[ctl]["ik"] = 0.0
        if limb == "arm" and f"mch_clavicle_auto.{side}" in pb:
            # The automatic shoulder reads the FK arm differently from the IK one, so the shoulder
            # settles a little elsewhere: follow the IK chain (which still solves to the hand from
            # wherever the shoulder is) until the hand stays put.
            _update(context, rig)
            for _ in range(12):
                for fk, mch in zip(spec["fk"][:2], ("mch_upperarm_ik", "mch_forearm_ik")):
                    pb[f"{fk}.{side}"].matrix = pb[f"{mch}.{side}"].matrix.copy()
                    _update(context)
                pb[f"{spec['fk'][2]}.{side}"].matrix = pose[deform[2]]
                _update(context, rig)
                if (pb[deform[2]].matrix.translation - pose[deform[2]].translation).length < 1e-7:
                    break
    _update(context, rig)
    _key(context, rig, changed, ctl, "ik", old)
    _show(rig, limb, to_ik)


def switch_space(context, rig, ctl, value):
    """Make control `ctl` follow another space while it stays exactly where it is."""
    pb = rig.pose.bones[ctl]
    if _keying(context, rig, ctl, "space"):
        _hold_before(context, rig, [ctl])
    _update(context)
    m = pb.matrix.copy()
    old = pb["space"]
    pb["space"] = int(value)
    _update(context, rig)
    # Setting the control can move what it hangs from (an FK arm moves the automatic shoulder it
    # rides on): set it again until it holds.
    for _ in range(6):
        pb.matrix = m
        _update(context, rig)
        if all(abs(a - b) < 1e-7 for ra, rb in zip(pb.matrix, m) for a, b in zip(ra, rb)):
            break
    _key(context, rig, [ctl], ctl, "space", old)


def is_ik(rig, limb, side):
    p = rig.pose.bones.get(f"{LIMBS[limb]['ctl']}.{side}")
    return p is not None and p.get("ik", 0.0) >= 0.5


def snap_module(context, rig, mod_or_key, to_ik):
    """Switch any custom rig module between FK and IK without jumping."""
    from . import modules
    m = mod_or_key if isinstance(mod_or_key, dict) else modules.find_module(rig, mod_or_key)
    if m is None:
        return False
    ctl = modules.primary_control(rig, m)
    old = rig.pose.bones[ctl].get("ik", 1.0) if (ctl and ctl in rig.pose.bones) else (0.0 if to_ik else 1.0)
    ok = modules.snap_module(context, rig, m, to_ik)
    if ok and ctl and ctl in rig.pose.bones:
        changed = [n for n in rig.pose.bones.keys() if rig.data.bones[n].get(modules.MOD_TAG) == modules.mod_key(m)
                   and n.startswith("c_")]
        _key(context, rig, changed, ctl, "ik", old)
    return ok


def is_module_ik(rig, mod_or_key):
    from . import modules
    return modules.is_module_ik(rig, mod_or_key)
