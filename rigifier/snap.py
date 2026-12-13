"""Switch IK/FK and spaces without the pose jumping.

Each switch reads where the deform bones are now, flips the property, and puts the controls back
so the deform bones land where they were.
"""

from __future__ import annotations

from . import motion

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
    curves = (fc for layer in act.layers for st in layer.strips for bag in st.channelbags
              if bag.slot_handle == ad.action_slot_handle for fc in bag.fcurves)
    return next((fc for fc in curves if fc.data_path == path), None)


def _keying(context, rig, prop_owner, prop):
    """Switches are keyed when auto-key is on or the switch is already animated."""
    path = f'pose.bones["{prop_owner}"]["{prop}"]'
    return context.scene.tool_settings.use_keyframe_insert_auto or _fcurve(rig, path) is not None


def _key_controls(rig, names, frame):
    for n in names:
        p = rig.pose.bones[n]
        for path in ("location", motion.rotation_path(p), "scale"):
            p.keyframe_insert(path, frame=frame)


def _before_switch(context, rig, owner, prop):
    if _keying(context, rig, owner, prop):
        return motion.capture_pose(rig, controls_only=True)


def _hold_before(context, rig, before, names, owner, extras):
    """Sample the previous frame without discarding unkeyed edits on the current one."""
    scene = context.scene
    frame, sub = scene.frame_current, scene.frame_subframe
    current = motion.capture_pose(rig, controls_only=True)
    try:
        motion.restore_pose(rig, before)
        scene.frame_set(frame - 1, subframe=sub)
        _key_controls(rig, names, frame + sub - 1)
        for prop in extras:
            rig.pose.bones[owner].keyframe_insert(f'["{prop}"]', frame=frame + sub - 1)
    finally:
        scene.frame_set(frame, subframe=sub)
        motion.restore_pose(rig, current)
        _update(context, rig)


def _key(context, rig, names, prop_owner, prop, old_value, before=None, extras=()):
    """Step the switch and key the controls it moves."""
    path = f'pose.bones["{prop_owner}"]["{prop}"]'
    if before is None and not _keying(context, rig, prop_owner, prop):
        return
    if before is not None and names:
        _hold_before(context, rig, before, names, prop_owner, extras)
    frame = context.scene.frame_current + context.scene.frame_subframe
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
    _key_controls(rig, names, frame)
    for name in extras:
        owner.keyframe_insert(f'["{name}"]', frame=frame)
    _update(context, rig)


def _show(rig, limb, to_ik):
    """Show the controls the limb now uses (switching one side must not hide its handles)."""
    cols = rig.data.collections
    name = ("Arm " if limb == "arm" else "Leg ") + ("IK" if to_ik else "FK")
    if name in cols:
        cols[name].is_visible = True


def _match_shoulder(context, rig, side, target, fk=None):
    """Keep the automatic shoulder in place as its elbow reference switches chains."""
    from mathutils import Matrix, Quaternion, Vector

    pb = rig.pose.bones
    control = pb[f"c_clavicle.{side}"]
    auto = pb[f"mch_clavicle_auto.{side}"]
    location, rotation, scale = control.matrix.decompose()

    def error():
        q = auto.matrix.to_quaternion().rotation_difference(target)
        return Vector((q.x, q.y, q.z)) * (2 if q.w >= 0 else -2)

    def set_rotation(q):
        control.matrix = Matrix.LocRotScale(location, q, scale)
        _update(context, rig)
        if fk is not None:
            pb[f"c_upperarm_fk.{side}"].matrix = fk
            _update(context, rig)
        return error()

    # The follow driver fades as the artist turns the clavicle. Its slope changes at both ends.
    best = error().length, rotation
    if best[0] < 1e-6 or all(control.lock_rotation):
        return False
    neutral = rotation @ control.matrix_basis.to_quaternion().inverted()
    for q in (rotation, target, neutral):
        if best[0] < 1e-6:
            break
        residual = set_rotation(q)
        for _ in range(8):
            if residual.length < best[0]:
                best = residual.length, q
            if best[0] < 1e-6:
                break
            step = .0004
            axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            slopes = [(set_rotation(q @ Quaternion(a, step)) - residual) / step for a in axes]
            shift = Matrix(slopes).transposed().inverted_safe() @ -residual
            if shift.length > .24:
                shift = shift.normalized() * .24
            candidate = q @ Quaternion(shift)
            change = set_rotation(candidate)
            if change.length > residual.length:
                candidate = q @ Quaternion(.5 * shift)
                change = set_rotation(candidate)
            q, residual = candidate, change
    set_rotation(best[1])
    return best[1] != rotation


def snap_limb(context, rig, limb, side, to_ik):
    """Switch one arm or leg between FK and IK, matching the pose it has now."""
    spec = LIMBS[limb]
    pb, bones = rig.pose.bones, rig.data.bones
    deform = [f"{d}.{side}" for d in spec["deform"]]
    upper, _, end = deform
    ctl = f"{spec['ctl']}.{side}"
    if ctl not in pb:
        return
    _update(context)
    before = _before_switch(context, rig, ctl, "ik")
    pose = {n: pb[n].matrix.copy() for n in deform}
    old = pb[ctl]["ik"]
    clavicle = f"c_clavicle.{side}"
    auto = pb.get(f"mch_clavicle_auto.{side}") if limb == "arm" else None
    shoulder = auto.matrix.to_quaternion() if auto and pb[clavicle].get("follow") else None
    changed = []
    extras = ()

    def match():
        if shoulder is not None:
            moved = _match_shoulder(context, rig, side, shoulder, None if to_ik else pose[upper])
            if moved and clavicle not in changed:
                changed.append(clavicle)

    if to_ik:
        # At full reach many pole and target positions give the same pose. Keep an exact match.
        pb[ctl]["ik"] = 1.0
        _update(context, rig)
        match()
        pole = f"{spec['pole']}.{side}"
        changed.extend((ctl, pole))
        if any((pb[n].matrix.col[i] - pose[n].col[i]).length > 1e-5 for n in deform for i in range(4)):
            if limb == "leg":
                extras = ("roll", "bank")
                pb[ctl]["roll"] = pb[ctl]["bank"] = 0.0
            pb[ctl].matrix = _keep_offset(rig, ctl, end, pose[end])
            _update(context, rig)
            turn = pose[upper].to_3x3() @ bones[upper].matrix_local.to_3x3().inverted()
            m = pb[pole].matrix.copy()
            m.translation = pose[upper].translation + turn @ (bones[pole].head_local - bones[upper].head_local)
            pb[pole].matrix = m
            _update(context, rig)
            match()
    else:
        pb[ctl]["ik"] = 0.0
        _update(context, rig)
        for fk, bone in zip(spec["fk"], deform):
            name = f"{fk}.{side}"
            pb[name].matrix = pose[bone]
            _update(context, rig)
            if bone == upper:
                match()
            changed.append(name)
    _key(context, rig, changed, ctl, "ik", old, before, extras)
    _show(rig, limb, to_ik)


def switch_space(context, rig, ctl, value):
    """Make control `ctl` follow another space while it stays exactly where it is."""
    pb = rig.pose.bones[ctl]
    before = _before_switch(context, rig, ctl, "space")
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
    _key(context, rig, [ctl], ctl, "space", old, before)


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
