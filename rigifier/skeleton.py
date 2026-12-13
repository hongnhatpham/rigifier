"""The humanoid deform skeleton: which bones exist, how they connect, and their names per engine.

Deform bones carry the skin and are the only bones a game engine sees. Each one stores its role in
a custom property (`rf_role`), so the engine names can be swapped in at export and back after.
"""

from __future__ import annotations

from mathutils import Vector

ROLE = "rf_role"
PINS = tuple(f"{bone}.{side}" for bone in ("thigh", "shin", "foot", "upperarm", "forearm", "hand")
             for side in ("L", "R"))

# Helper bones the rig drives from other bones (constraints, controls.py): they carry skin but get it
# from a rule in skin.py, never from bone heat, and have no controls of their own.
HELPERS = ("forearm_twist", "upperarm_swing", "upperarm_twist",
           "skirt_front_01", "skirt_front_02", "skirt_back_01", "skirt_back_02",
           "skirt_side_01", "skirt_side_02")
SWING = 0.5  # share of the upper arm's swing (not its twist) the shoulder helper takes
SWING_LENGTH = 0.3  # the helper reaches this share of the way down the upper arm


def helper(role) -> bool:
    return str(role).partition(".")[0] in HELPERS

FINGER_BONES = ("thumb", "index", "middle", "ring", "pinky")

# role: (Unreal, Unity, Godot). Unity and Godot follow their humanoid profiles, so the avatar or
# bone map fills itself in; Unreal follows the UE mannequin.
_CENTRE = {
    "root": ("root", "Root", "Root"),
    "pelvis": ("pelvis", "Hips", "Hips"),
    "spine_01": ("spine_01", "Spine", "Spine"),
    "spine_02": ("spine_02", "Chest", "Chest"),
    "spine_03": ("spine_03", "UpperChest", "UpperChest"),
    "neck": ("neck_01", "Neck", "Neck"),
    "head": ("head", "Head", "Head"),
    "jaw": ("jaw", "Jaw", "Jaw"),
    "skirt_front_01": ("skirt_front_01", "SkirtFrontUpper", "SkirtFrontUpper"),
    "skirt_front_02": ("skirt_front_02", "SkirtFrontLower", "SkirtFrontLower"),
    "skirt_back_01": ("skirt_back_01", "SkirtBackUpper", "SkirtBackUpper"),
    "skirt_back_02": ("skirt_back_02", "SkirtBackLower", "SkirtBackLower"),
}
_SIDED = {
    "clavicle": ("clavicle_{s}", "{S}Shoulder", "{S}Shoulder"),
    "upperarm": ("upperarm_{s}", "{S}UpperArm", "{S}UpperArm"),
    "forearm": ("lowerarm_{s}", "{S}LowerArm", "{S}LowerArm"),
    "forearm_twist": ("lowerarm_twist_01_{s}", "{S}LowerArmTwist", "{S}LowerArmTwist"),
    "upperarm_swing": ("upperarm_swing_{s}", "{S}UpperArmSwing", "{S}UpperArmSwing"),
    "upperarm_twist": ("upperarm_twist_01_{s}", "{S}UpperArmTwist", "{S}UpperArmTwist"),
    "skirt_side_01": ("skirt_side_01_{s}", "{S}SkirtSideUpper", "{S}SkirtSideUpper"),
    "skirt_side_02": ("skirt_side_02_{s}", "{S}SkirtSideLower", "{S}SkirtSideLower"),
    "hand": ("hand_{s}", "{S}Hand", "{S}Hand"),
    "thigh": ("thigh_{s}", "{S}UpperLeg", "{S}UpperLeg"),
    "shin": ("calf_{s}", "{S}LowerLeg", "{S}LowerLeg"),
    "foot": ("foot_{s}", "{S}Foot", "{S}Foot"),
    "toe": ("ball_{s}", "{S}Toes", "{S}Toes"),
    "eye": ("eye_{s}", "{S}Eye", "{S}Eye"),
    "eyelid_upper": ("eyelid_upper_{s}", "{S}UpperLid", "{S}UpperLid"),
    "eyelid_lower": ("eyelid_lower_{s}", "{S}LowerLid", "{S}LowerLid"),
    "thumb_01": ("thumb_01_{s}", "{S}ThumbProximal", "{S}ThumbMetacarpal"),
    "thumb_02": ("thumb_02_{s}", "{S}ThumbIntermediate", "{S}ThumbProximal"),
    "thumb_03": ("thumb_03_{s}", "{S}ThumbDistal", "{S}ThumbDistal"),
}
for _f, _u in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Little")):
    for _i, _seg in ((1, "Proximal"), (2, "Intermediate"), (3, "Distal")):
        _SIDED[f"{_f}_0{_i}"] = (f"{_f}_0{_i}_{{s}}", f"{{S}}{_u}{_seg}", f"{{S}}{_u}{_seg}")

ENGINES = ("UNREAL", "UNITY", "GODOT")


def engine_name(role: str, engine: str) -> str:
    """The bone name an engine's humanoid tools recognise for a role like 'upperarm.L'."""
    if role.startswith("part:"):  # extra parts have no engine standard: readable, sided like UE
        name = role[len("part:"):]
        return f"{name[:-2]}_{name[-1].lower()}" if name.endswith((".L", ".R")) else name
    i = ENGINES.index(engine)
    if role in _CENTRE:
        return _CENTRE[role][i]
    if "." in role:
        base, side = role.rsplit(".", 1)
        if base in _SIDED:
            return _SIDED[base][i].format(s=side.lower(), S="Left" if side == "L" else "Right")
    return f"{role[:-2]}_{role[-1].lower()}" if role.endswith((".L", ".R")) else role


# (role, parent, head joint, tail joint, connected, roll target)
# Roll targets say where each bone's local Z axis points, so joints bend about local X.
def bone_table(joints):
    j = joints
    has = lambda k: k in j  # noqa: E731
    rows = [
        ("root", None, "root", None, False, "up"),
        ("pelvis", "root", "hips", "spine1", False, "front"),
        ("spine_01", "pelvis", "spine1", "spine2", True, "front"),
        ("spine_02", "spine_01", "spine2", "spine3", True, "front"),
        ("spine_03", "spine_02", "spine3", "neck", True, "front"),
        ("neck", "spine_03", "neck", "head", True, "front"),
        ("head", "neck", "head", "head_top", True, "front"),
    ]
    if has("jaw"):
        rows.append(("jaw", "head", "jaw", "jaw_end", False, "up"))
    for s in ("L", "R"):
        rows += [
            (f"clavicle.{s}", "spine_03", f"clavicle.{s}", f"shoulder.{s}", False, "up"),
            (f"upperarm.{s}", f"clavicle.{s}", f"shoulder.{s}", f"elbow.{s}", True, "back"),
            (f"forearm.{s}", f"upperarm.{s}", f"elbow.{s}", f"wrist.{s}", True, "back"),
            (f"hand.{s}", f"forearm.{s}", f"wrist.{s}", f"hand_end.{s}", True, "palm"),
            # Twist helper over the wrist half of the forearm: it turns with the hand, and the
            # forearm's skin ramps onto it, so a turned wrist twists the forearm instead of pinching.
            (f"forearm_twist.{s}", f"forearm.{s}", f"forearm_mid.{s}", f"wrist.{s}", False, "back"),
            # Shoulder helper: on the clavicle, it turns part of the way (SWING) toward where the
            # upper arm points, never twisting. Skin between chest and arm blends through it, so an
            # arm raised overhead from hanging (about 150 degrees) never blends two bones that far
            # apart, which pinched the armpit flat.
            (f"upperarm_swing.{s}", f"clavicle.{s}", f"shoulder.{s}", f"swing_end.{s}", False, "back"),
            # Upper-arm twist helper over the shoulder half of the upper arm: it undoes the arm's roll,
            # and the arm's skin ramps from it at the shoulder onto the arm at the elbow, so a rolled
            # arm turns its middle and leaves the deltoid's cap in place.
            (f"upperarm_twist.{s}", f"upperarm.{s}", f"shoulder.{s}", f"upperarm_mid.{s}", False, "back"),
            (f"thigh.{s}", "pelvis", f"hip.{s}", f"knee.{s}", False, "front"),
            (f"shin.{s}", f"thigh.{s}", f"knee.{s}", f"ankle.{s}", True, "front"),
            (f"foot.{s}", f"shin.{s}", f"ankle.{s}", f"ball.{s}", True, "up"),
            (f"toe.{s}", f"foot.{s}", f"ball.{s}", f"toe.{s}", True, "up"),
        ]
        if has(f"eye.{s}"):
            rows.append((f"eye.{s}", "head", f"eye.{s}", f"eye_end.{s}", False, "up"))
        if has(f"eyelid_upper.{s}"):
            rows.append((f"eyelid_upper.{s}", "head", f"eyelid_upper.{s}", f"eyelid_upper_end.{s}", False, "up"))
        if has(f"eyelid_lower.{s}"):
            rows.append((f"eyelid_lower.{s}", "head", f"eyelid_lower.{s}", f"eyelid_lower_end.{s}", False, "up"))
        for f in FINGER_BONES:
            if not has(f"{f}_1.{s}"):
                continue
            for i in (1, 2, 3):
                parent = f"hand.{s}" if i == 1 else f"{f}_0{i - 1}.{s}"
                rows.append((f"{f}_0{i}.{s}", parent, f"{f}_{i}.{s}", f"{f}_{i + 1}.{s}", i > 1, "palm"))
    if has("skirt_front_0"):
        rows += [
            ("skirt_front_01", "pelvis", "skirt_front_0", "skirt_front_1", False, "front"),
            ("skirt_front_02", "skirt_front_01", "skirt_front_1", "skirt_front_2", True, "front"),
        ]
    if has("skirt_back_0"):
        rows += [
            ("skirt_back_01", "pelvis", "skirt_back_0", "skirt_back_1", False, "front"),
            ("skirt_back_02", "skirt_back_01", "skirt_back_1", "skirt_back_2", True, "front"),
        ]
    for s in ("L", "R"):
        if has(f"skirt_side_0.{s}"):
            rows += [
                (f"skirt_side_01.{s}", "pelvis", f"skirt_side_0.{s}", f"skirt_side_1.{s}", False, "front"),
                (f"skirt_side_02.{s}", f"skirt_side_01.{s}", f"skirt_side_1.{s}", f"skirt_side_2.{s}", True, "front"),
            ]
    return rows


def _roll_target(kind, role, joints):
    side = role.rsplit(".", 1)[1] if "." in role else None
    if kind == "front":
        return Vector((0, -1, 0))
    if kind == "back":
        return Vector((0, 1, 0))
    if kind == "up":
        return Vector((0, 0, 1))
    n = joints.get(f"_palm_n.{side}")
    return Vector(n) if n is not None else Vector((0, 0, 1))


def swing_tail(shoulder, elbow):
    """Where the shoulder helper ends: toward the elbow, so its Damped Track starts at rest."""
    return shoulder + SWING_LENGTH * (elbow - shoulder)


def swing_pole(side, shoulder=None, neck=None):
    """The rig-space direction the shoulder helper's swing is measured from: from the top of the
    neck (the head bone's head) out to the shoulder. Half of a turn is ambiguous only for the
    direction opposite where it is measured from: measured from a hanging arm, that lay 13 degrees
    past straight up (an overhead reach) and the helper flipped front to back. Opposite this pole
    lies the neck and head, where no upper arm points; and the nearer the pole to the hanging arm,
    the closer the helper keeps to half of the arm's turn (level out to the side, it lay 30 degrees
    off in an arm raised forward). Without a neck: level, out to the side (opposite: the chest)."""
    out = Vector((1.0 if side == "L" else -1.0, 0.0, 0.0))
    if shoulder is not None and neck is not None:
        v = Vector(shoulder) - Vector(neck)
        if v.length > 1e-9 and v.normalized().dot(out) > 0.2:
            return v.normalized()
    return out


def swing_mid(pole, rest):
    """Unit direction halfway between the pole and the helper's rest direction (the mechanism's tip:
    turned half of the way from the pole to the hanging arm, it lies along the helper at rest)."""
    pole, rest = Vector(pole).normalized(), Vector(rest).normalized()
    m = pole + rest
    return m.normalized() if m.length > 1e-6 else pole


def build_deform(arm, joints, height):
    """Create the deform bones in edit mode on armature data `arm` from detected joints."""
    joints = dict(joints)
    for s in ("L", "R"):
        if f"elbow.{s}" in joints:
            joints[f"forearm_mid.{s}"] = 0.5 * (Vector(joints[f"elbow.{s}"]) + Vector(joints[f"wrist.{s}"]))
            joints[f"upperarm_mid.{s}"] = 0.5 * (Vector(joints[f"shoulder.{s}"]) + Vector(joints[f"elbow.{s}"]))
            joints[f"swing_end.{s}"] = swing_tail(Vector(joints[f"shoulder.{s}"]), Vector(joints[f"elbow.{s}"]))
    eb = arm.edit_bones
    made = {}
    for role, parent, head, tail, connect, roll in bone_table(joints):
        b = eb.new(role)
        b.head = Vector(joints[head])
        if tail is None:  # the root lies flat and points +Y, so its matrix is the identity
            b.tail = b.head + Vector((0, 0.1 * height, 0))
        else:
            b.tail = Vector(joints[tail])
        if (b.tail - b.head).length < 1e-4 * height:
            b.tail = b.head + Vector((0, 0, 0.02 * height))
        z = _roll_target(roll, role, joints)
        b.align_roll(z)
        b["rf_z"] = tuple(z)
        b.use_deform = True
        b[ROLE] = role
        if parent:
            b.parent = made[parent]
            b.use_connect = connect and (made[parent].tail - b.head).length < 1e-5 * height
        made[role] = b
    for s in ("L", "R"):  # the foot roll pivots on the heel, which no bone reaches
        if f"heel.{s}" in joints:
            made[f"foot.{s}"]["rf_heel"] = tuple(float(c) for c in joints[f"heel.{s}"])
    return made
