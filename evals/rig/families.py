"""Which bone of an artist's rig is which joint, from the bones' names alone: plain Python, so it is
tested without Blender (`python evals/rig/test_families.py`).

    family(names) -> {"shoulder.L": bone name, ...} or None

Joints are the ones with one right answer (shoulder, elbow, wrist, hip, knee, ankle, each side; neck
and head placement are conventions). A name may be "@child:BONE": that bone's first child's head.
The families the key has always read come first and answer exactly as before; then common naming
conventions (Mixamo without its prefix, VRM/VRoid, Unreal, Rigify's ORG- bones, dotted or spaced
English); then, only when none of them matches, a reading of each name's words that refuses
whatever is ambiguous.
"""

import re

# The families the key read first (to key 18), unchanged: every answer they give stays as it was.
def _known(names):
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


# Further conventions (key 18), tried after the old families. Same shape as NAMED.
CONVENTIONS = [
    ("LeftForeArm", ("Left", "Right"), {"shoulder": "{S}Arm", "elbow": "{S}ForeArm", "wrist": "{S}Hand",
                                         "hip": "{S}UpLeg", "knee": "{S}Leg", "ankle": "{S}Foot"}),  # Mixamo, no prefix
    ("J_Bip_L_UpperArm", ("L", "R"), {"shoulder": "J_Bip_{S}_UpperArm", "elbow": "J_Bip_{S}_LowerArm",
                                      "wrist": "J_Bip_{S}_Hand", "hip": "J_Bip_{S}_UpperLeg", "knee": "J_Bip_{S}_LowerLeg",
                                      "ankle": "J_Bip_{S}_Foot"}),  # VRM / VRoid
    ("lowerarm_l", ("l", "r"), {"shoulder": "upperarm_{S}", "elbow": "lowerarm_{S}", "wrist": "hand_{S}",
                                "hip": "thigh_{S}", "knee": "calf_{S}", "ankle": "foot_{S}"}),  # Unreal
    ("ORG-upper_arm.L", ("L", "R"), {"shoulder": "ORG-upper_arm.{S}", "elbow": "ORG-forearm.{S}", "wrist": "ORG-hand.{S}",
                                     "hip": "ORG-thigh.{S}", "knee": "ORG-shin.{S}", "ankle": "ORG-foot.{S}"}),  # Rigify ORG
    ("UpperArm.L", ("L", "R"), {"shoulder": "UpperArm.{S}", "elbow": "LowerArm.{S}", "wrist": ["Hand.{S}", "Fist.{S}"],
                                "hip": "UpperLeg.{S}", "knee": "LowerLeg.{S}", "ankle": "Foot.{S}"}),  # dotted English
    ("Upper Arm.L", ("L", "R"), {"shoulder": "Upper Arm.{S}", "elbow": "Lower Arm.{S}", "wrist": ["Hand.{S}", "Fist.{S}"],
                                 "hip": "Upper Leg.{S}", "knee": "Lower Leg.{S}", "ankle": "Foot.{S}"}),  # spaced English
]


def _named(names, table):
    for probe, sides, joints in table:  # each rig's own words for its joints ({S}: its side token)
        if probe in names:
            out = {}
            for s, tok in zip("LR", sides):
                for j, cands in joints.items():
                    cands = [cands] if isinstance(cands, str) else cands
                    c = next((c.format(S=tok) for c in cands if c.startswith("@child:") or c.format(S=tok) in names), None)
                    if c:
                        out[f"{j}.{s}"] = c
            return out
    return None


# Reading a name's words: "J_Bip_L_UpperArm" -> j bip l upper arm; "upperarm_l" -> upper arm l.
COMPOUNDS = {"upperarm": ("upper", "arm"), "lowerarm": ("lower", "arm"), "uparm": ("up", "arm"),
             "upperleg": ("upper", "leg"), "lowerleg": ("lower", "leg"), "upleg": ("up", "leg"),
             "arms": ("arm",), "legs": ("leg",), "forearm": ("forearm",)}
SIDES = {"l": "L", "left": "L", "r": "R", "right": "R"}
# A bone with any of these words is not the joint's bone: twist and helper bones, controls,
# mechanism, ends, sockets, fingers.
NOT_A_JOINT = {"twist", "roll", "helper", "help", "ik", "fk", "pole", "target", "ctrl", "control", "mch", "tweak",
               "end", "tip", "nub", "null", "socket", "slot", "parent", "offset", "corrective", "fix", "aux", "space",
               "thumb", "index", "middle", "ring", "pinky", "finger", "palm", "toe", "ball", "elbow", "knee", "shoulder",
               "clavicle", "mid"}
PARTS = {  # joint -> word sets, any of which names its bone
    "shoulder": [{"upper", "arm"}, {"humerus"}, {"up", "arm"}],
    "elbow": [{"lower", "arm"}, {"forearm"}, {"fore", "arm"}],
    "wrist": [{"hand"}, {"fist"}, {"wrist"}],
    "hip": [{"upper", "leg"}, {"up", "leg"}, {"thigh"}],
    "knee": [{"lower", "leg"}, {"calf"}, {"shin"}],
    "ankle": [{"foot"}],
}


def words(name):
    out = []
    for w in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", name):
        out += COMPOUNDS.get(w.lower(), (w.lower(),))
    return out


def by_words(names):
    """Each joint's bone from the words of its name, or None when any joint is ambiguous (two
    bones claim it, or one bone claims two joints) or a shoulder or hip is missing."""
    got = {}
    for n in sorted(names):
        w = words(n)
        sides = {SIDES[x] for x in w if x in SIDES}
        if len(sides) != 1 or NOT_A_JOINT & set(w):
            continue
        ws = set(w)
        parts = [j for j, alts in PARTS.items() if any(a <= ws for a in alts)]
        if not parts:
            continue
        if len(parts) > 1:
            return None
        got.setdefault(f"{parts[0]}.{sides.pop()}", []).append(n)
    if any(len(v) > 1 for v in got.values()):
        return None
    if not all(f"{j}.{s}" in got for j in ("shoulder", "hip") for s in "LR"):
        return None
    return {k: v[0] for k, v in got.items()}


def family(names):
    """{joint: bone} for a rig's bone names, or None when the rig is not one the key can answer."""
    names = set(names)
    old = _known(names)
    if old is not None:
        return old
    # A leg with a middle segment (the Quaternius mechs' MidLeg) has no human knee to answer.
    if any({"mid", "leg"} <= set(words(n)) or {"middle", "leg"} <= set(words(n)) for n in names):
        return None
    return _named(names, CONVENTIONS) or by_words(names)
