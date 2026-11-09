"""Checks families.family on bone-name sets of each convention, the word reading and its refusals.

    python evals/rig/test_families.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from families import family  # noqa: E402

JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


def rig(_, sides=("L", "R"), parts=None, extra=()):
    """Bone names from a pattern per joint ({S}: the side token), plus extra bones."""
    return [p.format(S=s) for p in parts.values() for s in sides] + list(extra)


def expect(names, want, label):
    got = family(names)
    assert got == want, f"{label}: got {got}, want {want}"
    print("ok", label)


def full(parts, sides):
    return {f"{j}.{s}": parts[j].format(S=t) for j in JOINTS for s, t in zip("LR", sides)}


CASES = {
    "Mixamo without prefix": (("Left", "Right"), {"shoulder": "{S}Arm", "elbow": "{S}ForeArm", "wrist": "{S}Hand",
                                                   "hip": "{S}UpLeg", "knee": "{S}Leg", "ankle": "{S}Foot"}),
    "VRM / VRoid": (("L", "R"), {"shoulder": "J_Bip_{S}_UpperArm", "elbow": "J_Bip_{S}_LowerArm", "wrist": "J_Bip_{S}_Hand",
                                 "hip": "J_Bip_{S}_UpperLeg", "knee": "J_Bip_{S}_LowerLeg", "ankle": "J_Bip_{S}_Foot"}),
    "Unreal": (("l", "r"), {"shoulder": "upperarm_{S}", "elbow": "lowerarm_{S}", "wrist": "hand_{S}",
                            "hip": "thigh_{S}", "knee": "calf_{S}", "ankle": "foot_{S}"}),
    "Rigify ORG": (("L", "R"), {"shoulder": "ORG-upper_arm.{S}", "elbow": "ORG-forearm.{S}", "wrist": "ORG-hand.{S}",
                                "hip": "ORG-thigh.{S}", "knee": "ORG-shin.{S}", "ankle": "ORG-foot.{S}"}),
    "Rigify DEF (an old family)": (("L", "R"), {"shoulder": "DEF-upper_arm.{S}", "elbow": "DEF-forearm.{S}",
                                                "wrist": "DEF-hand.{S}", "hip": "DEF-thigh.{S}", "knee": "DEF-shin.{S}",
                                                "ankle": "DEF-foot.{S}"}),
    "dotted English": (("L", "R"), {"shoulder": "UpperArm.{S}", "elbow": "LowerArm.{S}", "wrist": "Hand.{S}",
                                    "hip": "UpperLeg.{S}", "knee": "LowerLeg.{S}", "ankle": "Foot.{S}"}),
    "spaced English": (("L", "R"), {"shoulder": "Upper Arm.{S}", "elbow": "Lower Arm.{S}", "wrist": "Hand.{S}",
                                    "hip": "Upper Leg.{S}", "knee": "Lower Leg.{S}", "ankle": "Foot.{S}"}),
    # The word reading (no family matches these):
    "words: Bip-style": (("L", "R"), {"shoulder": "Bip01 {S} UpperArm", "elbow": "Bip01 {S} Forearm", "wrist": "Bip01 {S} Hand",
                                      "hip": "Bip01 {S} Thigh", "knee": "Bip01 {S} Calf", "ankle": "Bip01 {S} Foot"}),
    "words: anatomical": (("left", "right"), {"shoulder": "humerus_{S}", "elbow": "forearm_{S}", "wrist": "wrist_{S}",
                                              "hip": "thigh_{S}", "knee": "shin_{S}", "ankle": "foot_{S}"}),
    "words: arm_upper": (("L", "R"), {"shoulder": "arm_upper_{S}", "elbow": "arm_lower_{S}", "wrist": "fist_{S}",
                                      "hip": "legs_upper_{S}", "knee": "legs_lower_{S}", "ankle": "foot_{S}"}),
}

for label, (sides, parts) in CASES.items():
    torso = ["Hips", "Spine", "Chest", "Neck", "Head"]
    expect(rig(None, sides, parts, torso), full(parts, sides), label)

# Fist instead of Hand in the dotted family.
fist = dict(CASES["dotted English"][1], wrist="Fist.{S}")
expect(rig(None, ("L", "R"), fist), full(fist, ("L", "R")), "dotted English with Fist")

# Twist, helper and control bones beside the real ones are ignored by the word reading.
p = CASES["words: Bip-style"][1]
expect(rig(None, ("L", "R"), p, ["Bip01 L UpperArmTwist", "Bip01 R Forearm Twist", "hand_ik.L", "Bip01 L Finger0"]),
       full(p, ("L", "R")), "words ignore twist, IK and finger bones")

# Refusals.
assert family(rig(None, ("L", "R"), p, ["Bip01 L Wrist"])) is None, "two bones for one wrist must refuse"
print("ok words refuse two bones for one joint")
assert family(["UpperArm_L", "UpperArm_R", "Thigh_L", "Thigh_R", "UpperArmThigh_L"]) is None
print("ok words refuse one bone naming two joints")
assert family(["Arm_L", "Arm_R", "Leg_L", "Leg_R"]) is None, "bare Arm and Leg name no joint"
print("ok words refuse bare Arm and Leg")
assert family(["UpperArm", "LowerArm", "Thigh", "Calf"]) is None, "no side"
print("ok words refuse names without a side")
assert family([f"Node_{i}" for i in range(20)]) is None
print("ok numbered nodes have no answer")
mech = rig(None, ("L", "R"), CASES["dotted English"][1], ["MidLeg.L", "MidLeg.R", "FootBack.L", "FootBack.R"])
assert family(mech) is None, "a leg with a middle segment has no human knee"
print("ok a three-segment leg refuses")
print("all family checks pass")
