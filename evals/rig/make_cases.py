"""Write the rig suite's cases.jsonl and hidden.jsonl from the character list below.

Every character gets the same checks: it rigs, each test pose has no tears, every vertex is
weighted, the controls hold, the export round-trips. Characters whose true joints are known (posed
variants, artist rigs) also check joint placement; artist rigs check weights against the artist's.
The pass lines are calibrated against renders (see README.md); change them here, never in run.py.

    python evals/rig/make_cases.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# name: (source under RIGIFIER_TESTDATA, artist rig?, hidden?, joint lines (mean, worst) or None)
VARIANT = (0.01, 0.03)  # T or A pose, legs apart
HARD = (0.015, 0.04)  # arms down, legs together
ARTIST = (0.03, 0.06)  # another rigger's idea of a joint, on a mesh shaped by their rig
CHARACTERS = {
    "female_blockout": ("fixtures/female_blockout.blend", False, False, None),
    "female_realistic": ("fixtures/female_realistic.blend", False, False, None),
    "female_stylized": ("fixtures/female_stylized.blend", False, False, None),
    "generated_tnc": ("fixtures/generated_tnc.blend", False, False, None),
    "goblin": ("fixtures/goblin.blend", False, False, None),
    "male_blockout": ("fixtures/male_blockout.blend", False, False, None),
    "male_realistic": ("fixtures/male_realistic.blend", False, False, None),
    "male_realistic_arms_down": ("fixtures/male_realistic_arms_down.blend", False, False, HARD),
    "male_realistic_backwards": ("fixtures/male_realistic_backwards.blend", False, False, None),
    "male_realistic_legs_together": ("fixtures/male_realistic_legs_together.blend", False, False, HARD),
    "male_realistic_tiny": ("fixtures/male_realistic_tiny.blend", False, False, None),  # made before variants kept joints
    "male_realistic_tpose": ("fixtures/male_realistic_tpose.blend", False, False, VARIANT),
    "male_stylized": ("fixtures/male_stylized.blend", False, False, None),
    "male_stylized_arms_down": ("fixtures/male_stylized_arms_down.blend", False, False, HARD),
    "male_stylized_backwards": ("fixtures/male_stylized_backwards.blend", False, False, None),
    "male_stylized_legs_together": ("fixtures/male_stylized_legs_together.blend", False, False, HARD),
    "male_stylized_tiny": ("fixtures/male_stylized_tiny.blend", False, False, None),
    "male_stylized_tpose": ("fixtures/male_stylized_tpose.blend", False, False, VARIANT),
    "rain": ("artists/rain_v3/x/Rain v3.3/rain_v3.2.blend", True, False, ARTIST),
    "cesium_man": ("yardstick/CesiumMan.glb", True, False, ARTIST),
    "brain_stem": ("yardstick/BrainStem.glb", True, False, None),  # a robot: no joint names to map
    "q_knight_golden_female": ("artists/q_knight_golden_female/model.glb", True, False, ARTIST),
    "q_knight_male": ("artists/q_knight_male/model.glb", True, False, ARTIST),
    "q_soldier_male": ("artists/q_soldier_male/model.glb", True, False, ARTIST),
    "q_casual_female": ("artists/q_casual_female/model.glb", True, False, ARTIST),
    "q_lis": ("artists/q_lis/model.glb", True, False, ARTIST),
    "q_sam": ("artists/q_sam/model.glb", True, False, ARTIST),
    "q_shaun": ("artists/q_shaun/model.glb", True, False, ARTIST),
    "q_cyberpunk": ("artists/q_cyberpunk/model.glb", True, False, ARTIST),
    "q_modular_soldier": ("artists/q_modular_soldier/model.glb", True, False, ARTIST),
    "pm_zombie": ("artists/pm_zombie/model.glb", True, False, ARTIST),
    "kenney_female_a": ("artists/kenney_female_a/model.glb", True, False, ARTIST),
    # Held out: the climb never sees these.
    "male_stylized_bighead": ("fixtures/male_stylized_bighead.blend", False, True, None),
    "goblin_bighead": ("fixtures/goblin_bighead.blend", False, True, None),
    "kaykit_knight": ("artists/kaykit_knight/model.glb", True, True, ARTIST),
    "q_matt": ("artists/q_matt/model.glb", True, True, ARTIST),
    "kenney_male_c": ("artists/kenney_male_c/model.glb", True, True, ARTIST),
    "q_soldier_female": ("artists/q_soldier_female/model.glb", True, True, ARTIST),
    "q_zombie_male": ("artists/q_zombie_male/model.glb", True, True, ARTIST),
    "rigged_figure": ("yardstick/RiggedFigure.glb", True, True, ARTIST),
}
# Kits that attach every weapon and shield at once keep one loadout, as a user would.
PROPS = {"q_lis": ["Shoulder", "Pistol"], "q_sam": ["Knife"], "q_shaun": ["WoodenBat_Barbed"], "q_matt": ["Rifle"],
         "kaykit_knight": ["1H_Sword", "Round_Shield", "Knight_Helmet", "Knight_Cape"]}
POSES = ("arms_up", "reach", "squat", "twist")
# A pose passes with no tear longer than 1% of height (always visible: a wrist, a sleeve, hair
# blowing out) and at most 20 between 0.4% and 1% (a few hide in folds; a cluster makes a crease).
MAX_BIG_TEARS, MAX_TEARS = 0, 20
ARTIST_WEIGHTS = {"min_match": 0.7, "max_bleed": 0.2}


def cases():
    visible, hidden = [], []
    for name, (source, artist, held, joints) in CHARACTERS.items():
        base = {"character": name, "source": source, **({"artist": True} if artist else {}),
                **({"props": PROPS[name]} if name in PROPS else {})}
        rows = [{"id": f"{name}/rigs", **base, "check": "rigs"}]
        rows += [{"id": f"{name}/{p}", **base, "check": "pose", "pose": p, "max_big_tears": MAX_BIG_TEARS,
                  "max_tears": MAX_TEARS} for p in POSES]
        rows += [{"id": f"{name}/{c}", **base, "check": c} for c in ("weights", "controls", "export")]
        if joints:
            rows.append({"id": f"{name}/joints", **base, "check": "joints", "max_mean": joints[0], "max_joint": joints[1]})
        if artist:
            rows.append({"id": f"{name}/artist_weights", **base, "check": "artist_weights", **ARTIST_WEIGHTS})
        (hidden if held else visible).extend(rows)
    return visible, hidden


if __name__ == "__main__":
    visible, hidden = cases()
    for fname, rows in (("cases.jsonl", visible), ("hidden.jsonl", hidden)):
        with open(os.path.join(HERE, fname), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    print(len(visible), "visible cases,", len(hidden), "hidden;",
          len({r["character"] for r in visible}), "+", len({r["character"] for r in hidden}), "characters")
