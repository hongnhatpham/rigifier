"""Write the rig suite's cases.jsonl (and, on the lead's machine, hidden.jsonl).

Every character gets the same checks: it rigs, each test pose is reached with no tears, gaps or
bent rigid pieces, every vertex is weighted, the controls hold, the export round-trips.
Characters whose true joints are known (posed variants, artist rigs) also check joint placement;
artist rigs check weights against the artist's. The pass lines were calibrated against renders
(see README.md); change them here, never in run.py.

The held-out characters are not listed here: the lead keeps them in a folder only on the HP
(RIG_LEAD, with hidden_characters.json and their files), so the climb never sees them.

    python evals/rig/make_cases.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LEAD = os.environ.get("RIG_LEAD", r"C:\Users\hong\rigifier-lead")

# Joint lines (mean, worst) as a share of height.
LINES = {
    "VARIANT": (0.01, 0.03),  # T or A pose, legs apart
    "HARD": (0.015, 0.04),  # arms down, legs together
    # Another rigger's idea of a joint: only a gross error fails (Hong, 2026-11-05: clean means no
    # visible defect; where an artist puts an elbow along the arm is a habit, judged by the skin).
    "ARTIST": (1.0, 0.06),
}
# name: (source under RIGIFIER_TESTDATA, artist rig?, joint lines or None, props to keep or None)
CHARACTERS = {
    "female_blockout": ("fixtures/female_blockout.blend", False, None, None),
    "female_stylized": ("fixtures/female_stylized.blend", False, None, None),
    "generated_tnc": ("fixtures/generated_tnc.blend", False, None, None),
    "goblin": ("fixtures/goblin.blend", False, None, None),
    "male_blockout": ("fixtures/male_blockout.blend", False, None, None),
    "male_realistic": ("fixtures/male_realistic.blend", False, None, None),
    "female_blockout_arms_down": ("fixtures/female_blockout_arms_down.blend", False, "HARD", None),
    "male_realistic_arms_down": ("fixtures/male_realistic_arms_down.blend", False, "HARD", None),
    "male_realistic_backwards": ("fixtures/male_realistic_backwards.blend", False, "VARIANT", None),
    "male_realistic_legs_together": ("fixtures/male_realistic_legs_together.blend", False, "HARD", None),
    "male_realistic_tiny": ("fixtures/male_realistic_tiny.blend", False, None, None),  # made before variants kept joints
    "male_realistic_tpose": ("fixtures/male_realistic_tpose.blend", False, "VARIANT", None),
    "male_stylized": ("fixtures/male_stylized.blend", False, None, None),
    "male_stylized_arms_down": ("fixtures/male_stylized_arms_down.blend", False, "HARD", None),
    "male_stylized_backwards": ("fixtures/male_stylized_backwards.blend", False, "VARIANT", None),
    "male_stylized_legs_together": ("fixtures/male_stylized_legs_together.blend", False, "HARD", None),
    "male_stylized_tiny": ("fixtures/male_stylized_tiny.blend", False, None, None),
    "male_stylized_tpose": ("fixtures/male_stylized_tpose.blend", False, "VARIANT", None),
    "rain": ("artists/rain_v3/x/Rain v3.3/rain_v3.2.blend", True, "ARTIST", None),
    # Hong's own character builds (added 2026-11-11, key repin): no artist rig, so no joint answer.
    "tnc_bk": ("tnc/tnc_bk.blend", False, None, None),
    "tnc_full": ("tnc/tnc_full.blend", False, None, None),
    "tnc_gen": ("tnc/tnc_gen.blend", False, None, None),
    "tnc_solo": ("tnc/tnc_solo.blend", False, None, None),
    "cesium_man": ("yardstick/CesiumMan.glb", True, "ARTIST", None),
    "brain_stem": ("yardstick/BrainStem.glb", True, None, None),  # a robot: no joint names to map
    "q_knight_golden_female": ("artists/q_knight_golden_female/model.glb", True, "ARTIST", None),
    "q_knight_male": ("artists/q_knight_male/model.glb", True, "ARTIST", None),
    "q_soldier_male": ("artists/q_soldier_male/model.glb", True, "ARTIST", None),
    "q_casual_female": ("artists/q_casual_female/model.glb", True, "ARTIST", None),
    # Kits that attach every weapon at once keep one loadout, as a user would.
    "q_lis": ("artists/q_lis/model.glb", True, "ARTIST", ["Shoulder", "Pistol"]),
    "q_sam": ("artists/q_sam/model.glb", True, "ARTIST", ["Knife"]),
    "q_shaun": ("artists/q_shaun/model.glb", True, "ARTIST", ["WoodenBat_Barbed"]),
    "q_cyberpunk": ("artists/q_cyberpunk/model.glb", True, "ARTIST", None),
    "q_modular_soldier": ("artists/q_modular_soldier/model.glb", True, "ARTIST", None),
    "pm_zombie": ("artists/pm_zombie/model.glb", True, "ARTIST", None),
    "kenney_female_a": ("artists/kenney_female_a/model.glb", True, "ARTIST", None),
    # Added 2026-11-05, new families (CC0 unless noted). Quaternius Animated Mech Pack: mechs of rigid
    # plates. George and Leela have three-segment legs (no joint answer); Mike and Stan have human
    # legs and dotted names, read since key 18 (their answer only checks they face front: no joint line).
    "q_mech_george": ("new/q_mech_george.blend", True, None, None),
    "q_mech_leela": ("new/q_mech_leela.blend", True, None, None),
    "q_mech_mike": ("new/q_mech_mike.blend", True, None, None),
    "q_mech_stan": ("new/q_mech_stan.blend", True, None, None),
    # Blender Studio, Sprite Fright (CC-BY, Blender Foundation, studio.blender.org): production rigs.
    "bs_phil": ("new/bs_phil.blend", True, "ARTIST", None),
    "bs_victoria": ("new/bs_victoria.blend", True, "ARTIST", None),
    # OpenGameArt, CC0: Exotrooper (nublet), Grapple Girl (Quandtum), Knight rigged mid poly
    # (crownjoshua, armour as separate objects), Very Low Poly Human (Clint Bellanger).
    "oga_exotrooper": ("new/oga_exotrooper.blend", True, "ARTIST", None),
    "oga_grapple_girl": ("new/oga_grapple_girl.blend", True, "ARTIST", None),
    "oga_knight_mid": ("new/oga_knight_mid.blend", True, "ARTIST", None),
    "oga_very_low_poly": ("new/oga_very_low_poly.blend", True, "ARTIST", None),
    # KayKit Character Pack: Skeletons (Kay Lousberg, CC0): a thin-limbed skeleton mini, bones as
    # separate pieces under a big skull. Added 2026-11-09 from the held-out set, whose skeletons
    # lost poses when the minis' joint rules landed and no visible body showed why.
    "kk_skeleton_warrior": ("new/kk_skeleton_warrior.glb", True, "ARTIST", None),
    # Same pack: the rogue, whose knee pieces (thigh-bone end and knee ball, apart from the shin) climb
    # 15 was shown to fix a lag; moved from the held-out set 2026-11-09. Its shoulders sit 10% of
    # height off, a class no other visible character shows.
    "kk_skeleton_rogue": ("new/kk_skeleton_rogue.glb", True, "ARTIST", None),
    # OpenGameArt, CC0: Bartender (CDmir and TinyWorlds), a low-poly villager woman in a floor-length
    # gown, arms angled down, forearms and hands as their own pieces. Added 2026-11-09 from the
    # held-out set, after climb 13 was shown its build.
    "oga_bartender": ("new/oga_bartender.blend", True, "ARTIST", None),
    # Added 2026-11-08, chibi game characters with props. KayKit Character Pack: Adventurers 1.0 (Kay
    # Lousberg, CC0), which attaches every weapon at once: one loadout each. Barbarian: one-handed axe,
    # round shield, hat, cape. Mage: two-handed staff, hat, cape. Rogue: knife and cape; hooded: one-handed
    # crossbow and cape (the hood is part of its head).
    "kk_barbarian": ("artists/kk_barbarian/model.glb", True, "ARTIST",
                     ["1H_Axe", "Barbarian_Round_Shield", "Barbarian_Hat", "Barbarian_Cape"]),
    "kk_mage": ("artists/kk_mage/model.glb", True, "ARTIST", ["2H_Staff", "Mage_Hat", "Mage_Cape"]),
    "kk_rogue": ("artists/kk_rogue/model.glb", True, "ARTIST", ["Knife", "Rogue_Cape"]),
    "kk_rogue_hooded": ("artists/kk_rogue_hooded/model.glb", True, "ARTIST", ["1H_Crossbow", "Rogue_Cape"]),
    # Kenney Mini Characters 2.0 (kenney.nl, CC0): no props; the answer has shoulders and hips only.
    "kenney_male_a": ("artists/kenney_male_a/model.glb", True, "ARTIST", None),
    "kenney_female_b": ("artists/kenney_female_b/model.glb", True, "ARTIST", None),
    "kenney_male_e": ("artists/kenney_male_e/model.glb", True, "ARTIST", None),
}
# Posed copies of artist-rigged characters (added 2026-11-09, key 18): the held-out set fails mostly
# on arms hanging or in an A pose, and the visible set was mostly T poses. Each copy is posed with the
# artist's own rig and weights, upper arms turned to DEGREES below level (from a T pose to 45 and 70;
# from an A pose to 70 only), and the pose applied, so its rest mesh is the posed mesh; its answer is
# the posed artist joints. Made by `python tools/dev.py posed` (evals/rig/posed.py) into
# RIGIFIER_TESTDATA/posed/. name: (the character it is a copy of, degrees below level)
# Not kenney_female_a at 70 (dropped 2026-11-10, council 18): a Kenney mini's block arms are longer than
# its legs, so lowered that far they reach the floor beside feet shorter than they are, and nothing
# tells them from legs. Not a body anyone rigs; its 45 degree kind stays (kenney_male_a_arms45).
POSED = {
    "q_casual_female_arms45": ("q_casual_female", 45),
    "q_casual_female_arms70": ("q_casual_female", 70),
    "q_knight_male_arms70": ("q_knight_male", 70),
    "q_soldier_male_arms45": ("q_soldier_male", 45),
    "kk_barbarian_arms45": ("kk_barbarian", 45),
    "kk_mage_arms70": ("kk_mage", 70),
    "kk_skeleton_warrior_arms70": ("kk_skeleton_warrior", 70),
    "kk_skeleton_rogue_arms45": ("kk_skeleton_rogue", 45),
    "kenney_male_a_arms45": ("kenney_male_a", 45),
    "cesium_man_arms70": ("cesium_man", 70),
    "q_knight_golden_female_arms70": ("q_knight_golden_female", 70),
    "oga_knight_mid_arms70": ("oga_knight_mid", 70),
    "oga_bartender_arms70": ("oga_bartender", 70),
    "q_mech_george_arms70": ("q_mech_george", 70),
}
# A dev fixture posed the same way by Rigifier's own rig of it, as a variant (true joints kept; all
# cases, HARD joint line): a female body with its arms hanging, added 2026-11-09 (key 18) because the
# held-out set fails on women's base meshes with arms down and every visible arms-down body was male.
POSED_FIXTURES = {"female_blockout_arms_down": ("female_blockout", 75)}
# Their cases: rigs, the two arm poses, interpenetration, weights and joints (another rigger's joints:
# the ARTIST line). The other poses, controls and export add time and little the originals miss.
POSED_POSES = ("arms_up", "reach", "arm_roll")
CHARACTERS.update({n: (f"posed/{n}.blend", False, CHARACTERS[b][2], None) for n, (b, _) in POSED.items()})
# The sentinel bench (`python tools/hp.py bench --sentinel`): every case of a fixed stratified set,
# about 6 minutes on the HP against 17 for the suite, as a first filter for a climb's step:
# realistic and stylized arms down (and the new female), Blender Studio's Rain, Quaternius (with a
# prop), KayKit with shield and cape, a KayKit skeleton, a Kenney mini, a mech, the bartender's gown,
# the goblin, and two posed copies. Change it only with the lead: steps are compared on it.
SENTINEL = ["male_realistic_arms_down", "male_stylized_arms_down", "female_blockout_arms_down", "rain",
            "q_casual_female", "q_lis", "kk_barbarian", "kk_skeleton_rogue", "kenney_male_a", "q_mech_stan",
            "oga_bartender", "goblin", "q_casual_female_arms70", "kk_mage_arms70"]
# Artist files whose rest pose lies the character down are no longer stood up here: Rig Character
# stands a lying character up itself (Hong, 2026-11-05), so brain_stem tests that. A case may still
# name upright_x (degrees about X) for a file that should not test it.
UPRIGHT = {}
# Artist rigs whose bone for a joint is not that joint (oga_grapple_girl's "Shoulder" bones start at
# the middle of the chest: a clavicle): not scored.
UNKNOWN_JOINTS = {"oga_grapple_girl": ["shoulder.L", "shoulder.R"]}
POSES = ("arms_up", "reach", "squat", "twist", "sit", "kick_side", "arm_roll")
# The shoulder's own regions (measure.py's REGIONS) in the arm poses: the worst stretch of an edge
# on the top of the shoulder and in the armpit, either side (key 21). Calibrated on renders of the
# characters either side of each line: over the arms_up and reach lines the top of the shoulder
# crumples (the realistic arms-down body, 3.9 to 8.7x) or the deltoid goes lumpy (generated_tnc,
# 2.5x), under them it is smooth (3.4x armpits of the stylized bodies raised); rolled, nothing over
# 2.0 looked worse than under it (skeleton minis, a mech), so the roll's lines are 2.5.
REGION_LINES = {"arms_up": {"shoulder_top": 3.0, "armpit": 3.5}, "reach": {"shoulder_top": 2.5, "armpit": 2.5},
                "arm_roll": {"shoulder_top": 2.5, "armpit": 2.5}}
POSE_LINES = {
    # No tear or gap longer than 1% of height (always visible: a wrist, a sleeve, hair blowing out,
    # an armpit opening), at most 20 between 0.4% and 1% (a few hide in folds; a cluster creases).
    "max_big_tears": 0, "max_tears": 20, "max_big_gaps": 0, "max_gaps": 20,
    "max_stretched": 2.0,  # per mille of edges past 2.5x: clean poses stay at or under 1
    "max_rigid_bent": 0,  # small pieces (helmets, cuffs) bending more than 5%, unless they span a joint
    "max_lag": 0.02,  # mid-limb skin may drift 2% of height from where its bone carries it (90th percentile)
    # Surface smeared past 3x its area (a tear spread over a dense mesh): clean poses stay under 0.5
    # per mille. Collapse (faces under 0.3x) and folds (edges bending 40 degrees more than at rest)
    # do not tell a clean hip crease from a crumpled one, so they have no fixed line here: the
    # character's crumple case holds every pose to the accepted version (reference.json).
    "max_collapsed": 1000.0, "max_smeared": 2.0,
}
# Crumpling against the accepted version (reference.json), per character: over all six poses each
# measure (folds, collapse, creases) may grow 25% (or 1 per mille a pose), and no single pose may
# double (plus 1 per mille). The climb that traded armpit tears for pinches doubled collapse; the
# belt line across the hips took kick_side from 0 to 2.4. A joint moved by 0.001 of height shifts
# crumpling between poses, which a per-pose line took for a regression and the total does not.
CRUMPLE_TOTAL, CRUMPLE_POSE, CRUMPLE_FLOOR = 1.25, 2.0, 1.0


# Interpenetration against the accepted version (reference.json's "interpenetration"), per character,
# as crumpling: over the poses measured the share of points inside another piece and the deepest may
# grow 25%, and no pose may double, plus a floor (1 per mille or two points' worth on a coarse mesh;
# 0.5% of height deep). Added 2026-11-09 (key 18): no check saw clothing and body pass through each
# other, so skin rules that let go of weights were graded only on tears.
PIERCE_TOTAL, PIERCE_POSE, PIERCE_FLOOR, PIERCE_DEPTH_FLOOR = 1.25, 2.0, 1.0, 0.005
# Repinned (added 2026-11-11, key repin; DECISIONS.md: the user repins joints after the click, and
# the skin and controls are judged there): a knee or elbow folds the way a body does by at least
# this share of height when its IK target comes in (tools/bl.py bend_check).
REPIN_MIN_BEND = 0.005


def pierce_refs(path):
    """{character: ({pose: [per mille, depth]}, [floor per mille, floor depth])} from a reference.py file."""
    if not os.path.exists(path):
        return {}
    d = json.load(open(path, encoding="utf-8"))
    n = d.get("points", {})
    return {c: (poses, [max(PIERCE_FLOOR, round(2000.0 / n[c], 2)) if n.get(c) else PIERCE_FLOOR, PIERCE_DEPTH_FLOOR])
            for c, poses in d.get("interpenetration", {}).items()}


def crumple_refs(path):
    """{character: ({pose: [folds, collapsed, creases]}, floor)} from a reference.py file. The floor
    is CRUMPLE_FLOOR per mille, or two edges' worth on a mesh so coarse that one folded edge is more
    (a 1,576-point game character: one edge was 2.9 per mille)."""
    if not os.path.exists(path):
        return {}
    d = json.load(open(path, encoding="utf-8"))
    n = d.get("fold_edges", {})
    return {c: (poses, max(CRUMPLE_FLOOR, round(2000.0 / n[c], 2)) if n.get(c) else CRUMPLE_FLOOR)
            for c, poses in d["characters"].items()}


def rows(name, source, artist, joints, props, crumple=None, posed=False, pierce=None):
    """A character's cases. posed: a posed copy (POSED), measured in the arm poses only, with no
    controls or export."""
    base = {"character": name, "source": source, **({"artist": True} if artist else {}),
            **({"props": props} if props else {}), **({"upright_x": UPRIGHT[name]} if name in UPRIGHT else {}),
            **({"poses": list(POSED_POSES), "animator": False, "export": False} if posed else {})}
    out = [{"id": f"{name}/rigs", **base, "check": "rigs"}]
    out += [{"id": f"{name}/{p}", **base, "check": "pose", "pose": p, **POSE_LINES,
             **({"max_region": REGION_LINES[p]} if p in REGION_LINES else {})} for p in base.get("poses", POSES)]
    if crumple and not posed:  # its own case, so a pose that already fails cannot crumple more unseen
        out.append({"id": f"{name}/crumple", **base, "check": "crumple", "ref": crumple[0], "total": CRUMPLE_TOTAL,
                    "pose_growth": CRUMPLE_POSE, "floor": crumple[1]})
    if pierce:
        out.append({"id": f"{name}/interpenetration", **base, "check": "interpenetration", "ref": pierce[0],
                    "total": PIERCE_TOTAL, "pose_growth": PIERCE_POSE, "floor": pierce[1]})
    out += [{"id": f"{name}/{c}", **base, "check": c} for c in (("weights",) if posed else ("weights", "controls", "export"))]
    out.append({"id": f"{name}/repin", **base, "check": "repin", "repin_poses": list(base.get("poses", POSES)),
                "pose_lines": POSE_LINES, "min_bend": REPIN_MIN_BEND,
                # Against the accepted version, as the one-click cases (none for a new character).
                "crumple": {"ref": crumple[0], "total": CRUMPLE_TOTAL, "pose_growth": CRUMPLE_POSE,
                            "floor": crumple[1]} if crumple and not posed else None,
                "interpenetration": {"ref": pierce[0], "total": PIERCE_TOTAL, "pose_growth": PIERCE_POSE,
                                     "floor": pierce[1]} if pierce else None})
    if joints:
        # The stylized bodies' variants took their answer from an old Rigifier rig that set the hips
        # 4% of height below where the legs join the body (the realistic answers sit at the join,
        # artist rigs from 1.4% below to 6% above it): their true hips are not known, so not scored.
        # Their knees neither: that rig put each knee halfway between the low hip and the ankle (0.229
        # of height), under where the leg narrows (0.26 to 0.27). Climb 15 found it, 2026-11-09.
        # The realistic body's variants too (2026-11-10, climb 19): the same old rig set their hips at
        # the join, while the artists of seven held-out bodies of that build put the hip 4 to 7% of
        # height above it. A fixture posed by a Rigifier rig stores that rig's own hips and knees:
        # a copy of our guess, not an answer. Artist rigs and their posed copies (which keep the
        # artist's joints) still score both.
        ours = not artist and name.startswith(("male_realistic", "male_stylized", "female_stylized",
                                               "male_blockout", "female_blockout"))
        unknown = ["hip.L", "hip.R", "knee.L", "knee.R"] if ours else []
        unknown += UNKNOWN_JOINTS.get(name, [])
        out.append({"id": f"{name}/joints", **base, "check": "joints", "max_mean": LINES[joints][0],
                    "max_joint": LINES[joints][1], **({"unknown_joints": unknown} if unknown else {})})
    # Weights against the artist's are a habit, not a visible defect (Hong, 2026-11-05): measured and
    # kept in each result.json (artist_weights), not a case.
    return out


if __name__ == "__main__":
    crumple = crumple_refs(os.path.join(HERE, "reference.json"))
    pierce = pierce_refs(os.path.join(HERE, "reference.json"))
    every = [r for name, spec in CHARACTERS.items()
             for r in rows(name, *spec, crumple.get(name), posed=name in POSED, pierce=pierce.get(name))]
    # The repin cases are a report beside the headline, not part of the key (headline.py judges them
    # from the cached measurements): repin.jsonl, which the bench does not read, so they stay out of
    # its case score and failure list.
    visible = [r for r in every if r["check"] != "repin"]
    with open(os.path.join(HERE, "cases.jsonl"), "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in visible))
    with open(os.path.join(HERE, "repin.jsonl"), "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in every if r["check"] == "repin"))
    print(len(visible), "visible cases,", len(CHARACTERS), "characters, and their repin reports")
    lead = os.path.join(LEAD, "hidden_characters.json")
    if os.path.exists(lead):  # the lead's own copy of the suite, with the held-out cases, outside the repo
        import shutil
        held = json.load(open(lead, encoding="utf-8"))
        held_crumple = crumple_refs(os.path.join(LEAD, "reference.json"))  # the held-out lines stay there too
        held_pierce = pierce_refs(os.path.join(LEAD, "reference.json"))
        hidden = [r for name, (src, artist, joints, props) in held.items()
                  for r in rows(name, os.path.join(LEAD, "data", src), artist, joints, props, held_crumple.get(name),
                                pierce=held_pierce.get(name))]
        suite = os.path.join(LEAD, "suite")
        os.makedirs(suite, exist_ok=True)
        shutil.copy(os.path.join(HERE, "cases.jsonl"), suite)
        shutil.copy(os.path.join(HERE, "suite.json"), suite)
        with open(os.path.join(suite, "hidden.jsonl"), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in hidden if r["check"] != "repin"))
        with open(os.path.join(suite, "hidden_repin.jsonl"), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in hidden if r["check"] == "repin"))
        print(len(hidden), "hidden cases,", len(held), "characters, in", suite)
