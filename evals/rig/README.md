# Rig suite

The answer key for Rigifier's skinning and joint placement: every test character, rigged with one click, checked case by case. Scored by the hill-climb skill's `bench.py`.

```
python <hill-climb skill>/scripts/bench.py evals/rig | python evals/rig/headline.py
python <hill-climb skill>/scripts/bench.py evals/rig --only male_stylized/arms_up,goblin/rigs
python evals/rig/run.py --measure goblin        # measure characters ahead
python evals/rig/sheets.py goblin               # contact sheet of the test poses
```

**Headline:** the share of characters that rig with one click and no defect (every case passes). `bench.py` also reports the share of cases.

## Characters

`make_cases.py` lists them and writes `cases.jsonl` and `hidden.jsonl`; test data lives in `RIGIFIER_TESTDATA`.

- The dev fixtures: Blender Studio's human base meshes (realistic, stylized, blockout), a goblin, and posed variants (T pose, arms down, legs together, tiny, facing away), which store their true joints.
- Artist-rigged characters, free right answers: Blender Studio's Rain (CC-BY), Quaternius and Polygonal Mind and Kenney characters (CC0), Khronos samples. Their rig is kept as the answer (joints, weights), then stripped; the bare meshes are rigged like any other character. Props parented to their bones stay as loose pieces.
- Held out: about a fifth of the characters, including whole families the climb never sees, listed only in the lead's folder on the HP (`RIG_LEAD`), where the lead keeps their suite, cases and cache; `tools/hp.py` refuses held-out runs and names. The climber never looks for them; the lead scores them at the end.

## Cases

One character, one check. A character is measured once per version of the code (`measure.py`, cached by a hash of every file in `rigifier/`, `tools/bl.py` and `measure.py`, plus the test file itself), so its checks share one rig. The meshes are renamed before rigging, so no case can be special-cased by name.

| Check | Passes when |
| --- | --- |
| `rigs` | Rig Character makes a rig with no error, skins every visible mesh, keeps their points, faces front (toes forward, and where the joints are known, its left shoulder and hip on the character's left), and agrees with the height measured from the meshes. Before the click the answer is removed from the file, which is saved under a neutral name; deformers engines do not run (Corrective Smooth and the like) are switched off |
| `pose` (arms_up, reach, squat, twist, sit, kick_side) | the pose is reached (poses frozen in `measure.py`; every control it sets exists; limbs, chest, head, wrists and fingers turn as far as they should); mid-limb skin follows its bone (within 2% of height; only surfaces that wrap around the bone count, so a hip beside a hanging hand is not taken for forearm skin); no tear (an edge stretched past 3x) or gap (two pieces that touched at rest, within 0.1% of height, both losing each other; or the two sides of a split seam parting) longer than 1% of height and at most 20 over 0.4%; at most 2 per mille of edges past 2.5x and of surface smeared past 3x; no small piece that spans no joint bending over 5%. The council judges crumpling from the sheets |
| `crumple` | in every pose, no more crumpling (edges folding 40 degrees past rest), creasing (15 degrees: a rippled belly) or collapsed surface (faces under 0.3x) than the accepted version had, plus 25% or 1 per mille (`reference.json`, written by `reference.py`; the lead refreshes it after accepting a climb, and each pose keeps the version lower on more of its numbers, so it only ratchets towards cleaner skin). A case of its own, so a pose already failing for tears cannot crumple more unseen |
| `weights` | every vertex weighted by the rig's deform bones (the root alone does not count), at most 4 each, adding up to one |
| `controls` | rest drift, IK/FK snap and space switches under 0.1 mm per metre of height; an IK hand control stays put in Root space and follows in Chest space; snaps and space switches really switch; the foot roll and bank move the foot and keep their pivots (sliding under 0.05% of height); simple drivers only |
| `export` | Unity, Unreal and Godot files re-import with every bone they should have (Unity and Godot fold forearm twist on purpose) and the clip, every mesh still skinned, every bone head within 0.1 mm per metre at every frame of a clip keyed from the frozen poses |
| `joints` | the finished rig's joints within `max_mean` and `max_joint` (share of height) of every true joint the answer has (shoulder, elbow, wrist, hip, knee, ankle; some artist rigs define fewer; the stylized bodies' variants leave out the hips, whose answer came from an old rig that set them 4% of height below where the legs join) |
| `artist_weights` | compared per group of matching bones (ours and the artist's linked both ways): the main group matches on `min_match` of the vertices, bleed (weight two groups away) under `max_bleed`, weight difference under `max_error` |

The pass lines were calibrated against renders; the numbers alone miss what pictures show, so every finished climb ends with a council review of `sheets.py` contact sheets.

## Climbing

The climber changes `rigifier/` only. Never the cases, `hidden.jsonl`, `make_cases.py`, `run.py`, `measure.py` or `tools/bl.py`'s checks; a case that looks wrong goes back to the lead.
