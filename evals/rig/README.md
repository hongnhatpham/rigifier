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

`make_cases.py` lists them (66 visible, 15 of them posed copies) and writes `cases.jsonl` and `hidden.jsonl`; test data lives in `RIGIFIER_TESTDATA`.

- The dev fixtures: Blender Studio's human base meshes (realistic, stylized, blockout), a goblin, and posed variants (T pose, arms down, legs together, tiny, facing away), which store their true joints.
- Artist-rigged characters, free right answers: Blender Studio's Rain, Phil and Victoria (CC-BY, Blender Foundation, studio.blender.org), Quaternius characters and mechs, Polygonal Mind, Kenney Mini Characters and KayKit Adventurers (chibi game characters with hats, capes, weapons and shields), and OpenGameArt characters by nublet, Quandtum, crownjoshua and Clint Bellanger (all CC0), Khronos samples. Their rig is kept as the answer (joints, weights), then stripped; the bare meshes are rigged like any other character. Props parented to their bones stay as loose pieces.
- Posed copies of artist-rigged characters (`POSED` in `make_cases.py`; added 2026-11-09, key 18): the held-out set failed mostly on arms hanging or in an A pose while the visible set was mostly T poses. Each copy is posed with the artist's own weights, upper arms turned about the shoulder to 45 or 70 degrees below level (from a T pose to 45 and 70; from an A pose to 70 only), and the pose applied, so the rest mesh is the posed mesh; the posed artist joints are its answer (`rf_answer`, as the variants keep theirs). Quaternius (two female), KayKit (with props, and both skeletons), Kenney, CesiumMan, the mid-poly knight, the bartender in her gown and a mech. `python tools/dev.py posed [NAME ...]` regenerates them into `RIGIFIER_TESTDATA/posed/` (each with a front and side picture, NAME.png). They are measured in the arm poses only (`arms_up`, `reach`), with no controls or export run, which keeps the bench about 10% longer rather than 30%; their cases are `rigs`, the two poses, `weights` and `joints` (ARTIST line).
- Held out: about a fifth of the characters, including whole families the climb never sees, listed only in the lead's folder on the HP (`RIG_LEAD`), where the lead keeps their suite, cases and cache; `tools/hp.py` refuses held-out runs and names. The climber never looks for them; the lead scores them at the end.

## Cases

One character, one check. A character is measured once per version of the code (`measure.py`, cached by a hash of every file in `rigifier/`, `tools/bl.py` and `measure.py`, plus the test file itself), so its checks share one rig. The meshes are renamed before rigging, so no case can be special-cased by name.

| Check | Passes when |
| --- | --- |
| `rigs` | Rig Character makes a rig with no error, skins every visible mesh, keeps their points, faces front (toes forward, and where the joints are known, its left shoulder and hip on the character's left), and agrees with the height measured from the meshes. Before the click the answer is removed from the file, which is saved under a neutral name; deformers engines do not run (Corrective Smooth and the like) are switched off |
| `pose` (arms_up, reach, squat, twist, sit, kick_side) | the pose is reached (poses frozen in `measure.py`; every control it sets exists; limbs, chest, head, wrists and fingers turn as far as they should); mid-limb skin follows its bone (within 2% of height; only surfaces that wrap around the bone count, so a hip beside a hanging hand is not taken for forearm skin); no tear or gap (two pieces that touched at rest, within 0.1% of height, both losing each other; or the two sides of a split seam parting) longer than 1% of height and at most 20 over 0.4%; at most 2 per mille of edges past 2.5x and of surface smeared past 3x; no small piece that spans no joint bending over 5%. A tear is an edge stretched past 3x, or past 1.5x the stretch an ideal bend of that pose needs there when that is more (Hong, 2026-11-05: a raised arm on an arms-down model is judged against what the pose demands): the ideal bend, made from the rig's posed bones and never its weights, turns skin well inside each bone rigidly with it and lets the rest settle as rigidly as it can, on a decimated copy; its stretch counts up to 4x, so the line never passes 6x (`result.json` keeps the plain 3x counts as `tears_raw` and `big_tears_raw`). The council judges crumpling from the sheets |
| `crumple` | folds (edges bending 40 degrees past rest), creases (15 degrees: a rippled belly) and collapsed surface (faces under 0.3x), counted on outside surfaces only (a face is outside when rays leave it to open space in at least 3 of 32 directions, at rest or with the arms up or a leg raised; a lining, skin under clothes or the inside of an eye socket is closed in; `outside` in `result.json` gives the share), against the accepted version (`reference.json`, written by `reference.py`; the lead refreshes it after accepting a climb, each character keeping the version that crumpled less, whole, except that a version whose joints were grossly wrong (worst over 6% of height) gives way to one whose joints are right): over all six poses each may grow at most 25% (or 1 per mille a pose), and no pose may more than double (plus 1 per mille). Judged over the whole character so a small joint move, which shifts crumpling between poses, does not count; a case of its own, so a pose already failing for tears cannot crumple more unseen |
| `weights` | every vertex weighted by the rig's deform bones (the root alone does not count), at most 4 each, adding up to one |
| `controls` | rest drift, IK/FK snap and space switches under 0.1 mm per metre of height; an IK hand control stays put in Root space and follows in Chest space; snaps and space switches really switch; the foot roll and bank move the foot and keep their pivots (sliding under 0.05% of height); simple drivers only |
| `export` | Unity, Unreal and Godot files re-import with every bone they should have (Unity and Godot fold forearm twist on purpose) and the clip, every mesh still skinned, every bone head within 0.1 mm per metre at every frame of a clip keyed from the frozen poses |
| `joints` | the finished rig's joints within `max_mean` and `max_joint` (share of height) of every true joint the answer has (shoulder, elbow, wrist, hip, knee, ankle; some artist rigs define fewer; the stylized bodies' variants leave out the hips, whose answer came from an old rig that set them 4% of height below where the legs join). Artist rigs fail only a gross error (worst joint over 6% of height): where an artist puts an elbow along the arm is a habit, and the skin checks judge the result |
| (artist weights) | not a case: weights against the artist's are measured per group of matching bones and kept in each `result.json` (`artist_weights`) for the council, since an artist's weighting is a habit, not a visible defect (Hong, 2026-11-05: clean means no defect you can see when posed) |

The pass lines were calibrated against renders; the numbers alone miss what pictures show, so every finished climb ends with a council review of `sheets.py` contact sheets.

## Climbing

The climber changes `rigifier/` only. Never the cases, `hidden.jsonl`, `make_cases.py`, `run.py`, `measure.py` or `tools/bl.py`'s checks; a case that looks wrong goes back to the lead.
