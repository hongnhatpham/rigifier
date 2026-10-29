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
- Held out (`hidden.jsonl`, about a fifth): a chibi, a big-headed goblin, a knight with sword and shield, a child with a gun, a blocky mini, a soldier, a zombie, a plain figure. The climber never opens it or renders them; the lead scores it at the end.

## Cases

One character, one check. A character is measured once per version of the code (`measure.py`, cached by a hash of `rigifier/`, `tools/bl.py` and `measure.py`), so its checks share one rig.

| Check | Passes when |
| --- | --- |
| `rigs` | Rig Character makes a rig with no error |
| `pose` (arms_up, reach, squat, twist) | no tear longer than 1% of height, at most 20 longer than 0.4% (a tear: an edge stretched past 3x). Crumpled skin is reported but not judged: fold angles depend on mesh density, so the council judges it from the sheets |
| `weights` | every vertex weighted, at most 4 bones each |
| `controls` | rest drift, IK/FK snap and space switches under 0.1 mm, the foot rolls on its pivots, simple drivers only |
| `export` | Unity, Unreal and Godot files re-import with the test motion within 0.1 mm |
| `joints` | joints found within `max_mean` and `max_joint` (share of height) of the true ones: shoulder, elbow, wrist, hip, knee, ankle |
| `artist_weights` | our main bone matches the artist's on `min_match` of the vertices, with bleed (weight two bones away) under `max_bleed` |

The pass lines were calibrated against renders; the numbers alone miss what pictures show, so every finished climb ends with a council review of `sheets.py` contact sheets.

## Climbing

The climber changes `rigifier/` only. Never the cases, `hidden.jsonl`, `make_cases.py`, `run.py`, `measure.py` or `tools/bl.py`'s checks; a case that looks wrong goes back to the lead.
