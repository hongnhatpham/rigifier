# Rigifier

A Blender extension (`rigifier/`) that rigs and skins a humanoid in one click and exports it for Unity, Unreal and Godot.

A person drives Rigifier, as with AccuRig or Auto-Rig Pro: the click does as much as it can, and the user steps in where needed (repinning joints, posing). Agents may use it as a tool too, but work on agents rigging on their own belongs in `hongnhatpham/best-blender-mcp`, which aims at a fully agentic 3D workflow, not here (Hong, 11 November 2026).

`DECISIONS.md` holds Hong's key design decisions. Read an area's lines before designing, planning or changing it; raise work that goes against a line instead of inferring past it; when Hong decides, add the line in the same commit as the work.

## Checking changes

`tools/dev.py` runs Blender 5.2 headless (`BLENDER` overrides the path; test characters live in `RIGIFIER_TESTDATA`, default `D:\dev-space\_downloads\rigifier-testdata`):

- `python tools/dev.py rig [NAME ...]` rigs fixtures into `out/NAME/`: `report.json` (rest drift in FK and IK, drift after adjusting joints, unweighted vertices, max weights, skin stretch in the test poses (`webs`: edges stretched past 2.5x, per mille, and the worst stretch), and the animator check: IK/FK snap and space-switch jumps, foot-roll pivots, simple drivers only), `joints.png`, `poses.png`, `closeups.png`, `hand.png`. Drift, snap and space jumps must stay under 0.1 mm per metre of height (under 0.1 mm on a standard 1.8 m character) and unweighted at 0. `--no-render` skips the pictures.
- `python tools/dev.py workflow [NAME]` checks everyday workflows: a floor is skipped, Re-rig with the rig active, re-rig after moving the rig, user bone constraints and locked weight groups surviving, two characters exporting only their own clips. Every value must be true (and the move 0 mm).
- `python tools/dev.py joints [NAME ...]` detects joints on variant fixtures (made by `variants`, which store the true joints) and reports each joint's error as a share of height. Keep T pose under 1% mean and arms down under 1.5%.
- `python tools/dev.py posed [NAME ...]` makes the rig suite's posed copies (arms-down and A-pose copies of artist-rigged characters, posed by their own weights, true joints kept) into `RIGIFIER_TESTDATA/posed/`, with a picture of each to check.
- `python tools/dev.py yardstick [NAME ...]` scores bone heat and voxel weights against artist-weighted characters in `RIGIFIER_TESTDATA/yardstick`.
- `python tools/dev.py parts` adds a tail to a human and both ears to the goblin by 3D cursor, curls them and renders `out/parts/`.
- `python tools/dev.py export [NAME ...]` exports for all three engines and re-imports each file, comparing bone positions frame by frame (`pose_error_mm` must be ~0).
- `python tools/dev.py ui [NAME]` opens the real UI with a throwaway profile, installs `dist/*.zip`, rigs, adds a part at the cursor, snaps arms to IK, switches a space, plays the test motion, exports, and saves screenshots to `out/ui/`. It quits itself after 150 s. Run `build` first; use `goblin` so Add Part finds its ears.
- `python tools/dev.py picker [NAME]` opens the real UI with simulated mouse events (default `male_realistic`, which has fingers), clicks the floating picker (select, Shift-add, background, Hand tab, fold, Mirror, Key, Reset, Select Limb), checks each result and saves screenshots to `out/picker/`. Run `build` first; any traceback fails it.
- `python tools/dev.py orient [NAME ...] [--jobs N]` turns each suite character four ways and lays it down eight ways (plus an arm raised, a shield, a staff, a Build modifier, a gown, a chibi), runs Rig Character's own turning (`pipeline.orient`) and checks each ends standing, facing -Y. About 75 minutes on the HP for all; run it after changing how characters are turned.
- `tools/dbg_hands.py` draws what finger detection saw.
- `evals/rig/` is the answer key for skinning and joint placement (a hill climb): 70 visible characters (14 of them posed copies of artist rigs, 4 of them Hong's own builds in `tnc/`) rigged with one click, a case per character and check, a fifth held out in `hidden.jsonl` (see its README). Each character's repin report (`repin.jsonl`, outside the bench's score) moves hips, knees, shoulders and elbows where a user would put them (the artist's joints; hips at 0.50 and knees at 0.27 of the height on the TNC builds; otherwise a 2% nudge) through Apply Joints and checks the repinned rig fails nothing the one-click rig passes; `headline.py` prints it as information beside the one-click headline. `python evals/rig/nudge.py NAME...` (not a case) nudges each joint 0.5 to 4% of height and reports which checks flip. Heavy runs go on the Linux compute host (`kage`, Blender 5.2 LTS; replaces retired `hp-zbook`), not this machine: `python tools/fleet.py bench [bench args]` (`tools/hp.py` forwards to it) syncs this branch and its uncommitted changes there, scores the suite and prints the headline (the share of characters with no defect); `python tools/fleet.py sheets NAME ...` renders contact sheets back to `out/fleet/`. `python tools/fleet.py bench --sentinel` scores a fixed set of 14 characters of every kind (`SENTINEL` in `make_cases.py`) in about 3 minutes: run it first on each step and the full 70-character bench (~8 minutes on `kage`) on steps that hold. `python tools/fleet.py regions NAME ...` prints each character's worst stretch and folds per joint region (armpit, top of shoulder, elbow, wrist, seat, groin, knee).

This is visual work, so a visual check is a must for every change (Hong, 11 November 2026): render the result, open the pictures and look at them yourself before calling anything fixed, accepted or clean, and show the pictures in your report. A score never accepts a step alone: the numbers do not show a misplaced joint, a shoulder that does not follow, or shorts that crumple, and a character the suite calls clean can still look wrong.

## Building rigs

- Every bone the builder makes carries `rf_gen` (controls, mechanism) or `rf_role` (deform). Untagged bones are the user's: rebuilds keep them and re-attach them to the rebuilt bone of the same name.
- Call `controls.strip_constraints` before deleting bones. A rebuilt bone inherits the old pose channel of the same name, constraints included.
- After setting a custom property from Python, call `rig.update_tag()` before reading the pose, or its drivers will not have run.
- Drivers must stay simple expressions (`driver.is_simple_expression`), so rigs work without Python auto-run.
- `ROADMAP.md` holds the agreed order of work.

## Landing work

After each big task (a finished climb, a feature, a reviewed set of fixes), merge its branch into `main` and push `main`: fetch first and rebase or fast-forward onto `origin/main`, so other agents' work stays. Smaller steps stay on the task branch until then.
