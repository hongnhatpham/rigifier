# Rigifier

One-click humanoid and modular creature rigging for Blender, with automatic skinning, custom bone modules (N-joint limbs, Spline-IK tentacles, Cloth & Hair simulation), and engine-ready export profiles for Unity, Unreal and Godot.

Select your character and press **Rig Character** for a humanoid — or pick a starter preset (**Quadruped**, **Spider / Arachnid**, **Dragon / Winged**, **Octopus**, or **Blank Custom Rig**) to rig any creature or prop. Press **Export for Unity / Unreal / Godot** and the file lands ready for the engine.

## Install

Blender 5.2 LTS or newer. Build the zip with `python tools/dev.py build`, then in Blender: Edit > Preferences > Get Extensions > the arrow menu > Install from Disk, and pick `dist/rigifier-0.6.0.zip`. The panel is in the 3D view sidebar (N), under the **Rigifier** tab.

## Use

1. **Rig.** Select your character's meshes (or nothing, to rig every visible mesh) and press **Rig Character** (humanoid) or pick a preset and press **Create Creature / Custom Rig**. Body, clothes, eyes, hair and props can all be separate objects.
2. **Custom bone modules.** Add any custom bone module onto a humanoid or custom rig — either **Trace at Cursor** (Shift+Right-click a mesh tip) or **Spawn at Cursor**:
   - **Limb (IK/FK):** adjustable **`2..12` joint segments** (human, digitigrade, spider, insect, alien limbs), N-bone IK + pole + `Bend Back` toggle + stretch + optional **Foot / Paw Roll** or **Hand / Claw** end-effector. IK on by default.
   - **Tentacle / Tail:** adjustable **`2..24` segments** & Spline-IK handles + FK + Curl working in both IK and FK. IK on by default.
   - **Hair / Ribbon Sim & Cloth Sheet / Cape:** 1D strands and 2D cloth grids driven by hidden Blender Cloth proxy meshes + automatic body colliders + presets (*Hair*, *Light Cloth*, *Heavy Cape*, *Stiff*), Sim / IK / FK blend, and 1-click **Bake to FK**. Live Sim on by default with IK/FK underneath.
   - **Aim / Look-At & Rigid Socket:** look-at IK target bones (eyes, turrets; IK on by default) and rigid attachment bones (weapons, hats, props; FK by default).
   - Select any module in Pose Mode or **Adjust Joints** to add/remove joints live (`-`/`+`), swap end-effectors, or convert between module types.
3. **Check.** **Play Test Motion** bends every humanoid joint so you can see the skin hold up. If a joint is off, **Adjust Joints**, move it (mirrored left to right), then **Apply Joints**: controls and skin rebuild to match.
4. **Export.** Pick the engine and press **Export**. Leave the file field empty to save next to the `.blend`.

Your own work survives a rebuild: re-rigging keeps the same rig, its animation, and bones you added (with their constraints). Weight groups you lock in Blender keep their weights, and adding/resizing a module only re-weights the skin it reaches. With the rig selected, Re-rig uses that character's meshes only.

## Posing

- **Best-fit FK/IK defaults without jumps.** Arms, legs, custom limbs, tentacles and aim bones start in **IK** by default; fingers and rigid sockets stay **FK**; cloth/hair chains start in **Live Sim** (with IK/FK underneath). Switching snaps with zero jump.
- **Automatic shoulder follow.** Clavicles include an optional `Follow Arm` slider (`0` by default so manual clavicle posing and rigid/armored shoulders never double-lift; raise up to `1` for automatic shoulder lift and forward swing in both FK and IK), paired with upper-arm and forearm twist helpers.
- **Follow.** Select an IK hand to make it follow Root, Hips, Chest or Head. The head follows Neck or Root, FK arms Chest or Root, IK feet Root or Hips. Switching keeps the control in place.
- **Foot roll & finger macros.** Select an IK foot for Roll (back on the heel, onto the ball, then the toe tip past Toe Break) and Bank (onto the outer or inner edge); the foot stays planted on its pivot. Select a hand's `Pose` control (`c_hand_pose`) for `Fist`, `Spread` (fingers + thumb), and individual finger curls; anatomical `LIMIT_ROTATION` constraints on individual finger controls and deform bones prevent over-curling through the palm or backward hyperextension.
- **Face Lite.** Eyes, upper/lower eyelids (`Blink`, `Wink L`, `Wink R` on `c_head` plus individual lid controls), and `Jaw` with smooth isolated head-only weights.
- **Sensible defaults.** Elbows and knees bend and twist but don't bend sideways, finger joints only bend, and controls that shouldn't slide are locked.
- **Picker.** In Pose Mode a picker floats in the corner of the 3D view: your character's own silhouette with a dot for every control (circles are FK, squares IK, diamonds poles; left blue, right red, middle yellow). Click to select, Shift-click to add; hover to see a control's name. Controls a limb is not using right now (FK while it is in IK) are dimmed. **Face**, **Hand L**, and **Hand R** tabs zoom into the face and fingers so small controls stay easy to click; sprawling creatures switch automatically to a top-down plan view with `Front` / `Top` toggles and an `All` toggle on dense rigs (>36 controls) to reveal inactive FK chains. Limb, Key, Reset and Mirror act on the selection: select the whole limb, key it, put it back to rest, or copy its pose to the other side. Fold the picker to a small pill when it is in the way, or switch it off under Rigifier > Picker, where the same map is laid out as buttons.
- **Works without the add-on.** The rig uses only constraints and simple drivers, so a `.blend` keeps working in a Blender without Rigifier, even with Python auto-run off.

The character can be in a T or A pose or have its arms hanging at the sides. If it faces away from Blender's front view, faces sideways, or lies on its back or front, Rigifier turns it to stand facing front for you, since engines expect that, and says so. When it cannot tell front from back (no feet to read, such as trousers down to the floor), it says so too: check the character faces front.

## What it does for you

- **Finds the joints** from the mesh alone: hips, knees, ankles, heels, toes, spine, neck, head, clavicles, shoulders, elbows, wrists, each finger's three joints, and eyeballs. Fingers are found by slicing across the hand, so even fingers that touch are told apart; mitten hands get a single hand bone.
- **Skins robustly.** Texture seams are welded first, so AI-generated meshes work. Pieces with bones inside them (body, gloves, a separate head) get Blender's bone heat weights, solved at a safe scale; any piece where bone heat fails is solved again on a watertight voxel copy. Pieces without bones (clothes, hair, belts) take the weights of the body under them, and small ones (eyes, buttons, earrings) follow a single bone so they stay rigid. Every vertex gets weights, at most 4 by default, as engines want; bones fade in and out of that limit gradually, so the skin never steps. Arms hanging against the body keep their skin apart from it, down to the hands resting on the thighs. Very dense meshes (sculpts, AI-generated characters) are solved on a lighter copy and blended back.
- **Forearms that twist.** A twist bone in each forearm turns with the hand, and the forearm's skin shares it from elbow to wrist, so a turned wrist does not pinch.
- **Shoulders that lift.** A helper bone at each shoulder follows half of the upper arm's swing (never its twist), and on a character modelled with its arms hanging down the shoulder's skin blends from chest to helper to arm, so raising an arm overhead does not pinch the armpit. Unity and Godot exports fold it (and the forearm twist bone) into the neighbouring bones, since their humanoid retargeting would leave it still; Unreal keeps it.
- **Keeps engines happy.** Only the deform skeleton is exported, with the controls and IK baked into each animation, and only this character's clips (another character's never slip in). Bones are renamed for the engine during export and back afterwards, so your `.blend` never changes.

## Export

| Engine | File | Humanoid Profile | Generic / Creature Profile |
| --- | --- | --- | --- |
| Unity | FBX | Unity Humanoid names (`Hips`, `LeftUpperArm`, `Jaw`) | Rig > Animation Type: Generic (custom bones preserved) |
| Unreal | FBX | UE mannequin names (`pelvis`, `upperarm_l`, `jaw`), `root` at top | Skeletal Mesh (new Skeleton, custom bones & animations baked) |
| Godot | GLB | Godot `SkeletonProfileHumanoid` names | Skeleton3D (Generic, no Humanoid BoneMap needed) |

Export profile defaults to **Auto** (Humanoid for humanoid rigs, Generic for creature/custom rigs) and can be overridden manually. Scale is 1 everywhere, Cloth/Hair simulations warm up from cache start before baking, and only this rig's clips are exported.

## Limits

- Auto-detection for **Rig Character** expects an upright humanoid (T, A, or arms-down pose). For four-legged animals, spiders, dragons, tentacles, or arbitrary creatures, pick a **Creature Preset** or **Blank Custom Rig**, then refine in **Adjust Joints**.
- Face rigging covers eyes, eyelids (`Blink`, `Wink L`, `Wink R` sliders + upper/lower controls), and `Jaw` (Face Lite — no lips or brows yet; eyelids require detected eye geometry).
- Tested end-to-end on Windows with Blender 5.2 LTS. Export accuracy is verified by FBX/GLB round-trip re-import in Blender and live headless Godot 4.7.2 import and animation playback.
- Skin weights are Blender's bone heat plus practice-pose fitting; extreme folds (deep squats, arms overhead) can show standard linear-skinning creases.
- Subdivision and multires modifiers are applied on export, so a heavy viewport mesh exports heavy.

## Development

See [ROADMAP.md](ROADMAP.md) for what comes next and [AGENTS.md](AGENTS.md) for the headless test harness (`tools/dev.py`): rig every test character, render joints, poses and close-ups, export to all engines and compare the motion frame by frame, and drive the real UI.
