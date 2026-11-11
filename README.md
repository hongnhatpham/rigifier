# Rigifier

One-click humanoid rigging and skinning for Blender, with export that just works in Unity, Unreal and Godot.

Select your character and press **Rig Character**. Rigifier finds the joints itself (no markers to place), builds an animator rig with IK/FK limbs, fingers and eyes, skins every mesh, and gets out of your way. Press **Export for Unity / Unreal / Godot** and the file lands ready for that engine's humanoid tools.

## Install

Blender 4.2 or newer (tested on 5.2). Build the zip with `python tools/dev.py build`, then in Blender: Edit > Preferences > Get Extensions > the arrow menu > Install from Disk, and pick `dist/rigifier-0.5.0.zip`. The panel is in the 3D view sidebar (N), under the **Rigifier** tab.

## Use

1. **Rig.** Select the character's meshes (or nothing, to rig every visible mesh) and press **Rig Character**. Body, clothes, eyes, hair and props can all be separate objects.
2. **Check.** **Play Test Motion** bends every joint so you can see the skin hold up. If a joint is off, **Adjust Joints**, move it (mirrored left to right), then **Apply Joints**: controls and skin rebuild to match.
3. **Add parts.** For a tail, ear, horn, antenna or extra limb, put the 3D cursor on its tip (Shift+Right-click) and press **Add Part**. Rigifier traces it into the body and adds the mirror twin when there is one (both ears at once). Each part gets FK controls and a Curl slider. Select a part's control to remove it.
4. **Export.** Pick the engine and press **Export**. Leave the file field empty to save next to the `.blend`.

Your own work survives a rebuild: re-rigging keeps the same rig, its animation, and bones you added (with their constraints). Weight groups you lock in Blender keep their weights, and Add Part only re-weights the skin the new part moves. With the rig selected, Re-rig uses that character's meshes only.

## Posing

- **FK/IK without jumps.** The Arms and Legs buttons, or the ones for a selected limb, switch while keeping the pose exactly where it is.
- **Follow.** Select an IK hand to make it follow Root, Hips, Chest or Head. The head follows Neck or Root, FK arms Chest or Root, IK feet Root or Hips. Switching keeps the control in place.
- **Shoulders that follow the arm.** Raise an arm and its shoulder lifts with it; reach and the shoulder comes forward, in FK and IK alike. Select a clavicle for Follow Arm (0 turns it off) and turn the clavicle yourself on top.
- **Foot roll.** Select an IK foot for Roll (back on the heel, onto the ball, then the toe tip past Toe Break) and Bank (onto the outer or inner edge). The foot stays planted on its pivot.
- **Sensible defaults.** Elbows and knees bend and twist but don't bend sideways, finger joints only bend, and controls that shouldn't slide are locked.
- **Picker.** In Pose Mode a picker floats in the corner of the 3D view: your character's own silhouette with a dot for every control (circles are FK, squares IK, diamonds poles; left blue, right red, middle yellow). Click to select, Shift-click to add; hover to see a control's name. Controls a limb is not using right now (FK while it is in IK) are dimmed. Hand L and Hand R show the fingers big enough to click. Limb, Key, Reset and Mirror act on the selection: select the whole limb, key it, put it back to rest, or copy its pose to the other side. Fold the picker to a small pill when it is in the way, or switch it off under Rigifier > Picker, where the same map is laid out as buttons.
- **Works without the add-on.** The rig uses only constraints and simple drivers, so a `.blend` keeps working in a Blender without Rigifier, even with Python auto-run off.

The character can be in a T or A pose or have its arms hanging at the sides. If it faces away from Blender's front view, faces sideways, or lies on its back or front, Rigifier turns it to stand facing front for you, since engines expect that, and says so. When it cannot tell front from back (no feet to read, such as trousers down to the floor), it says so too: check the character faces front.

## What it does for you

- **Finds the joints** from the mesh alone: hips, knees, ankles, heels, toes, spine, neck, head, clavicles, shoulders, elbows, wrists, each finger's three joints, and eyeballs. Fingers are found by slicing across the hand, so even fingers that touch are told apart; mitten hands get a single hand bone.
- **Skins robustly.** Texture seams are welded first, so AI-generated meshes work. Pieces with bones inside them (body, gloves, a separate head) get Blender's bone heat weights, solved at a safe scale; any piece where bone heat fails is solved again on a watertight voxel copy. Pieces without bones (clothes, hair, belts) take the weights of the body under them, and small ones (eyes, buttons, earrings) follow a single bone so they stay rigid. Every vertex gets weights, at most 4 by default, as engines want; bones fade in and out of that limit gradually, so the skin never steps. Arms hanging against the body keep their skin apart from it, down to the hands resting on the thighs. Very dense meshes (sculpts, AI-generated characters) are solved on a lighter copy and blended back.
- **Forearms that twist.** A twist bone in each forearm turns with the hand, and the forearm's skin shares it from elbow to wrist, so a turned wrist does not pinch.
- **Upper arms that roll.** A twist bone over the shoulder half of each upper arm undoes the arm's roll, so a rolled arm turns along its length and the top of the shoulder stays put.
- **Shoulders that lift.** A helper bone at each shoulder follows half of the upper arm's swing (never its twist), and on a character modelled with its arms hanging down the shoulder's skin blends from chest to helper to arm, so raising an arm overhead does not pinch the armpit. Unity and Godot exports fold it (and the twist bones) into the neighbouring bones, since their humanoid retargeting would leave it still; Unreal keeps it.
- **Keeps engines happy.** Only the deform skeleton is exported, with the controls and IK baked into each animation, and only this character's clips (another character's never slip in). Bones are renamed for the engine during export and back afterwards, so your `.blend` never changes.

## Export

| Engine | File | Bone names | In the engine |
| --- | --- | --- | --- |
| Unity | FBX | Unity's humanoid names (`Hips`, `LeftUpperArm`) | Rig > Animation Type: Humanoid. Tick Model > Bake Axis Conversion. |
| Unreal | FBX | UE mannequin names (`pelvis`, `upperarm_l`), `root` at the top | Import as Skeletal Mesh. UE mannequin animations retarget by name. |
| Godot | GLB | Godot's `SkeletonProfileHumanoid` names | Advanced Import > Skeleton3D > Retarget > Bone Map: new, profile SkeletonProfileHumanoid. Every bone maps itself. |

Scale is 1 everywhere (FBX Units Scale). For Unreal the armature is exported as `Armature`, which Unreal drops, so `root` is the skeleton's root and ready for root motion. Every action that animates the rig is exported.

## Limits

- The body must be a humanoid standing upright, in a T or A pose or with arms hanging at the sides. Arms rigged hanging stretch the armpit more when raised overhead than arms rigged in an A pose. Sitting poses and four-legged bodies aren't supported yet. Extra parts on a humanoid (tails, ears, horns, chains) are.
- No face rig beyond eyes (no jaw, lips or brows).
- Skin weights are Blender's bone heat, cleaned up; tight folds (deep squats, arms overhead) show the usual linear-skinning creases.
- Subdivision and multires modifiers are applied on export, so a heavy viewport mesh exports heavy.

## Development

See [ROADMAP.md](ROADMAP.md) for what comes next and [AGENTS.md](AGENTS.md) for the headless test harness (`tools/dev.py`): rig every test character, render joints, poses and close-ups, export to all engines and compare the motion frame by frame, and drive the real UI.
