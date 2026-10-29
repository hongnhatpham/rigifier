# Rigifier

One-click humanoid rigging and skinning for Blender, with export that just works in Unity, Unreal and Godot.

Select your character and press **Rig Character**. Rigifier finds the joints itself (no markers to place), builds an animator rig with IK/FK limbs, fingers and eyes, skins every mesh, and gets out of your way. Press **Export for Unity / Unreal / Godot** and the file lands ready for that engine's humanoid tools.

## Install

Blender 4.2 or newer (tested on 5.2). Build the zip with `python tools/dev.py build`, then in Blender: Edit > Preferences > Get Extensions > the arrow menu > Install from Disk, and pick `dist/rigifier-0.4.0.zip`. The panel is in the 3D view sidebar (N), under the **Rigifier** tab.

## Use

1. **Rig.** Select the character's meshes (or nothing, to rig every visible mesh) and press **Rig Character**. Body, clothes, eyes, hair and props can all be separate objects.
2. **Check.** **Play Test Motion** bends every joint so you can see the skin hold up. If a joint is off, **Adjust Joints**, move it (mirrored left to right), then **Apply Joints**: controls and skin rebuild to match.
3. **Add parts.** For a tail, ear, horn, antenna or extra limb, put the 3D cursor on its tip (Shift+Right-click) and press **Add Part**. Rigifier traces it into the body and adds the mirror twin when there is one (both ears at once). Each part gets FK controls and a Curl slider. Select a part's control to remove it.
4. **Export.** Pick the engine and press **Export**. Leave the file field empty to save next to the `.blend`.

Your own work survives a rebuild: re-rigging keeps the same rig, its animation, and bones you added (with their constraints). Weight groups you lock in Blender keep their weights, and Add Part only re-weights the skin the new part moves. With the rig selected, Re-rig uses that character's meshes only.

## Posing

- **FK/IK without jumps.** The Arms and Legs buttons, or the ones for a selected limb, switch while keeping the pose exactly where it is.
- **Follow.** Select an IK hand to make it follow Root, Hips, Chest or Head. The head follows Neck or Root, FK arms Chest or Root, IK feet Root or Hips. Switching keeps the control in place.
- **Foot roll.** Select an IK foot for Roll (back on the heel, onto the ball, then the toe tip past Toe Break) and Bank (onto the outer or inner edge). The foot stays planted on its pivot.
- **Sensible defaults.** Elbows and knees bend and twist but don't bend sideways, finger joints only bend, and controls that shouldn't slide are locked.
- **Works without the add-on.** The rig uses only constraints and simple drivers, so a `.blend` keeps working in a Blender without Rigifier, even with Python auto-run off.

The character should stand upright, in a T or A pose or with arms hanging at the sides. If it faces away from Blender's front view, Rigifier turns it around for you, since engines expect it facing front.

## What it does for you

- **Finds the joints** from the mesh alone: hips, knees, ankles, heels, toes, spine, neck, head, clavicles, shoulders, elbows, wrists, each finger's three joints, and eyeballs. Fingers are found by slicing across the hand, so even fingers that touch are told apart; mitten hands get a single hand bone.
- **Skins robustly.** Texture seams are welded first, so AI-generated meshes work. Pieces with bones inside them (body, gloves, a separate head) get Blender's bone heat weights, solved at a safe scale; any piece where bone heat fails is solved again on a watertight voxel copy. Pieces without bones (clothes, hair, belts) take the weights of the body under them, and small ones (eyes, buttons, earrings) follow a single bone so they stay rigid. Every vertex gets weights, at most 4 by default, as engines want.
- **Forearms that twist.** A twist bone in each forearm turns with the hand, and the forearm's skin shares it from elbow to wrist, so a turned wrist does not pinch.
- **Keeps engines happy.** Only the deform skeleton is exported, with the controls and IK baked into each animation, and only this character's clips (another character's never slip in). Bones are renamed for the engine during export and back afterwards, so your `.blend` never changes.

## Export

| Engine | File | Bone names | In the engine |
| --- | --- | --- | --- |
| Unity | FBX | Unity's humanoid names (`Hips`, `LeftUpperArm`) | Rig > Animation Type: Humanoid. Tick Model > Bake Axis Conversion. |
| Unreal | FBX | UE mannequin names (`pelvis`, `upperarm_l`), `root` at the top | Import as Skeletal Mesh. UE mannequin animations retarget by name. |
| Godot | GLB | Godot's `SkeletonProfileHumanoid` names | Advanced Import > Skeleton3D > Retarget > Bone Map: new, profile SkeletonProfileHumanoid. Every bone maps itself. |

Scale is 1 everywhere (FBX Units Scale). For Unreal the armature is exported as `Armature`, which Unreal drops, so `root` is the skeleton's root and ready for root motion. Every action that animates the rig is exported.

## Limits

- The body must be a humanoid standing upright. Arms hanging at the sides are found, but their skin can still web when raised far; sitting poses and four-legged bodies aren't supported yet. Extra parts on a humanoid (tails, ears, horns, chains) are.
- No face rig beyond eyes (no jaw, lips or brows).
- Skin weights are Blender's bone heat, cleaned up; tight folds (deep squats, arms overhead) show the usual linear-skinning creases.
- Subdivision and multires modifiers are applied on export, so a heavy viewport mesh exports heavy.

## Development

See [ROADMAP.md](ROADMAP.md) for what comes next and [AGENTS.md](AGENTS.md) for the headless test harness (`tools/dev.py`): rig every test character, render joints, poses and close-ups, export to all engines and compare the motion frame by frame, and drive the real UI.
