# Rigifier

Rigifier is a free Blender extension for rigging characters. It finds the joints, lets you move them directly on the mesh, and builds skin weights and animation controls. You can also start with a creature preset, add custom parts and export to Unity, Unreal or Godot.

## Install

Use Blender 5.2 LTS or newer. Download the `rigifier-*.zip` asset from the [latest release](https://github.com/hongnhatpham/rigifier/releases/latest) or build it in `dist/` with `python tools/dev.py build`. In Blender, open **Edit > Preferences > Get Extensions**, open the arrow menu and choose **Install from Disk**. Select the zip. Press **N** in the 3D View and open **Rigifier**.

## Fit a humanoid

1. Select the character’s meshes, including clothing, eyes, hair and accessories. Start in a T or A pose or with arms at the sides. Choose **Adjust Joints First**. You can also choose **Rig Character** for an immediate rig and adjust it later.
2. In **Front**, drag the colored pins to the shoulders, elbows, wrists, hips, knees and ankles. Place each hip where the thigh should rotate, even if the shorts hang much lower. Use **Side** to check depth. Blue is the character’s left, red is its right. Turn off **Mirror X** for an asymmetric body. Press **X**, **Y** or **Z** during a drag to constrain it. Use **Ctrl+Z** for one change or **Reset Pins** for all limb pins.
3. Choose **Build Rig** to start posing. Before building, you can save the file and finish later, or choose **Cancel** to discard the pins and undo automatic orientation.
4. Play **Test Motion** to see the character move. **Check Skin** holds six test poses, including a deeper elbow bend and full overhead reach. Warnings mark potential stretching, separating pieces and clipping. Choose **Check In-Betweens** to look for problems partway through each bend. Click a percentage to inspect that moment. **Done** returns to your previous pose and animation. **Adjust Joints** takes you to the suggested joint when available.
5. To refine an existing rig, choose **Adjust Joints**, drag the pins and choose **Apply Joints**. This returns a humanoid to Pose Mode. Rigifier stores the original bind in the `.blend` so repeated adjustments can preserve hand-painted vertices, locked groups and your control settings across saves.

**Rebuild > Re-skin** recalculates unlocked weights from the current joints. **Rebuild > Re-rig Humanoid** runs detection again and replaces your joint placement. Use these when you want a fresh result. Rebuilding keeps the rig object, animation, user bones and their constraints.

## Creatures and custom parts

Choose **Quadruped**, **Spider / Arachnid**, **Dragon / Winged**, **Octopus** or **Blank Custom Rig**, then **Create Creature / Custom Rig**. Refine the bones with **Adjust Joints**.

On any built rig, place the 3D cursor with **Shift+Right-click** and open **Add Custom Bone Module**. Use **Trace** at the tip of a mesh, or **Spawn** to start a module at the cursor. Select a module in Pose Mode or while adjusting joints to resize it, swap its end or change its type.

- **Limb** supports 2–12 segments, FK and IK, a pole, backward bending, stretch and an optional paw, foot or hand.
- **Tentacle / Tail** supports 2–24 segments with spline IK, FK and Curl.
- **Hair / Ribbon** and **Cloth Sheet / Cape** use a simulated proxy and body colliders. Blend the simulation with IK or FK, or choose **Bake to FK**.
- **Aim** tracks a target. **Socket** carries a rigid attachment.

## Posing

- **IK and FK.** Arms, legs, custom limbs, tentacles and aim bones start in IK. Fingers and rigid sockets use FK. Cloth and hair start in Live Sim. Switch a limb between IK and FK to match the current pose. Arm stretch starts off and leg stretch starts on.
- **Shoulder follow.** Select a clavicle to adjust **Follow Arm**. It starts at 0.25 for smooth organic shoulders and 0 for coarse or plated shoulders. Posing the clavicle by hand fades out automatic follow.
- **Follow spaces.** Select a hand to follow Root, Hips, Chest or Head. Feet can follow Root or Hips. An elbow pole can follow Root, Chest or Hand, and a knee pole can follow Root, Hips or Foot. The head follows Neck or Root, and an FK arm follows Chest or Root. Switching keeps the control in place.
- **Feet and hands.** Select an IK foot for **Roll** and **Bank**. Select a hand’s Pose control for **Fist**, **Spread** and individual finger curls.
- **Face Lite.** The head control has **Blink**, **Wink L**, **Wink R** and **Jaw** where available. Select the eyes and lids to move them independently.
- **Picker.** In Pose Mode, click the character map in the corner of the 3D View. Shift-click to add a control. Squares are IK controls, circles are FK and diamonds are poles. Use **Face**, **Hand L** and **Hand R** for close-ups. **Limb**, **Key**, **Reset** and **Mirror** act on the selection. Fold the map or use the buttons under **Picker** in the sidebar.
- **Sharing.** A built rig works in Blender without Rigifier installed and with Python auto-run disabled.

## How fitting works

Rigifier looks for limbs, fingers and facial features in the mesh. It can turn or stand a character up to face Blender’s front view (−Y). Check the orientation if it can’t tell front from back. Hands without distinct fingers get a single hand bone.

The skin solver joins matching texture seams for the calculation. It uses bone heat, a voxel fallback and practice poses to fit the bends. Clothing can take weights from the body. Small rigid parts can follow one bone. On very dense meshes the solver fits a lighter copy and transfers the result back. The default limit is four influences per vertex. Shoulder and twist bones spread rotation across the arms.

## Export

| Engine | File | Humanoid Profile | Generic / Creature Profile |
| --- | --- | --- | --- |
| Unity | FBX | Unity Humanoid names (`Hips`, `LeftUpperArm`, `Jaw`) | Rig > Animation Type: Generic (custom bones preserved) |
| Unreal | FBX | UE mannequin names (`pelvis`, `upperarm_l`, `jaw`), `root` at top | Skeletal Mesh (new Skeleton, custom bones & animations baked) |
| Godot | GLB | Godot `SkeletonProfileHumanoid` names | Skeleton3D (Generic, no Humanoid BoneMap needed) |

Pick the engine and press **Export for Unity**, **Export for Unreal** or **Export for Godot**. Leave the file field empty to save next to the `.blend`. **Auto** selects Humanoid for people and Generic for creature and custom rigs. Cloth and hair simulations warm up from cache start before baking. Exports bake the controls into the deform bones and exclude the temporary test motion. In the Humanoid profile, Unity and Godot redistribute the arm helpers’ weights to the main bones. Unreal keeps the helpers.

Give matching body and facial NLA tracks the same name to export them together. Muted tracks stay out of the export. If a facial expression continues past the last body key, the clip includes the rest of the expression. Godot exports bake bone-driven shape keys into each clip, including on accessories parented to another mesh. The exported animation plays the corrections from that clip. New poses in the engine need their own corrections.

FBX and GLB keep shape keys, including mirrored geometry. Check the export report for skipped modifiers. On keyed meshes, Rigifier bakes Mirror into each shape and skips other modeling modifiers to preserve vertex correspondence. With shape keys in the character, the Godot export also skips subdivision, multiresolution and Geometry Nodes on other meshes.

## Limits

- Automatic landmarks assume a humanoid in a T, A or arms-down pose. For other shapes, use a creature preset or start with **Blank Custom Rig**.
- Face rigging covers eyes, eyelids (`Blink`, `Wink L`, `Wink R` sliders + upper/lower controls), and `Jaw` (Face Lite — no lips or brows yet; eyelids require detected eye geometry).
- This version is checked on Linux with Blender 5.2 LTS. Export checks re-import FBX and GLB into Blender and play the GLBs in Godot 4.7.2. Unity and Unreal editor imports still need testing.
- Deep bends can still pinch, especially with low inseams, overlapping armor and hanging accessories. **Check Skin** samples six poses, with three optional intermediate steps per pose. It can miss collisions or flag an intentional overlap. Check any skipped meshes manually.
- When exporting multiple clips to Godot, key animated sliders such as **Roll** at the start of each clip, even when the value is zero. Otherwise the previous clip’s value can carry over.
- Applying subdivision or multiresolution during export can produce a large file. Reduce the modifier level first if needed.

## Development

Run `python tools/agent.py verify` to list the available workflows. Run `python tools/agent.py verify repin` for joint edits or `python tools/agent.py verify all --pretty` for every workflow. Set `BLENDER` to the Blender executable and `RIGIFIER_TESTDATA` to the test character directory.

See [ROADMAP.md](ROADMAP.md) for the planned work, [AGENTS.md](AGENTS.md) for the Blender checks and [the rig suite](evals/rig/README.md) for how we measure initial and edited rigs.
