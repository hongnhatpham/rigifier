# Roadmap

From the design council of 2026-10-29 (GPT 6.1 Sol and Claude Opus 5.5, a proposal round and a critique round). The bar is in [DECISIONS.md](DECISIONS.md): one click, Unity/Unreal/Godot export, free with no local model, custom rigs easier than CloudRig and Rigify, better than Auto-Rig Pro and Adaptive Auto Skinning.

Order: humanoid quality first, because students rig humanoids first; then one custom-part path end to end; then wider bodies. Each step is done when its check passes in `tools/dev.py`.

## Done in 0.2

- Re-rigging rebuilds the same rig, so animation and user-added bones survive.
- FK/IK switching that snaps (the hand or foot moves under 0.1 mm), space switching that keeps the control in place, foot roll and bank with planted pivots, hinge locks. The rig works without the add-on.
- Add Part at the 3D cursor: tails, ears, horns and other chains traced from the mesh, mirror twins found, a Curl slider, kept in the rig's plan, and exported to all three engines with pose error near zero.

## Done in 0.3

From the council's 0.2 review (Claude Opus 5/10, GPT 6.0 Sol 6.5/10), each guarded by `tools/dev.py workflow`:

- Re-rig with the rig selected rigs only its own meshes; a fresh rig skips floors and other rigs' meshes.
- Joints are found in the rig's own space, so a moved rig rebuilds in place.
- Rebuilds keep the user's bone constraints and locked weight groups; Add Part re-weights only where the part reaches.
- Export takes only this rig's clips (through temporary NLA tracks), checks engine names before renaming, restores hidden and selected state, and keeps the rig's weight limit for GLB.
- IK/FK and space switches key stepped values on the frame before and the frame of the switch; switching one limb shows its controls.
- The Armature modifier goes before any Subdivision; failures report in plain words; the test motion restores frame range, pose and IK/FK.
- Forearm twist bones with weights ramped elbow to wrist (`lowerarm_twist_01` in Unreal).

## Done in 0.4

From the council's 0.3 review (Claude Opus 5.5/10, GPT 6.0 Astra 6/10), each guarded by `tools/dev.py workflow`:

- Space switches hold the control on the frame before, so animation does not drift into the switch.
- The floor filter keeps lash and hair cards; Re-rig only adds loose meshes that touch the character; a selection mixing two characters stops with a message instead of removing a rig.
- Locked weight groups count toward the weight limit.
- Unity and Godot exports fold forearm twist into the forearm for the file (their retargeting leaves extra bones still); Unreal keeps it. Weights come back unchanged.
- Export takes only clips this rig plays, has on unmuted NLA tracks, or that were keyed on it (slot names), restores the action slot, gives an unrelated "Armature" its name back, and reports meshes it cannot select.
- **Arms down and bent**: arms that hang at the sides are traced through horizontal slices of the mesh (touching surfaces stay separate curves): shoulder from the upper arm's line, elbow where two straight lines through the path meet, wrist at the narrowest cross-section about one upper arm past the elbow. `tools/dev.py joints` scores joints against the true ones stored in posed variants: arms-down mean error 0.9% / 1.35% of height (was 5.8% / 7.5%), T pose 0.5% / 0.6%, legs together 1.8% / 0.85%.
- Arm and body skin are kept apart where an arm hangs against the body: the arm's slices seed its own surface, far points seed the body, labels grow along mesh edges, and each side loses the other's bones below the armpit. Raising the arms is now clean at the shoulder; thin webs remain with hands clasped in front and on very dense meshes.

## Done in 0.5

- **Picker**, as Hong picked it (DECISIONS.md): a see-through map floating in the corner of the 3D view in Pose Mode, built from the rig: the character's own front silhouette, a dot per control (FK circle, IK square, pole diamond; sides coloured), the limb's unused mode dimmed, Hand L and Hand R tabs, Limb / Key / Reset / Mirror, a fold to a pill, and the same map as buttons under Rigifier > Picker. `tools/dev.py picker` clicks it in the real UI with simulated mouse events and checks every result.
- **Arms-down skinning**, judged by skin stretch in the test poses (edges stretched past 2.5x, per mille; `webs` in the rig report):
  - Body marks come only from the torso's own curve in each slice the arm trace cut (never from distance), labels grow ring by ring along mesh edges, and arm and body stay apart up into the closed armpit, fading out over the shoulder.
  - Skin left with only crumbs of its own bones' weight (a thigh under a resting hand) is refilled from its neighbours, instead of falling to the nearest bone, which was a finger.
  - The 4-weight limit subtracts the next weight instead of cutting it, so a bone fades out of a vertex instead of leaving a ledge (a 0.03 step left a 6 mm ledge on the chest of a reaching arm). The small-weight floor works the same way.
  - Dense meshes (over 30 000 body points) are solved on a decimated copy, which keeps touching surfaces apart (the voxel copy fused a hanging arm to the chest), and blended back from the nearest points with a smooth falloff. Smoothing reaches the same share of the body at any density.
  - Against 0.4, stretched edges per mille in arms-up / reach / squat / twist: stylized arms-down 4.39 / 3.36 / 3.18 / 2.44 → 1.73 / 0.28 / 0.21 / 0.46 (worst stretch 210× → 10×); realistic arms-down, 680 000 points, 1.70 / 1.91 / 1.26 / 1.08 → 1.40 / 0.66 / 0.27 / 0.55 (worst 354× → 72×), rigged in 96 s instead of 186 s. Every other character stays level or improves (sum over 18 characters and 4 poses 149.5 → 136.5, most of it the blockouts' boxy shoulders); dense A- and T-pose bodies take 45 s instead of 33 s. Drift, unweighted points, export pose error and joint error are unchanged.
  - Tried and dropped: carrying the arm/body split up into the armpit. It halved the stretched edges when raising the arms but put the armpit's whole opening on one ring of edges (worst 708×).

## Done in 0.6

- **Modular rig core & best-fit IK/FK defaults**: automatic clavicle follow (`Follow Arm`), upper-arm and forearm twist helpers, coherent 4-weight pruning, garment easing, humanoid arms in IK by default, and composable `rigifier/modules/` stored in the rig plan (`rf_parts`).
- **Composable custom bone modules**:
  - **Limb (`limb`)**: adjustable `2..12` segments (human, digitigrade, spider/insect, alien limbs), full FK + N-bone IK + pole + `Bend Back` hinge + stretch + optional Foot/Paw Roll or Hand/Claw end-effector + zero-jump snapping (IK by default).
  - **Tentacle / Chain (`tentacle`)**: adjustable `2..24` segments & Spline-IK handles + FK + Curl working in both IK and FK + zero-jump snapping (IK by default).
  - **Zero-cycle Hair & Cloth Sim (`hair`, `cloth`)**: 1D hair/ribbon strands and 2D cloth sheets/capes/skirts driven by hidden Blender Cloth proxy meshes + automatic body colliders + presets + Sim/IK/FK blend (Live Sim by default, IK/FK underneath) + 1-click Bake to FK.
  - **Aim & Socket (`aim`, `socket`)**: look-at IK aim bones (IK default) and rigid attachment bones (FK default).
- **Mesh-aware creature presets**: Quadruped, Spider/Arachnid, Dragon/Winged, Octopus, and Blank Custom Rig with mesh-fitted initial joints, live add/resize/convert in Adjust Joints, and generalized skinning.
- **Generic 3-engine export**: Auto / Humanoid / Generic export profiles for Unity, Unreal and Godot, with Cloth/Hair simulation warmup before baking and custom skeleton preservation.
- **Finger Macros**: `Fist`, `Spread`, and per-finger curl sliders on `c_hand_pose` (mirrored across sides).
- **Face Lite**: `Jaw`, aim eyes, and `Blink` + upper/lower eyelid controls placed from detected eyeballs.
- **Top-down dense creature picker**: automatic top-down plan projection for sprawling creatures, clickable `Front` / `Top` view toggle, and `All` toggle to reveal inactive FK chains on dense rigs (>36 controls).

## Next

- **Release hardening**: Blender 4.2 live CI, macOS and Linux verification, save/reload and reinstall tests, and blind posing tests with students against Auto-Rig Pro and Rigify.

## Later or cut

Experimental deltoid/shoulder-slope climbs (`feat/shoulder` deltoid helper) and retry-on-defect at click time are paused until needed. Wheels, pistons, mechanical auto-hierarchy, per-character weight tuning, learned rigging and animation tools remain later, per DECISIONS.md.
