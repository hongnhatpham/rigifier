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

## Next

1. **Skinning spike**, judged by numbers. First pass: distance through the body from all bones at once, two nearest bones per voxel (`skin.METHOD = "voxel"`). It runs in 3-4 s but loses to bone heat at the shoulder (chest skin follows a raised arm), so bone heat stays the default. Yardstick (`tools/dev.py yardstick`, artist-weighted Khronos samples): on CesiumMan bone heat matches the artist's main bone on 79.1% of vertices, voxel 79.5%, with weight error 0.235 vs 0.229 and bleed 15.8% vs 16.7%: a tie, while the realistic body's shoulder renders favour bone heat. It fails the bar (wins two of three numbers and the renders), so bone heat stays the default. Still to try: the four nearest bones per voxel, Geodesic Voxel Binding's falloff, a fine grid per hand, and more artist-weighted characters for the yardstick (the Quaternius pack downloads too slowly here).
2. **Arms-down skinning**: remove the remaining webs (hands clasped in front, dense meshes solved on a voxel copy where touching arms fuse: decimate instead), fingers on hanging hands, and a bent-elbow (90°) variant in `joints`.
3. **Picker** generated from the rig. It needs a design pick from Hong first.
4. **Face lite**: jaw and eyelid bones, placed from the detected eyes.
5. **Four-legged bodies**: one template, with joint error measured against rigged CC0 animals, plus a Generic export profile (Unity Generic, a custom Unreal skeleton, a plain Godot Skeleton3D).
6. **Finding extra parts without the cursor**, only if a spike finds tails and ears reliably. The cursor stays the fallback.
7. **Release hardening**: Blender 4.2 and 5.x, macOS and Linux, save/reload and reinstall tests, blind posing tests with students against Auto-Rig Pro and Rigify.

## Later or cut

Wheels, pistons, wing feather fans, spline-IK tentacles (chains with curl cover them), mechanical auto-hierarchy, rig presets, per-character weight tuning, and one-click fixes in an export check (a warning list comes first). Learned rigging and animation tools are later, per DECISIONS.md.
