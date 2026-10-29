# Roadmap

From the design council of 2026-10-29 (GPT 6.1 Sol and Claude Opus 5.5, a proposal round and a critique round). The bar is in [DECISIONS.md](DECISIONS.md): one click, Unity/Unreal/Godot export, free with no local model, custom rigs easier than CloudRig and Rigify, better than Auto-Rig Pro and Adaptive Auto Skinning.

Order: humanoid quality first, because students rig humanoids first; then one custom-part path end to end; then wider bodies. Each step is done when its check passes in `tools/dev.py`.

## Done in 0.2

- Re-rigging rebuilds the same rig, so animation and user-added bones survive.
- FK/IK switching that snaps (the hand or foot moves under 0.1 mm), space switching that keeps the control in place, foot roll and bank with planted pivots, hinge locks. The rig works without the add-on.
- Add Part at the 3D cursor: tails, ears, horns and other chains traced from the mesh, mirror twins found, a Curl slider, kept in the rig's plan, and exported to all three engines with pose error near zero.

## Next

1. **Skinning spike** (about a week): geodesic voxel binding grown from all bones at once, keeping the nearest and second-nearest bone per voxel, with a separate fine grid for each hand. Compare its time and close-up renders with bone heat on three fixtures. Bone heat stays the default unless it wins. No per-character weight tuning.
2. **Arms down and bent poses** for humanoids: aim the arm and hand detectors along each limb's own axis.
3. **Picker** generated from the rig. It needs a design pick from Hong first.
4. **Face lite**: jaw and eyelid bones, placed from the detected eyes.
5. **Four-legged bodies**: one template, with joint error measured against rigged CC0 animals, plus a Generic export profile (Unity Generic, a custom Unreal skeleton, a plain Godot Skeleton3D).
6. **Finding extra parts without the cursor**, only if a spike finds tails and ears reliably. The cursor stays the fallback.
7. **Release hardening**: Blender 4.2 and 5.x, macOS and Linux, save/reload and reinstall tests, blind posing tests with students against Auto-Rig Pro and Rigify.

## Later or cut

Wheels, pistons, wing feather fans, spline-IK tentacles (chains with curl cover them), mechanical auto-hierarchy, rig presets, per-character weight tuning, and one-click fixes in an export check (a warning list comes first). Learned rigging and animation tools are later, per DECISIONS.md.
