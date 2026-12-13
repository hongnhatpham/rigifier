# Roadmap

The first goal is an animation-ready rig after the artist has placed the joints. Rigifier proposes the landmarks and keeps a one-click path. See [DECISIONS.md](DECISIONS.md) for the product direction and [README.md](README.md#fit-a-humanoid) for the workflow.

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

- **Modular rig core & defaults**: anatomy-driven manual-yielding `Follow Arm` on `c_clavicle.{L,R}` (defaults to `0.25` on organic continuous-skin shoulders and `0.0` on coarse/armored/mech/no-arm rigs, forward follow `0.20`, smoothly yielding to `0.0` when posed manually >= 15°, +/-25° ceiling, preserved across rebuilds), addon-free 8-bone tubular gown skirt helper ring (`skirt_front/back/side_01/02`, simple-expression drivers from `thigh.L/R` with waterfall knee drape verified by an open-shell deformed-mesh knee-clearance check, `<= 4` influences per vertex, exported cleanly across Unity/Unreal/Godot), upper-arm and forearm twist helpers, shoulder-strap head-bleed cleanup, two-pass coarse/fine voxel-remesh bone-heat fallback, humanoid arms in IK by default, and composable `rigifier/modules/` stored in `rf_parts`. Reaches **`14/14` (`100%`, `166/166` cases) one-click sentinel clean**, **`49/70` (`70%`, `732/785` cases) full visible one-click clean** on `kage` (with `tnc_bk` passing all automated eval cases and keeping waist accessories anchored to the pelvis, multi-piece posed-down arm rescue fixing `kk_barbarian_arms45`, `kk_skeleton_rogue_arms45`, and `kk_skeleton_warrior_arms70` joints, localized dense submesh untear cutting `male_realistic_legs_together` tears from `546` to `200` with `0` big tears, and outward-only `PARALLEL` layering cutting `bs_victoria` tears by ~80%), and **`9/14` (`64%`) sentinel repin clean** (`34/70` holds on full visible) via `rigifier/repin.py` (rename-proof `rf_uid` + persistent `rf_w_digest` hand-paint preservation across save/reload/renames, unified ARAP `skin.solve` with frozen structural plan on arms-down and large `>= 5% H` organic repins for `98.7%` knee crease tracking, and session-reversible lockstep pullback on small T/A-pose and multi-piece/coarse/clothed edits).
- **Custom bone modules**:
  - **Limb (`limb`)**: `2..12` segments (full `2`, `4`, and `12` resize range tested), FK + N-bone IK + pole + `Bend Back` + stretch + optional Foot/Paw Roll or Hand/Claw end-effector + zero-jump snapping + compact non-overlapping IK widgets on multi-limbed creatures.
  - **Tentacle / Chain (`tentacle`)**: `2..24` segments, Spline-IK handles + FK + Curl in both modes + zero-jump snapping.
  - **Hair & Cloth Sim (`hair`, `cloth`)**: 1D strands and 2D sheets with **Trace Cloth Sheet**, hidden Blender Cloth proxy meshes, body colliders, presets, Sim/IK/FK blend, and Bake to FK with zero dependency cycles.
  - **Aim & Socket (`aim`, `socket`)**: look-at aim bones and rigid attachment sockets.
- **Creature presets**: all 5 presets — Quadruped, Spider/Arachnid, Dragon/Winged, Octopus, and Blank Custom Rig — with 2-pass coplanar interior mesh-fitted initial joints, live add/resize/convert in Adjust Joints, and rename-invariant cross-branch bleed pruning weighted by bone midpoint separation (end-to-end verified across CC0 Quaternius Wolf, Quaternius Spider, Khronos Fox, plus Winged, Octopus, and Custom fixtures).
- **3-engine export**: Auto / Humanoid / Generic profiles for Unity, Unreal and Godot, Cloth/Hair warmup before baking, `0.0 mm` Blender round-trip pose error across Humanoid, Humanoid+Modules, Wolf, Spider, Winged, and Octopus, vectorized NumPy GLB unit baking (honouring `byteStride` and sparse shape-key morph targets), and live headless **Godot 4.7.2** `SceneTree` import/playback verification across **8 exported GLBs** (`56/56` `SkeletonProfileHumanoid` match on `male_stylized`, plus `knight_modules`, Wolf, Spider, native & baked `[1, 1, 1]` metre-scale Fox, Winged Dragon, and Octopus).
- **Finger macros & limits**: clamped splay-compensating cohesive `Fist` (cancels each finger's rest splay relative to `middle_01` and gently converges fingers without interpenetration; `68.4%` tip closure with `3.29 mm <= 5 mm` palm clearance, zero rest drift, non-hyperextending negative range), clean straight-thumb `Spread`, slimmer finger widgets, per-finger curl sliders, and anatomical `LIMIT_ROTATION` limits on finger controls and deform bones.
- **Face Lite**: `Jaw`, aim eyes (when loose eyeballs exist), `Blink`, independent `Wink L` / `Wink R`, and upper/lower eyelid controls with head-only weights — supporting both loose eyeball islands (including detachable KayKit hooded heads) and sculpted single-mesh organic faces (`goblin`, `oga_bartender`) while leaving closed helmets untouched (`q_knight_male`).
- **Picker**: quad + corner-fan panel drawing (zero diagonal seams), sleek collarbone clavicle widgets, zoomed `Face` tab with clear non-overlapping `"Up"`/`"Eye"`/`"Lo"` micro-labels and interactive `Wink R` / `Blink` / `Wink L` macro toggle pills, clamped hover tooltips, true non-mirrored top-down projection for sprawling creatures (`.L` on screen-left, `.R` on screen-right) with `Front` / `Top` and `All` toggles, verified with simulated clicks and undo/redo (`20/20`).
- **Release hygiene, CI & Blender 5.2 LTS**: verbatim GPL-3.0 `LICENSE` at repo root and bundled inside `dist/rigifier-0.6.0.zip`, `.github/workflows/ci.yml` (`py_compile`, GLB unit tests, `test_families.py`, manifest/license parity checks), unified `tools/product_bench.py` Suite A running `evals/rig/run.judge` (`all_ok: true` across Suites A–G), targets Blender 5.2 LTS+ (`blender_version_min = "5.2.0"`), verified addon-free with `--disable-autoexec` (simple drivers only, `0` dependency cycles).

## In 0.7

- **Joint placement.** Review the proposed joints before binding or adjust a finished rig. Drag mirrored pins in front and side views. Keep pending edits in the Blender file, cancel placement or build straight into Pose Mode. Hip detection distinguishes wide hems from the seat and keeps the pelvis pivot at the hip line.
- **Skin after edits.** Carry the original bind and hand-painted vertices across edits, renames and file reloads. Fit blends on the surface, keep clothing seams together and check both legs for clearance under a gown. The [rig report](evals/rig/README.md) now shows the edited rig’s own result alongside the initial rig and the comparison between them.
- **Pose inspection.** Check six poses and their in-betweens for stretched edges, gaps, arms crossing the head or chest and local clipping between pieces. Adjust the suggested joint or return to the original pose and animation.
- **Animation and export.** Switch pole spaces, adjust arm stretch and retain unkeyed poses and control settings through joint edits. Check animation slots, preview cleanup, shape keys and mirrored meshes in FBX and GLB exports. Verify workflows with `python tools/agent.py verify all`.

## Next

- **Motion after adjustment.** Reduce clipping between rigid pieces near a joint and keep low inseams and belt accessories clear of the moving thighs. Inspect turns, squats and reaches in motion as well as at their extremes.
- **Iteration speed.** Reduce the time between dragging a pin on a dense sculpt and posing the result.
- **Release checks.** Test in the Unity and Unreal editors and on macOS. Compare the same posing tasks with Auto-Rig Pro and Rigify.

## Later or cut

Experimental deltoid/shoulder-slope climbs (`feat/shoulder` deltoid helper) and retry-on-defect at click time are paused until needed. Wheels, pistons, mechanical auto-hierarchy, per-character weight tuning, learned rigging and animation tools remain later, per DECISIONS.md.
