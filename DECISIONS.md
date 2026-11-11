# Decisions

Hong's key design decisions for Rigifier, one line each, oldest first within each area: the date, what he decided, his own words when they carry it, and where the detail lives. A decision gets a line when it is hard to reverse, would surprise someone without the context, and came from a real choice between alternatives. Only Hong's own words, or his yes to a specific proposal, make a line. A plain line is agreed; **Rejected** and **Later** say so. A change is a new line, and the old one ends with "(replaced YYYY-MM-DD)"; never rewrite or delete a line.

## Product

- 2026-10-29: One click is the goal: rig and skin a character with a single button and get a good rig most of the time, no markers to place first. Fixing by hand is the exception. Hong: "Make so easy that allows the user to rig something up and get a perfect rig most of the time with just a single click. bullshit Technicality shouldn't held back creativity!" [README.md](README.md)
- 2026-10-29: Export to Unity, Unreal and Godot is a must, not an extra. Hong: "Support for game engine (unity, godot, unreal) export is a must." [README.md](README.md#export)
- 2026-10-29: Free for students and the public, so the rig must be good to pose by hand. Hong: "I plan to distribute this to my student and to the public."
- 2026-10-29: **Later:** a local ML model (learned rigging) and animation tools (an animation library, auto-animation). Hong: "there's no local model and no animation tool for now like animation library and auto animation."
- 2026-10-29: Custom rigs: rig anything, not only humanoids, and stay easier to use than CloudRig and Rigify. Hong: "I also want to make sure that it can do custom rig as well. So we can basically rig whatever we want."
- 2026-10-29: The bar is to surpass Auto-Rig Pro and Adaptive Auto Skinning. Hong: "get it really, really good, surpassing of the other two tools that I've mentioned as a bar to match."
- 2026-10-29: Order of work: humanoid posing quality first, then a skinning test, poses with arms down, jaw and eyelids, then four-legged bodies; wheels, pistons, wing fans and spline tentacles wait. Hong agreed to the council's order with "1 yes". [ROADMAP.md](ROADMAP.md)

## Posing

- 2026-10-29: The control picker floats in the 3D view: a see-through body in a corner, built from the rig, with a dot where each control sits (IK square, FK circle, pole diamond, sides coloured), a Hand view for fingers, and a collapse to a pill. A body map in the Rigifier panel stays as the fallback for screens where it is in the way. Not picked: the panel map alone, a pie menu on a key, or the pie as an extra shortcut. Hong picked "B, floating picker in the viewport" and "B, the panel body map as a fallback" from three options. [ROADMAP.md](ROADMAP.md)

## Rigging and skinning

- 2026-11-05: Rig Character stands up a character lying down, as it already turns a back-facing one around, and says so in its report. Hong picked "Stand it up" over leaving it with a warning. [evals/rig/README.md](evals/rig/README.md)
- 2026-11-05: A clean rig is one with no defect you can see when posed. Differences from an artist's own joint and weight habits are reported but not counted; a joint far off still fails. Hong picked "No visible defect" over "Match the artists too". [evals/rig/README.md](evals/rig/README.md)
- 2026-11-05: Raising a hanging arm overhead is judged against the stretch an ideal bend of that pose needs, not against any tear at all; exports may carry an extra shoulder helper bone (Unity's humanoid retargeting ignores it). Hong picked "Fair test + helper bone" over a fair test without the bone and over the strict test. [evals/rig/README.md](evals/rig/README.md)
- 2026-11-05: Elbows and knees go where a real body bends (about halfway along the limb), not where some game-asset templates put them (about 42%). Hong picked "Anatomical" over "Follow game templates".
- 2026-11-08: Rigs and exports may also carry a hip helper bone, which takes about half the thigh's turn as the shoulder helper does for the arm, so the hip and seat stay whole when a leg lifts or the character sits. It follows the shoulder helper in exports. Hong said "yes" to trying it.
- 2026-11-10: **Later:** after the first rig, check it in a few poses and, only when a defect shows, try other candidate rigs and keep the best (picked over always building several, and over a "Try harder" button). On hold until a candidate exists that fixes characters: today's alternatives rescued 0 of 14 visible characters with a joint far off and at most 3 of 17 with skin defects. Climb 20 comes first (the knee after the hip rose; arms posed down on chibis and block-armed characters). Hong: "yes option 1", then "agreed". [ROADMAP.md](ROADMAP.md#later-or-cut)
- 2026-11-11: Change of approach for the rig climbs: stop climbs that move one joint and then repair the skin around it. First make skin that holds when the joints are nudged a few percent part of the answer key, then one climb to make the skin's blend zones follow the body's own shape (where a limb creases, how thick it is at the joint) instead of fixed shares of bone length, then whole kinds of character (chibi arms welded to the trunk, robots, gowns, block arms) as their own climbs. Hong, asked whether we were progressing or running in circles: "Agreed. Lets go the other way".
