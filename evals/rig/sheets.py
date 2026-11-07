"""Contact sheets for the rig suite: each measured character's test poses and close-ups, rendered
from its cached rig, for judging what the numbers miss (the council's visual review).

    python evals/rig/sheets.py [NAME ...]     -> .cache/<code hash>/<NAME>/sheet.png
"""

import os
import subprocess
import sys

try:
    import bpy  # noqa: F401  inside Blender: render one character
except ImportError:
    bpy = None

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def render(folder):
    """Three rows, top to bottom: the suite's own frozen poses (rest, then each test pose, with a
    side view of squat and sit); close-ups of the joints that break first; and the worst tear or gap
    of each pose, marked with a red ball (in pose order, skipping clean poses)."""
    import json
    import numpy as np
    from mathutils import Vector
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "tools"))
    sys.path.insert(0, HERE)
    import bl
    import measure  # the suite's poses, not the add-on's own test motion (the climb may change that)
    from rigifier import pipeline
    bpy.ops.wm.open_mainfile(filepath=os.path.join(folder, "rigged.blend"), load_ui=False)
    rig = next(o for o in bpy.data.objects if pipeline.is_rig(o))
    meshes = pipeline.skinned_meshes(rig)
    res = json.load(open(os.path.join(folder, "result.json"), encoding="utf-8"))
    H = res.get("height") or float(rig["rf_height"])
    tmp = os.path.join(folder, "tmp")
    os.makedirs(tmp, exist_ok=True)
    scene = bpy.context.scene
    for o in bpy.data.objects:  # render what was measured: deformers the key switched off stay off
        for md in getattr(o, "modifiers", ()):
            if not md.show_viewport:
                md.show_render = False
    if hasattr(scene.render.image_settings, "media_type"):  # a scene set to save video offers no PNG
        scene.render.image_settings.media_type = "IMAGE"
    for m in meshes:
        m.color = (0.75, 0.72, 0.68, 1)

    def pose(kind):
        measure.apply_pose(rig, kind)
        bpy.context.view_layer.update()

    def shot(name, centre, look, size):
        cam = scene.camera
        cam.data.type = "ORTHO"
        cam.location = centre + look * 5 * H
        cam.rotation_euler = (-look).to_track_quat("-Z", "Y").to_euler()
        cam.data.ortho_scale = size * H
        cam.data.clip_end = 20 * H
        scene.render.resolution_x = scene.render.resolution_y = 420
        p = os.path.join(tmp, name)
        bl._render(p)
        return bl._load(p)

    pose("rest")
    pts = np.array([m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box])
    lo, hi = Vector(pts.min(0)), Vector(pts.max(0))
    lo2, hi2 = lo - Vector((0.15 * H, 0.15 * H, 0)), hi + Vector((0.15 * H, 0.15 * H, 0.25 * H))
    full = []
    for kind in ("rest",) + measure.POSES:
        pose(kind)
        for v in ("front",) + (("side",) if kind in ("squat", "sit") else ()):
            bl._camera(v, lo2, hi2, 700)
            p = os.path.join(tmp, f"pose_{kind}_{v}.png")
            bl._render(p)
            full.append(bl._load(p))
    dirs = {"front": Vector((0, -1, 0)), "back": Vector((0, 1, 0)), "side": Vector((1, 0, 0)),
            "three": Vector((0.6, -0.8, 0.15)).normalized()}
    close = []
    for i, (kind, bone, view, size) in enumerate((
            ("arms_up", "upperarm.L", "front", 0.32), ("arms_up", "upperarm.L", "back", 0.32),
            ("reach", "forearm.L", "three", 0.3), ("reach", "hand.L", "three", 0.16),
            ("squat", "pelvis", "front", 0.36), ("squat", "shin.L", "side", 0.36),
            ("twist", "thigh.L", "three", 0.36), ("sit", "pelvis", "side", 0.4))):
        if bone not in rig.pose.bones:
            continue
        pose(kind)
        close.append(shot(f"close_{i}.png", rig.matrix_world @ rig.pose.bones[bone].head, dirs[view], size))
    # The worst defect of each pose: its rest position carried along by the nearest deform bone.
    deform = [b for b in rig.data.bones if b.use_deform]
    mw = rig.matrix_world
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.008 * H, segments=12, ring_count=8)
    ball = bpy.context.active_object
    ball.color = (1, 0.05, 0.05, 1)
    ball.hide_render = True
    worst = []
    for kind in measure.POSES:
        s = res.get("stretch", {}).get(kind, {})
        key = "longest_tear" if s.get("big_tears") or (s.get("tears") and not s.get("big_gaps")) else "widest_gap"
        if key in s:
            worst.append((kind, Vector(s[key]["at"]) * H))
    for i, (kind, at) in enumerate(worst):
        pose("rest")

        def dist(b):
            h, t = mw @ b.head_local, mw @ b.tail_local
            d = t - h
            u = min(max((at - h).dot(d) / max(d.dot(d), 1e-12), 0), 1)
            return (at - (h + u * d)).length
        b = min(deform, key=dist) if deform else None
        pose(kind)
        posed = at
        if b is not None:
            m0 = mw @ b.matrix_local
            m1 = mw @ rig.pose.bones[b.name].matrix
            posed = m1 @ (m0.inverted() @ at)
        ball.location = posed
        ball.hide_render = False
        close_look = (posed - (mw @ rig.pose.bones["pelvis"].head)) if "pelvis" in rig.pose.bones else Vector((0, -1, 0))
        close_look.z = 0
        look = (close_look.normalized() * 0.7 + Vector((0, -0.7, 0.2))).normalized() if close_look.length > 1e-6 \
            else Vector((0, -1, 0))
        worst[i] = shot(f"worst_{kind}.png", posed, look, 0.25)
        ball.hide_render = True
    rows = [bl._row(full), bl._row(close) if close else None, bl._row(worst) if worst else None]
    bl._save(stack([r for r in rows if r is not None][::-1]), os.path.join(folder, "sheet.png"))


def stack(images, pad=8):
    """Images one above the other (Blender's pixel rows run bottom to top: the last comes first)."""
    import numpy as np
    w = max(i.shape[1] for i in images)
    rows = []
    for i in images:
        p = np.ones((i.shape[0] + pad, w, 4), np.float32)
        p[pad:, :i.shape[1]] = i
        rows.append(p)
    return np.concatenate(rows, 0)


def main():
    sys.path.insert(0, HERE)
    from run import BLENDER, CACHE, code_hash
    cache = os.path.join(CACHE, code_hash())
    folders = sorted(n for n in os.listdir(cache) if os.path.exists(os.path.join(cache, n, "rigged.blend")))
    if sys.argv[1:]:  # folders are named CHARACTER-STAMP
        folders = [f for f in folders if f.rsplit("-", 1)[0] in sys.argv[1:]]
    for n in folders:
        folder = os.path.join(cache, n)
        p = subprocess.run([BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python", os.path.abspath(__file__),
                            "--", folder], capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok = os.path.exists(os.path.join(folder, "sheet.png"))
        print(n, "ok" if ok else "FAILED " + (p.stderr.strip().splitlines() or ["?"])[-1], flush=True)


if bpy is not None and "--" in sys.argv:
    render(sys.argv[sys.argv.index("--") + 1])
elif __name__ == "__main__":
    main()
