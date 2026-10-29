"""Draw a character's answer joints (green) and the rig's joints (red) over its rest pose, front and
side, to check an answer before trusting its case. Lead's tool; runs where the cache is.

    python evals/rig/overlay.py NAME ...   -> .cache/<code hash>/<NAME>-<stamp>/overlay.png
"""

import json
import os
import subprocess
import sys

try:
    import bpy  # noqa: F401
except ImportError:
    bpy = None

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
JOINT_OF_ROLE = {"upperarm": "shoulder", "forearm": "elbow", "hand": "wrist", "thigh": "hip", "shin": "knee",
                 "foot": "ankle"}


def render(folder):
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import bl
    import numpy as np
    from rigifier import pipeline
    res = json.load(open(os.path.join(folder, "result.json")))
    bpy.ops.wm.open_mainfile(filepath=os.path.join(folder, "rigged.blend"), load_ui=False)
    rig = next(o for o in bpy.data.objects if pipeline.is_rig(o))
    rig.hide_render = True
    meshes = pipeline.skinned_meshes(rig)
    H = res["height"]
    ours = {}
    for b in rig.data.bones:
        base, _, side = b.get("rf_role", "").partition(".")
        if base in JOINT_OF_ROLE and side:
            ours[f"{JOINT_OF_ROLE[base]}.{side}"] = list(rig.matrix_world @ b.head_local)

    def dots(points, color, name):
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*color, 1.0)
        for k, p in points.items():
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.012 * H, location=p)
            o = bpy.context.active_object
            o.color = (*color, 1.0)
            o.show_in_front = True

    dots(res.get("answer") or {}, (0.1, 0.85, 0.2), "answer")
    dots(ours, (0.95, 0.15, 0.1), "rig")
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.color_type = "OBJECT"
    for m in meshes:
        m.color = (0.75, 0.75, 0.75, 0.35)
    scene.display.shading.show_xray = True
    scene.display.shading.xray_alpha = 0.45
    pts = np.array([m.matrix_world @ v.co for m in meshes for v in m.data.vertices])
    lo, hi = pts.min(0), pts.max(0)
    tmp = os.path.join(folder, "tmp")
    os.makedirs(tmp, exist_ok=True)
    imgs = []
    for view in ("front", "side"):
        bl._camera(view, lo, hi, 700)
        p = os.path.join(tmp, f"overlay_{view}.png")
        scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        imgs.append(bl._load(p))
    bl._save(bl._row(imgs), os.path.join(folder, "overlay.png"))


def main():
    sys.path.insert(0, HERE)
    from run import BLENDER, code_hash
    cache = os.path.join(HERE, ".cache", code_hash())
    for f in sorted(os.listdir(cache)):
        if f.rsplit("-", 1)[0] not in sys.argv[1:] or not os.path.exists(os.path.join(cache, f, "rigged.blend")):
            continue
        p = subprocess.run([BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python", os.path.abspath(__file__),
                            "--", os.path.join(cache, f)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok = os.path.exists(os.path.join(cache, f, "overlay.png"))
        print(f, "ok" if ok else "FAILED " + (p.stderr.strip().splitlines() or ["?"])[-1], flush=True)


if bpy is not None and "--" in sys.argv:
    render(sys.argv[sys.argv.index("--") + 1])
elif __name__ == "__main__":
    main()
