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
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import bl
    from rigifier import pipeline
    bpy.ops.wm.open_mainfile(filepath=os.path.join(folder, "rigged.blend"), load_ui=False)
    rig = next(o for o in bpy.data.objects if pipeline.is_rig(o))
    meshes = pipeline.skinned_meshes(rig)
    tmp = os.path.join(folder, "tmp")
    os.makedirs(tmp, exist_ok=True)
    poses, close = os.path.join(folder, "poses.png"), os.path.join(folder, "closeups.png")
    if not os.path.exists(poses):
        bl.pose_sheet(rig, meshes, poses, tmp)
    if not os.path.exists(close):
        bl.closeup_sheet(rig, meshes, close, tmp)
    bl._save(stack([bl._load(close), bl._load(poses)]), os.path.join(folder, "sheet.png"))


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
    from run import BLENDER, code_hash
    cache = os.path.join(HERE, ".cache", code_hash())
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
