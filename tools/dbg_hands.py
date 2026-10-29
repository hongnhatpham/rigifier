"""Debug picture of finger detection: hand points (grey), finger axes (colour), joints (white).

    blender -b FIXTURE.blend --python tools/dbg_hands.py -- OUT_PREFIX
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rigifier import detect  # noqa: E402

detect.DEBUG["on"] = True
objs = [o for o in bpy.data.objects if o.type == "MESH"]
V, T = detect.gather(objs, bpy.context.evaluated_depsgraph_get())
J, info = detect.detect(V, T)
print("fingers", info["fingers"])
out = sys.argv[sys.argv.index("--") + 1]
for k, h in enumerate(detect.DEBUG["hands"]):
    W, u, v, Lh = h["W"], h["u"], h["v"], h["Lh"]
    R = 400
    img = np.zeros((R, R, 4), np.float32)
    img[..., 3] = 1

    def px(p):
        s, t = (p - W) @ u, (p - W) @ v
        return int(np.clip((s / (1.3 * Lh) + 0.1) * R, 0, R - 1)), int(np.clip((t / (1.3 * Lh) + 0.5) * R, 0, R - 1))

    near = V[np.linalg.norm(V - W, axis=1) < 1.3 * Lh]
    for p in near:
        i, j = px(p)
        img[i, j, :3] = 0.35
    cols = [(1, 0.2, 0.2), (0.2, 1, 0.2), (0.2, 0.6, 1), (1, 1, 0.2), (1, 0.3, 1), (0.3, 1, 1)]
    for fi, f in enumerate(h["fingers"]):
        for p in f["line"]:
            i, j = px(p)
            img[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2, :3] = cols[fi % 6]
        print(k, fi, "len", round(f["len"] / Lh, 2), "web", round(f["web_s"] / Lh, 2), "t", round(f["t"] / Lh, 2))
    side = "L" if k % 2 == 0 else "R"
    for name, p in J.items():
        if name.endswith("." + side) and name.split("_")[0] in detect.FINGERS:
            i, j = px(p)
            img[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3, :3] = 1
    im = bpy.data.images.new("h", R, R, alpha=True)
    im.pixels.foreach_set(img.ravel())
    im.filepath_raw = f"{out}_{k}.png"
    im.file_format = "PNG"
    im.save()
