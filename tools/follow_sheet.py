"""Lay out `dev.py shoulder NAME --follows ...` tiles: rows are poses, columns each share's front
and back, the tears (edges past 3x, longer than 0.4% of height) and the clavicle's turn under each.

    python tools/follow_sheet.py TAG NAME [NAME ...]  -> out/shoulder/TAG/NAME/follow.png
"""

import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSES = ("arms_up", "reach", "side_120")
T, PAD, TXT = 520, 10, 44


def main():
    tag, names = sys.argv[1], sys.argv[2:]
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for name in names:
        d = os.path.join(REPO, "out", "shoulder", tag, name)
        nums = json.load(open(os.path.join(d, "follow.json")))
        shares = sorted({k.split("_", 1)[0] for k in nums}, key=float)
        W = 120 + len(shares) * (2 * T + 3 * PAD)
        H = 50 + len(POSES) * (T + TXT + PAD)
        img = Image.new("RGB", (W, H), "white")
        dr = ImageDraw.Draw(img)
        dr.text((10, 10), name, fill="black", font=font)
        for j, f in enumerate(shares):
            x0 = 120 + j * (2 * T + 3 * PAD)
            dr.text((x0, 10), f"follow {f}  (front | back)", fill="black", font=font)
            for i, kind in enumerate(POSES):
                y0 = 50 + i * (T + TXT + PAD)
                if j == 0:
                    dr.text((10, y0 + T // 2), kind, fill="black", font=font)
                for v, view in enumerate(("front", "back")):
                    tile = Image.open(os.path.join(d, "tiles", f"{f}_{kind}_{view}.png")).convert("RGB")
                    img.paste(tile.resize((T, T)), (x0 + v * (T + PAD), y0))
                n = nums[f"{f}_{kind}"]
                dr.text((x0, y0 + T + 6), f"tears {n['tears']}   clavicle {n['clavicle_deg']:.0f} deg   "
                        f"shoulder rise {n['shoulder_rise']:.3f} h", fill="black", font=font)
        img.save(os.path.join(d, "follow.png"))
        print(os.path.join(d, "follow.png"))


if __name__ == "__main__":
    main()
