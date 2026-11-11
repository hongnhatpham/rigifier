"""Put shoulder sheets side by side: for each pose row, each tag's three views.

    python tools/shoulder_compare.py OUT.png NAME TAG [TAG ...] [--rows arms_up,reach,...]
"""

import argparse
import os

from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSES = ("rest", "arms_up", "reach", "side_45", "side_120", "ik_up", "ik_forward", "ik_across",
         "roll_in_60", "roll_out_60")
TILE, GAP = 340, 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--rows", default=",".join(POSES))
    ap.add_argument("--views", default="0,1,2", help="which of front, back, above")
    a = ap.parse_args()
    rows = a.rows.split(",")
    views = [int(v) for v in a.views.split(",")]
    sheets = [Image.open(os.path.join(REPO, "out", "shoulder", t, a.name, "shoulder.png")) for t in a.tags]
    tw = len(views) * (TILE + 8)
    W = 110 + len(sheets) * (tw + 20)
    H = 30 + len(rows) * (TILE + GAP)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for j, t in enumerate(a.tags):
        d.text((110 + j * (tw + 20), 8), t, fill="black")
    for i, r in enumerate(rows):
        k = POSES.index(r)
        y = 30 + i * (TILE + GAP)
        d.text((4, y + TILE // 2), r, fill="black")
        for j, sh in enumerate(sheets):
            for vi, v in enumerate(views):
                box = (v * (TILE + 8), k * (TILE + GAP), v * (TILE + 8) + TILE, k * (TILE + GAP) + TILE)
                img.paste(sh.crop(box).convert("RGB"), (110 + j * (tw + 20) + vi * (TILE + 8), y))
    img.save(a.out)


if __name__ == "__main__":
    main()
