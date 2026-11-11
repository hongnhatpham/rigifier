"""One row per tag beside the drawn reference, for one pose: reference | tag1 | tag2 ...

    python tools/refcmp_multi.py POSE OUT.png TAG [TAG ...]   (tags rendered by dev.py shoulder NAME --refcmp)
"""

import os
import sys

from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    pose, out, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
    tiles = []
    for t in tags:
        img = Image.open(os.path.join(REPO, "out", "refcmp", t, f"{pose}.png")).convert("RGB")
        half = img.width // 2
        if not tiles:
            tiles.append(("reference", img.crop((0, 40, half - 10, img.height - 70))))
        tiles.append((t, img.crop((half + 10, 40, img.width, img.height - 70))))
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    H = max(t.height for _, t in tiles)
    W = sum(t.width + 10 for _, t in tiles)
    sheet = Image.new("RGB", (W, H + 36), "white")
    x = 0
    d = ImageDraw.Draw(sheet)
    for name, t in tiles:
        sheet.paste(t, (x, 36))
        d.text((x + 6, 6), name, fill="black", font=font)
        x += t.width + 10
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    main()
