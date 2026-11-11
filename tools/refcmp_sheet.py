"""Set each reference-pose render beside its drawn reference, the shoulder widths under it.

    python tools/refcmp_sheet.py TAG NAME [REFS_DIR]  -> out/refcmp/TAG/<pose>.png
"""

import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    tag, name = sys.argv[1], sys.argv[2]
    refs = sys.argv[3] if len(sys.argv) > 3 else os.path.join(r"D:\dev-space\rigifier\out\refs", name)
    src = os.path.join(REPO, "out", "shoulder", tag, name, "refcmp")
    out = os.path.join(REPO, "out", "refcmp", tag)
    os.makedirs(out, exist_ok=True)
    nums = json.load(open(os.path.join(src, "refcmp.json")))
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    H = 900
    for pose, widths in nums.items():
        ref = Image.open(os.path.join(refs, f"{pose}.png")).convert("RGB")
        ren = Image.open(os.path.join(src, f"{pose}.png")).convert("RGB")
        ref = ref.resize((int(ref.width * H / ref.height), H))
        ren = ren.resize((int(ren.width * H / ren.height), H))
        img = Image.new("RGB", (ref.width + ren.width + 20, H + 110), "white")
        img.paste(ref, (0, 40))
        img.paste(ren, (ref.width + 20, 40))
        d = ImageDraw.Draw(img)
        d.text((8, 8), f"{pose}: reference (drawn)", fill="black", font=font)
        d.text((ref.width + 28, 8), f"rig ({tag})", fill="black", font=font)
        def fmt(k, v):
            return f"{k} {v:.2f}" if isinstance(v, float) and not k.startswith("line") else f"{k} {v}"
        line = "   ".join(f"{s}: " + ", ".join(fmt(k, v) for k, v in w.items()) for s, w in widths.items())
        d.text((8, H + 50), "shoulder width posed/rest  " + line, fill="black", font=font)
        img.save(os.path.join(out, f"{pose}.png"))
        print(os.path.join(out, f"{pose}.png"))


if __name__ == "__main__":
    main()
